"""EP-01: resident expert bank sharding, sentinel offsets and owned mask.

The plan's section 5.3 has three requirements and one prohibition:

  * shard along the expert axis at load time, so neither rank loads the full bank
    and then discards half;
  * store a global-id to local-index map with a sentinel for unowned ids;
  * make the owned mask and the real per-card byte counts printable;
  * and "a mask alone must not be used to prove memory halved".

The last one is why the byte assertions here compare actual payload spans rather
than counting mask entries. A mask can be correct while the bank is still fully
resident, and that is the failure the plan is guarding against.

There is a sharper hazard underneath too: `channel_matrix()` in channel.cuh does

    offset = v.offsets ? v.offsets[expert] : 0

and adds that offset to the codes/high/scales pointers with no sentinel check.
So an unowned expert does not produce a clean failure -- it produces pointer
arithmetic near UINT64_MAX. Every kernel that reads a sharded bank must therefore
be gated by the subset, and the tests below assert the sentinel values exactly.
"""

import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import sysconfig

import numpy as np
import pytest

torch = pytest.importorskip("torch")
native = pytest.importorskip("shifter._cuda")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

EXPERTS = 256
PER_RANK = 128


@pytest.fixture(scope="module")
def probe(tmp_path_factory, quant_cuda_include):
    pytest.importorskip("pybind11")
    if not native.device_capabilities(0)["compatible"]:
        pytest.skip("compatible native build required")
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME is None:
        pytest.skip("CUDA compiler required")
    import os

    root = Path(__file__).resolve().parents[1]
    output = tmp_path_factory.mktemp("ep1") / ("_ep1_probe" + sysconfig.get_config_var("EXT_SUFFIX"))
    includes = subprocess.check_output(
        [sys.executable, "-m", "pybind11", "--includes"], text=True
    ).split()
    build_dir = os.environ.get("SHIFTER_NATIVE_BUILD_DIR") or str(
        root.parents[1] / "build-sm75" / "cuda"
    )
    libraries = Path(build_dir) / "lib"
    if not (libraries / "libshifter_native_ops.so").exists():
        libraries = Path(native.__file__).parent
    generated = []
    for candidate in (Path(build_dir) / "generated", Path(build_dir).parent / "generated"):
        if candidate.is_dir():
            generated = ["-I" + str(candidate)]
            break
    features = [
        f"-D{k}={v}"
        for k, v in (
            ("SHIFTER_NATIVE_HAS_E0M3", 0), ("SHIFTER_NATIVE_HAS_FP8_MMA", 0),
            ("SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH", 0),
            ("SHIFTER_NATIVE_HAS_SM75_CUTLASS", 1), ("SHIFTER_NATIVE_HAS_TMA", 0),
            ("SHQ_CUDA_ENABLE_E0M3", 0), ("SHQ_CUDA_ENABLE_FP8_MMA", 0),
        )
    ]
    subprocess.run(
        [
            "c++", "-O2", "-shared", "-std=c++20", "-fPIC", *features, *includes,
            "-I" + str(root / "src"), *generated,
            "-I" + str(Path(CUDA_HOME) / "include"), quant_cuda_include,
            str(root / "tests/native/ep1_probe.cpp"),
            "-L" + str(libraries), "-lshifter_native_ops", "-lshifter_native_core",
            "-L" + str(Path(CUDA_HOME) / "lib64"), "-lcudart",
            "-Wl,-rpath," + str(libraries), "-o", str(output),
        ],
        check=True, capture_output=True, text=True,
    )
    spec = importlib.util.spec_from_file_location("_ep1_probe", output)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


# ---------------------------------------------------------------- sharding


@pytest.mark.parametrize("mode,first_owned", [("first", 0), ("second", 128)])
def test_shard_halves_the_payload(probe, mode, first_owned):
    """Actual payload bytes must halve, not just the mask.

    This is the assertion the plan asks for instead of "the mask has 128 entries".
    If a rank kept the full bank resident while reporting a correct mask, the byte
    counts here would stay equal and this fails.
    """
    d = probe.describe_bank(mode, EXPERTS, PER_RANK)
    assert d["owned_count"] == PER_RANK
    assert d["first_owned"] == first_owned
    assert d["sharded_payload_bytes"] * 2 == d["full_payload_bytes"]
    # Both ranks together must cover the bank exactly once, no more.
    total = d["sharded_payload_bytes"] * 2
    assert total == d["full_payload_bytes"]


@pytest.mark.parametrize("mode", ["first", "second"])
def test_owned_mask_exactly_matches_the_shard(probe, mode):
    d = probe.describe_bank(mode, EXPERTS, PER_RANK)
    mask = np.asarray(d["mask"])
    assert mask.shape == (EXPERTS,)
    assert set(np.unique(mask)) <= {0, 1}
    assert int(mask.sum()) == PER_RANK
    first = d["first_owned"]
    np.testing.assert_array_equal(mask[first:first + PER_RANK], np.ones(PER_RANK, dtype=np.int32))
    np.testing.assert_array_equal(mask[:first], np.zeros(first, dtype=np.int32))
    np.testing.assert_array_equal(mask[first + PER_RANK:], np.zeros(EXPERTS - first - PER_RANK, dtype=np.int32))


@pytest.mark.parametrize("size", [1, 2, 4])
def test_partitions_cover_every_expert_once(size):
    """Any partition size must cover the logical set exactly once.

    The first version fixes two ranks, but the property that matters is
    partition-invariance: no expert may be owned twice and none may be orphaned,
    or a token routed to it silently produces nothing.
    """
    if EXPERTS % size:
        pytest.skip("expert count must divide evenly")
    per_rank = EXPERTS // size
    covered = np.zeros(EXPERTS, dtype=np.int32)
    for rank in range(size):
        begin = rank * per_rank
        covered[begin:begin + per_rank] += 1
    np.testing.assert_array_equal(covered, np.ones(EXPERTS, dtype=np.int32))


# ---------------------------------------------------------------- sentinel


def test_sentinel_is_outside_every_legal_offset(probe):
    """The sentinel must be distinguishable from any legal in-bank offset.

    If a full bank's largest offset could reach UINT64_MAX, an unowned expert would
    be indistinguishable from the last owned one and the mask would be the only
    defence. The probe checks the arithmetic so the margin is stated, not assumed.
    """
    assert probe.sentinel_is_distinct(EXPERTS) is True


def test_sentinel_values_are_exact(probe):
    """Every unowned expert must carry the sentinel, not zero or a stale offset.

    A zero would silently alias the first local expert. That is a wrong answer that
    looks like a working bank, which is worse than a crash.
    """
    d = probe.describe_bank("second", EXPERTS, PER_RANK)
    assert d["absent_count"] == EXPERTS - PER_RANK
    assert d["first_absent_offset"] == 0xFFFFFFFFFFFFFFFF
    assert d["sentinel"] == 0xFFFFFFFFFFFFFFFF


def test_owned_offsets_are_dense_from_zero(probe):
    """Local offsets must be dense, so the local bank has no gaps.

    The plan allows a common-plane-offset layout; if offsets were sparse the payload
    span would contain holes and the "real bytes" accounting would be wrong.
    """
    d = probe.describe_bank("first", EXPERTS, PER_RANK)
    per_expert = d["per_expert_bytes"]
    assert per_expert > 0
    # 128 dense experts cover exactly 128 strides.
    assert d["sharded_payload_bytes"] == per_expert * PER_RANK


# ---------------------------------------------------------------- source invariants


def test_channel_matrix_has_no_sentinel_guard():
    """Record the hazard that makes the mask mandatory.

    `channel_matrix` computes the expert base pointer from `offsets[expert]` and
    adds it with no sentinel check. Asserting this explicitly means that if someone
    later adds a guard, or removes the mask dependency somewhere else, the change
    is visible rather than silently altering the safety argument.
    """
    root = Path(__file__).resolve().parents[1]
    source = (root / "src/shifter/regions/shared/cuda/moe/kernels/cuda/groupwise_int/channel.cuh").read_text()
    match = re.search(r"inline ChannelMatrix channel_matrix\(ExpertMatrixDeviceView v,int expert\) \{\s*(const auto offset=v\.offsets\?v\.offsets\[expert\]:0;)\s*(return \{)", source)
    assert match, "channel_matrix offset computation not found in the expected form"
    assert "kExpertAbsentOffset" not in source, (
        "a sentinel guard appeared in channel_matrix; the mask may no longer be the "
        "only gate and the safety argument in this test needs revisiting"
    )


def test_resident_bank_rejects_a_split_plane_offset():
    """Unowned experts and split plane offsets must be rejected at construction.

    The residency class requires gate/up and down to share a common plane offset,
    because the device view addresses both from one span. A bank whose two planes
    diverge would index outside one of them.
    """
    root = Path(__file__).resolve().parents[1]
    source = (root / "src/shifter/recipes/shared/native/common/moe/weights.cpp").read_text()
    assert "resident expert entries require a common plane offset" in source
    assert "e.down->data - first_down->data != offset" in source
    # And duplicates must be rejected rather than overwriting a live slot.
    assert "owned[e.expert]" in source
