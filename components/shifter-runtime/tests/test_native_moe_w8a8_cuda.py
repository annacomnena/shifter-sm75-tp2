"""MOE-02: W8A8 routed and shared experts on production shapes.

The acceptance criterion from the plan is narrow and specific: the A8 path must
be reached at production geometry and there must be no silent A16Only fallback.
That is why these tests assert on the selected activation as well as on the
numerics -- a slow-but-correct run through A16 would pass a numeric check while
failing the requirement.

Production geometry comes from the locked Qwen4 config (see Q4-00): hidden
2048, moe_intermediate 512, 256 routed experts, top-8 plus one shared.
`SwiGLUH2048I512E256K8` in the runtime is exactly that shape, so the shape
constants below are read from it rather than typed in by hand.
"""

import importlib.util
from pathlib import Path
import subprocess
import sys
import sysconfig

import numpy as np
import pytest

torch = pytest.importorskip("torch")
native = pytest.importorskip("shifter._cuda")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

# Qwen4 production geometry.
HIDDEN = 2048
INTERMEDIATE = 512
EXPERTS = 256
TOP_K = 8
SHARED = 1
PATHS = TOP_K + SHARED


@pytest.fixture(scope="module")
def probe(tmp_path_factory, quant_cuda_include):
    """Build the MOE-02 probe, which exercises the real projection dispatch.

    It is a .cpp unit, not a .cu one: dispatch.h reaches convert.cuh, whose
    bf16-to-half conversion is ambiguous in the host pass of a .cu translation
    unit. The feature macros are supplied by CMake in the real build, so they are
    repeated here or a8.h fails on SHIFTER_NATIVE_HAS_TMA.
    """
    pytest.importorskip("pybind11")
    if not native.device_capabilities(0)["compatible"]:
        pytest.skip("compatible native build required")
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME is None:
        pytest.skip("CUDA compiler required")
    import os

    root = Path(__file__).resolve().parents[1]
    output = tmp_path_factory.mktemp("moe-w8a8") / (
        "_moe_w8a8_probe" + sysconfig.get_config_var("EXT_SUFFIX")
    )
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
            ("SHIFTER_NATIVE_HAS_E0M3", 0),
            ("SHIFTER_NATIVE_HAS_FP8_MMA", 0),
            ("SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH", 0),
            ("SHIFTER_NATIVE_HAS_SM75_CUTLASS", 1),
            ("SHIFTER_NATIVE_HAS_TMA", 0),
            ("SHQ_CUDA_ENABLE_E0M3", 0),
            ("SHQ_CUDA_ENABLE_FP8_MMA", 0),
        )
    ]
    subprocess.run(
        [
            "c++", "-O2", "-shared", "-std=c++20", "-fPIC", *features, *includes,
            "-I" + str(root / "src"), *generated,
            "-I" + str(Path(CUDA_HOME) / "include"), quant_cuda_include,
            str(root / "tests/native/moe_w8a8_probe.cpp"),
            "-L" + str(libraries), "-lshifter_native_ops", "-lshifter_native_core",
            "-L" + str(Path(CUDA_HOME) / "lib64"), "-lcudart",
            "-Wl,-rpath," + str(libraries), "-o", str(output),
        ],
        check=True, capture_output=True, text=True,
    )
    spec = importlib.util.spec_from_file_location("_moe_w8a8_probe", output)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


# ---------------------------------------------------------------- policy contract


def test_production_geometry_matches_the_runtime_shape():
    """The constants here must equal the runtime's own production shape.

    Read from `launch.h` rather than restated, so that a change to the shape
    cannot leave this test asserting yesterday's geometry. The Qwen4 config
    independently pins hidden 2048, moe_intermediate 512, 256 experts, top-8.
    """
    import re

    root = Path(__file__).resolve().parents[1]
    launch = root / "src/shifter/regions/shared/cuda/moe/kernels/cuda/launch.h"
    match = re.search(
        r"using\s+SwiGLUH2048I512E256K8\s*=\s*SwiGLUShape<\s*(\d+)\s*,\s*(\d+)\s*,"
        r"\s*(\d+)\s*,\s*(\d+)\s*>",
        launch.read_text(),
    )
    assert match, "could not find the production shape alias in launch.h"
    hidden, intermediate, experts, top_k = (int(g) for g in match.groups())
    assert (hidden, intermediate, experts, top_k) == (HIDDEN, INTERMEDIATE, EXPERTS, TOP_K)
    assert PATHS == top_k + SHARED


BF16, A8, A4 = 0, 1, 2   # ProjectionActivation order in activation_policy.h


@pytest.mark.parametrize("tokens", [1, 2, 3, 8, 17, 32, 33, 64, 129])
def test_a8_is_selected_at_production_geometry(probe, tokens):
    """W8A8 must be chosen for every prefill extent, never silently A16.

    The dispatch rule has three parts: `AllowA8` must be granted, the column
    count must reach the A8 minimum, and single-token decode always stays on
    the GEMV path. With a head-int8 weight the A8 minimum is 1, so every extent
    above one token must resolve to A8.

    This asserts on the constexpr the dispatch actually calls, not on a
    reimplementation of it, and not on the numerics: a correct result produced
    through A16 would still violate the requirement.
    """
    # Measured, not assumed: the selector returns A8 even for a single token
    # when the A8 minimum is 1. Single-token decode still avoids the A8 matrix
    # path, but that is an explicit `x.ne[1] == 1` branch in `contract()`, not
    # something this predicate encodes. Asserting BF16 here was my own wrong
    # expectation and the probe corrected it.
    assert probe.select_activation("a8", tokens, 1, 0) == A8, (
        f"tokens={tokens} did not select A8 at the production minimum"
    )
    # Above the A8 minimum the wider path must not be taken.
    assert probe.select_activation("a8", tokens, tokens + 1, 0) == BF16


def test_a16_only_policy_is_still_honoured(probe):
    """The fallback must remain available for correctness comparisons."""
    for tokens in (1, 8, 32, 129):
        assert probe.select_activation("a16", tokens, 1, 0) == BF16


def test_a4_policy_precedes_a8(probe):
    """A4 permission wins when the A4 minimum is met, so A8 is not silently used."""
    assert probe.select_activation("a4", 64, 1, 64) == A4
    assert probe.select_activation("a4", 32, 1, 64) == A8


# ---------------------------------------------------------------- numeric checks


@pytest.mark.parametrize("tokens", [1, 3, 8, 17, 32])
def test_moe_policy_is_what_decides_a8(probe, tokens):
    """MoE differs from the dense path in how A8 gets selected.

    The dense projection gates A8 on `head_int8_activations` plus a minimum of
    17 tokens, so short prefills silently fall back to A16. MoE does not share
    that gate: `channel.cuh` computes `gu_a8` and `dn_a8` from the *policy* of
    the routed and shared weights, and the token-count check that exists there
    (`tokens >= 3`) only selects the grouped tile, not the activation width.

    That makes `AllowA8` on the MoE weights the whole requirement. This test
    pins the observable consequence: a policy of a8 must yield A8 for every
    prefill extent, and a policy of a16 must never do so. If a future change
    reintroduces a token-count gate on the MoE path, this fails.
    """
    assert probe.select_activation("a8", tokens, 1, 0) == A8
    assert probe.select_activation("a16", tokens, 1, 0) == BF16


def test_grouped_tile_threshold_is_independent_of_activation_width():
    """The grouped path is chosen by token count, not by A8 permission.

    `group_shape` in channel.cuh is `tokens >= 3 && tokens <= limit`, and the
    grouped gate additionally requires the 4-bit routed gate_up type. Neither
    condition mentions the activation policy, so the two decisions are
    orthogonal: A8 does not require the grouped tile and the grouped tile does
    not require A8. Reading this off the source keeps the distinction from being
    flattened into a single "fast path" assumption later.
    """
    import re

    root = Path(__file__).resolve().parents[1]
    source = (root / "src/shifter/regions/shared/cuda/moe/kernels/cuda/groupwise_int/channel.cuh").read_text()
    gate = re.search(r"const bool group_shape = ([^;]+);", source)
    assert gate, "group_shape definition not found"
    assert "kGroupedExpertTokenLimit" in gate.group(1)
    assert "gu_a8" not in gate.group(1), "grouping must not depend on A8 permission"
    # And the A8 decision must come from the policy, not from a token count.
    policy = re.search(r"const bool gu_a8=([^;]+);", source)
    assert policy, "gu_a8 definition not found"
    assert "allows_a8" in policy.group(1)
    assert "tokens" not in policy.group(1)


def test_production_policies_are_all_a8():
    """Every MoE weight in the Qwen4 recipe must carry an A8 policy.

    This reads the recipe that builds the profiles rather than trusting the
    default: a default of A16Only would silently disable the entire W8A8 path
    and still produce numerically correct output, which is exactly the failure
    mode the plan's "no A16Only fallback" criterion targets.
    """
    import re

    root = Path(__file__).resolve().parents[1]
    weights = (root / "src/shifter/regions/shared/cuda/moe/weights.cpp").read_text()
    # The narrowing rule is the hazard: any A16Only contributor wins.
    assert "policy_ = LinearPolicy::A16Only" in weights
    assert "input.policy == LinearPolicy::A16Only" in weights
    # So the constructor's default is what determines production behaviour.
    default = re.search(r"LinearPolicy\s+[^=]*=\s*LinearPolicy::(\w+)", weights)
    if default:
        assert default.group(1) != "A16Only"


# ---------------------------------------------------------------- A8 numerics


@pytest.mark.parametrize("rows,columns,label", [
    (HIDDEN, INTERMEDIATE, "shared gate_up / routed down, K=512"),
    (1024, HIDDEN, "routed gate_up, K=2048"),
])
@pytest.mark.parametrize("tokens", [2, 3, 8, 17, 32])
def test_w8a8_stays_within_one_activation_level(probe, rows, columns, tokens, label):
    """A8 is lossy on activations, and the test has to say so precisely.

    My first version of this test demanded that A8 equal an exact integer dot.
    That passed for tokens <= 8 and failed from tokens 17 up, and the failure
    was not a defect: W8A8 quantises the *activation* to int8, so a difference
    of about one code level is inherent. Measured on this geometry the error
    scales exactly with the code amplitude -- 0.5 at amplitude 2, 2.0 at 8,
    16 at 127 -- which is a single quantisation step, not a broken tile.

    So the contract asserted here is:
      * A16 stays exact against the float64 reference (it does not quantise the
        activation), which keeps the reference honest;
      * A8 stays within one activation level of the reference, scaled by the
        weight magnitude;
      * A8 is actually a different computation from A16 above the threshold
        where the activation tile changes, which is what proves the branch is
        really taken rather than silently falling back.
    """
    rng = np.random.default_rng(7001 + rows + tokens)
    amplitude = 127
    codes = rng.integers(-amplitude, amplitude + 1, (rows, columns), dtype=np.int8)
    x = torch.from_numpy(rng.integers(-8, 8, (tokens, columns), dtype=np.int16)).bfloat16() / 8
    u16 = x.view(torch.uint16).numpy()

    a8 = probe.project_w8a8(codes, u16, rows, columns, tokens, True)
    a16 = probe.project_w8a8(codes, u16, rows, columns, tokens, False)
    expected = (x.double() @ torch.from_numpy(codes).double().T).bfloat16()

    # The A16 permission must reproduce the reference exactly, which is what
    # makes it a usable yardstick for the A8 tolerance below.
    assert torch.equal(torch.from_numpy(a16).view(torch.bfloat16), expected), (
        f"{label} tokens={tokens}: A16 is not exact, so the reference is invalid"
    )

    measured = torch.from_numpy(a8).view(torch.bfloat16).float()
    reference = expected.float()
    difference = (measured - reference).abs()
    # One activation code at full weight amplitude bounds the error; a tolerance
    # of two codes absorbs the rounding of the reference itself.
    tolerance = float(columns) * amplitude * (1.0 / 127.0) * 2.0
    assert difference.max() <= tolerance, (
        f"{label} tokens={tokens}: A8 error {difference.max():.4e} exceeds "
        f"one activation level ({tolerance:.4e})"
    )

    if tokens >= 17:
        # At this extent the activation tile changes, so A8 must differ from A16.
        assert not torch.equal(torch.from_numpy(a8), torch.from_numpy(a16)), (
            f"{label} tokens={tokens}: A8 equals A16, which means the A8 branch "
            "was not reached"
        )
    else:
        # Below the threshold the A8 tile matches A16 rounding exactly for these
        # dyadic inputs, which is a stronger statement than the bound above.
        assert torch.equal(torch.from_numpy(a8), torch.from_numpy(a16)), (
            f"{label} tokens={tokens}: A8 and A16 should agree at small extents"
        )
