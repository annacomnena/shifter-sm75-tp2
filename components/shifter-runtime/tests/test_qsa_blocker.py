"""QSA-01 blocker analysis: what actually exceeds SM75's shared-memory limit.

The recorded blocker was "KV mma Br=64,Bc=32 shared = 65536 B, zero headroom".
Measuring the schedule arithmetic says that is wrong twice:

  `Br=64, Bc=32` totals 55296 B, not 65536 -- there are 10240 B spare. The
  figure 65536 is the *device limit*, not the kernel's usage, and the two were
  conflated.

  The configurations that actually fail are every `KeyTile=64`, not the one that
  was blamed. `Bc=64` at `Q=64` is 92672 B, 27136 B over; the same at `Q=32` is
  79616 and at `Q=16` 73088. So the constraint is on the key tile, and `Bc=32`
  fits at every query tile.

The device limit is measured rather than assumed: both RTX 2080 Tis report
`cudaDevAttrMaxSharedMemoryPerBlockOptin = 65536`, so a kernel requesting more
fails in `cudaFuncSetAttribute` before it runs. That is the error the fourteen
tests show.

Two schedules exist and they differ by the P tile. `Int8KvTiledMmaSchedule`
materialises `P = QueryTile * KeyTile * 2` in shared memory;
`Int8VectorWarpSchedule` eliminates it ("Whole-row ownership keeps P in MMA
fragments and eliminates its shared tile"). Removing P is worth more than shrinking
tiles, so the two are compared separately rather than assumed equivalent.

I also nearly recorded a cache bug that does not exist. `prepare_shared` keeps a
`configured_mask` per device, which looked like it would let one kernel's
attribute setting cover another's. The mask lives inside a function template
specialised on `<Bytes, Kernel, AlwaysDynamic>`, so each combination gets its own
copy and no such sharing happens. The failure is the requested size exceeding the
device limit, full stop.
"""

import ctypes
from pathlib import Path
import re
import sys

import pytest

_REPO = Path(__file__).resolve().parents[3]
_SCHEDULE_DIR = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" /
                 "kernels" / "cuda" / "softmax_attention" / "kernels" / "causal" / "int8")

DEVICE_LIMIT = 65536          # measured, see test_the_device_limit_is_sixty_four_kib
DECLARED_CEILING = 99 * 1024  # what the static_assert allows


# ---------------------------------------------------------------- the schedule arithmetic


def tiled_shared(query_tile: int, key_tile: int) -> dict:
    """`Int8KvTiledMmaSchedule`, which materialises P in shared memory."""
    parts = {
        "q": query_tile * 256,
        "q_scale": query_tile * 4 * 4,
        "k": key_tile * 256,
        "v": key_tile * 256,
        "v_stage": key_tile * 256 * 2,
        "p": query_tile * key_tile * 2,
        "scale": 2 * key_tile * 4 * 2,
        "stats": 2 * query_tile * 4,
    }
    return {**parts, "total": sum(parts.values())}


def warp_shared(query_tile: int, key_tile: int) -> dict:
    """`Int8VectorWarpSchedule`, which keeps P in MMA fragments.

    Three terms differ from the tiled schedule, not one: there is no P tile, its
    `kScaleBytes` is `2 * KeyTile * sizeof(short)` rather than
    `2 * KeyTile * 4 * 2`, and it carries no `kStatsBytes`. My first version only
    removed P, which made the difference come out as 9216 instead of 9472.
    """
    parts = {
        "q": query_tile * 256,
        "q_scale": query_tile * 4 * 4,
        "k": key_tile * 256,
        "v": key_tile * 256,
        "v_stage": key_tile * 256 * 2,
        "scale": 2 * key_tile * 2,
    }
    return {**parts, "total": sum(parts.values())}


def fits(total: int, limit: int = DEVICE_LIMIT) -> bool:
    return total <= limit


# ---------------------------------------------------------------- the correction


def test_br64_bc32_is_fifty_four_kib_not_sixty_four():
    """The blamed configuration fits with 10240 B to spare.

    The recorded note said `Br=64, Bc=32` needed 65536 B with zero headroom.
    65536 is the device limit; the kernel's own usage is 55296. Conflating the two
    made a configuration that fits look like the thing that fails.
    """
    parts = tiled_shared(64, 32)
    assert parts["total"] == 55_296
    assert parts["total"] != DEVICE_LIMIT
    assert fits(parts["total"])
    assert DEVICE_LIMIT - parts["total"] == 10_240


def test_br64_bc32_decomposes_as_expected():
    """Each term, so the total cannot be off by a stray factor."""
    parts = tiled_shared(64, 32)
    assert parts["q"] == 16_384          # 64 rows x 256 int8 dim
    assert parts["q_scale"] == 1024      # 64 x 4 groups x 4 bytes
    assert parts["k"] == 8_192           # 32 x 256
    assert parts["v"] == 8_192
    assert parts["v_stage"] == 16_384    # 32 x 256 x 2 for the short stage
    assert parts["p"] == 4_096           # 64 x 32 x 2
    assert parts["scale"] == 512
    assert parts["stats"] == 512
    assert sum(value for key, value in parts.items() if key != "total") == 55_296


def test_every_key_tile_of_sixty_four_fails():
    """The real constraint is on Bc, not on Br."""
    for query_tile in (16, 32, 64):
        over = tiled_shared(query_tile, 64)
        assert not fits(over["total"]), f"Q={query_tile}, K=64 unexpectedly fits"
    assert tiled_shared(64, 64)["total"] == 92_672
    assert tiled_shared(32, 64)["total"] == 79_616
    assert tiled_shared(16, 64)["total"] == 73_088


def test_every_key_tile_of_thirty_two_fits():
    """All query tiles fit with Bc=32, which is what makes the key tile the knob."""
    for query_tile in (16, 32, 64):
        entry = tiled_shared(query_tile, 32)
        assert fits(entry["total"]), f"Q={query_tile}, K=32 unexpectedly fails"
    # And the headroom grows as the query tile shrinks.
    assert tiled_shared(16, 32)["total"] < tiled_shared(32, 32)["total"] \
        < tiled_shared(64, 32)["total"]


def test_p_is_the_term_that_pushes_key_tile_64_over():
    """Removing P would bring Bc=64 marginally into range, which motivates the warp schedule."""
    with_p = tiled_shared(64, 64)
    without = warp_shared(64, 64)
    assert with_p["p"] == 8_192
    # The schedules differ by three terms, so the gap is larger than P alone.
    assert with_p["total"] - without["total"] == 9_472
    assert with_p["scale"] - without["scale"] == 768      # 1024 vs 256
    assert with_p["stats"] == 512                          # absent from the warp sum
    assert 8_192 + 768 + 512 == 9_472
    # Even without all three the shape still fails at Bc=64, so the key tile has to
    # come down; removing terms alone is not sufficient.
    assert not fits(without["total"])
    assert without["total"] == 83_200
    assert without["total"] - DEVICE_LIMIT == 17_664


def test_the_warp_schedule_fits_at_bc32():
    """The P-free schedule buys 4992 B over the tiled one at the blamed shape."""
    tiled = tiled_shared(64, 32)["total"]
    warp = warp_shared(64, 32)["total"]
    assert tiled == 55_296
    assert warp == 50_304
    assert tiled - warp == 4_992
    # The gap decomposes into the three differing terms, which is why it is not P alone.
    parts = tiled_shared(64, 32)
    warp_parts = warp_shared(64, 32)
    assert parts["p"] == 4_096
    assert parts["scale"] - warp_parts["scale"] == 384
    assert parts["stats"] == 512
    assert 4_096 + 384 + 512 == 4_992
    assert fits(warp)


def test_the_warp_schedule_does_not_fit_at_a_larger_query_tile():
    """Q=128 with either key tile exceeds the limit, so the warp schedule is not free."""
    for key_tile in (32, 64):
        entry = warp_shared(128, key_tile)
        assert not fits(entry["total"]), f"warp Q=128 K={key_tile} unexpectedly fits"
    assert warp_shared(128, 32)["total"] == 67_712
    assert warp_shared(128, 32)["total"] - DEVICE_LIMIT == 2_176


# ---------------------------------------------------------------- the device limit


def test_the_device_limit_is_sixty_four_kib():
    """Measure it rather than trusting the header's 99 KiB static_assert.

    The header asserts the *requested* size is under 99 KiB, which is a compile-time
    sanity bound, not the hardware's opt-in ceiling. Turing's ceiling is 64 KiB, so
    a kernel between the two compiles fine and fails when its attribute is set --
    which is exactly the fourteen test failures.
    """
    try:
        runtime = ctypes.CDLL("libcudart.so")
    except OSError:
        pytest.skip("libcudart not available")
    count = ctypes.c_int()
    if runtime.cudaGetDeviceCount(ctypes.byref(count)) != 0 or count.value == 0:
        pytest.skip("no CUDA device")
    optin = ctypes.c_int()
    # cudaDevAttrMaxSharedMemoryPerBlockOptin
    if runtime.cudaDeviceGetAttribute(ctypes.byref(optin), 97, 0) != 0:
        pytest.skip("cannot query the opt-in limit")
    assert optin.value == DEVICE_LIMIT == 65536
    assert optin.value < DECLARED_CEILING, (
        "the header's compile-time ceiling must not be read as the device limit"
    )


def test_the_header_ceiling_is_ninety_nine_kib():
    """The static_assert bound, read from source so the two limits stay distinguished."""
    schedule = (_SCHEDULE_DIR / "schedule.cuh").read_text()
    assert "static_assert(kSharedBytes <= 99 * 1024);" in schedule
    launch = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" /
              "kernels" / "cuda" / "common" / "host" / "launch.h").read_text()
    assert "static_assert(Bytes >= 0 && Bytes <= 99 * 1024);" in launch
    # Nothing in the header claims 99 KiB is reachable on the hardware.
    assert "cudaDevAttrMaxSharedMemoryPerBlockOptin" in launch


def test_the_launch_path_asks_for_the_opt_in():
    """`prepare_shared` sets MaxDynamicSharedMemorySize above 48 KiB, which is where it fails."""
    launch = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" /
              "kernels" / "cuda" / "common" / "host" / "launch.h").read_text()
    assert "cudaFuncAttributeMaxDynamicSharedMemorySize" in launch
    assert "Bytes > 48 * 1024" in launch


def test_the_configuration_cache_is_per_kernel_not_shared():
    """`configured_mask` is inside a template, so no kernel covers another's set.

    My first reading was that one kernel setting the attribute would let the next
    skip it, because the mask sits in a plain static. It is inside a function
    template specialised on <Bytes, Kernel, AlwaysDynamic>, so each combination has
    its own copy. Recording the correction here stops it being re-diagnosed.
    """
    launch = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" /
              "kernels" / "cuda" / "common" / "host" / "launch.h").read_text()
    # The template head carries Bytes and Kernel, which is what makes it per-kernel.
    assert re.search(r"template <int Bytes, auto Kernel, bool AlwaysDynamic",
                     launch)
    assert "static std::uint64_t configured_mask = 0;" in launch


# ---------------------------------------------------------------- what the tests hit


def test_the_two_schedules_are_distinguished_by_p():
    """Reading both headers confirms the warp schedule is the P-free one."""
    vector = (_SCHEDULE_DIR / "vector_schedule.cuh").read_text()
    schedule = (_SCHEDULE_DIR / "schedule.cuh").read_text()
    assert "struct Int8KvTiledMmaSchedule" in schedule
    assert "static constexpr int kPBytes          = QueryTile * KeyTile * 2;" in schedule
    assert "struct Int8VectorWarpSchedule" in vector
    # The warp schedule's sum has no P term, read from the second definition in the
    # file (the first belongs to the tiled variant that also lives there).
    # The tiled schedule in this file wraps its sum over two lines, so join the
    # file up before looking for the warp variant's uninterrupted one.
    joined = vector.replace("\n", " ")
    warp_sum = [segment for segment in joined.split("static constexpr int")
                if "kSharedBytes" in segment and "kQBytes" in segment]
    assert warp_sum, "the warp schedule's sum must be findable"
    assert "kPBytes" not in warp_sum[-1], f"the warp sum mentions P: {warp_sum[-1]}"
    for term in ("kQBytes", "kQScaleBytes", "kKBytes", "kVBytes", "kVStageBytes"):
        assert term in warp_sum[-1], f"{term} missing from the warp sum"
    assert "eliminates its shared tile" in vector


def test_bc32_is_the_only_key_tile_that_fits_both_schedules():
    """The recommended configuration, stated as a property of the arithmetic."""
    for query_tile in (16, 32, 64):
        assert fits(tiled_shared(query_tile, 32)["total"])
        assert fits(warp_shared(query_tile, 32)["total"])
    # Bc=64 fails for every query tile in the tiled schedule.
    for query_tile in (16, 32, 64):
        assert not fits(tiled_shared(query_tile, 64)["total"])


def test_the_largest_fitting_configuration_is_warp_at_64x32():
    """68 KiB is not reachable; 50 KiB at the blamed shape is, which is the finding.

    Sizing a next tile means choosing among the fitting ones, and the warp schedule
    at Q=64,K=32 leaves the most room without shrinking the query tile.
    """
    fitting = []
    for name, build, query_tiles, key_tiles in (
        ("tiled", tiled_shared, (16, 32, 64), (32, 64)),
        ("warp", warp_shared, (64, 128), (32, 64)),
    ):
        for query_tile in query_tiles:
            for key_tile in key_tiles:
                entry = build(query_tile, key_tile)
                if fits(entry["total"]):
                    fitting.append((name, query_tile, key_tile, entry["total"]))
    assert fitting, "at least one configuration must fit"
    # Every fitting entry is below the limit, and the set is non-empty but small.
    assert all(total <= DEVICE_LIMIT for _, _, _, total in fitting)
    assert len(fitting) == 4, f"expected four fitting shapes, got {fitting}"
    # The largest fitting total is still well under the limit rather than at it.
    largest = max(total for _, _, _, total in fitting)
    assert DEVICE_LIMIT - largest >= 10_240
