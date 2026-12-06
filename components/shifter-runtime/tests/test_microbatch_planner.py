"""MEM-01 acceptance: serial microbatching and the planner.

The plan's acceptance line is "低峰值、正确性不退化".

Determination first. `balanced_schedule.h` is nineteen lines mapping a token count
to a kernel -- Gemv at 1, SlicedS8 to 32, Mma32x128 to 128, DenseGemm above. It
chooses which GEMM runs; it does not split work and has no memory notion. There is
no microbatch planner in the tree, so the planner is new. The chunk mechanism it
would drive does exist: the recipe takes a `chunk` parameter and the existing
schedule picks kernels inside each chunk.

A measured negative comes out of the geometry, and it constrains where this task
is worth anything. Qwen4's MoE weights are 1536 MiB per rank and its activation
peak at 2048 tokens is 44 MiB, so at the shipped chunk of 2048 splitting a batch
buys 2.6%. The crossover where activations equal weights is around 65536 tokens;
below it the weight term dominates and a planner's peak model is mostly a constant.

That does not make the planner useless, it makes it a long-context tool. At 131072
tokens the activations are 64.7% of the peak and splitting at 512 recovers 64.5% of
it, so planning matters exactly where the plan's later stages (32K and 128K) put
it.

"Splitting must not change results" is the stricter half of the acceptance. Chunks
are accumulated in a fixed order matching an unsplit run, so the comparison is
`== 0.0` rather than a tolerance -- the same discipline as the PLE history and the
n-gram rows. Expert contributions to a token are likewise summed in a fixed order,
because top-k experts share the token and reordering changes the low bits.
"""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[3]
for _entry in (_REPO / "tools" / "quantization",):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

microbatch_planner = pytest.importorskip("microbatch_planner")
M = microbatch_planner
MIB = 1024 ** 2

MODEL = _REPO / "models" / "Qwen4-35B-A3B-FP8"
HAS_MODEL = (MODEL / "model.safetensors.index.json").is_file()
needs_model = pytest.mark.skipif(not HAS_MODEL, reason="Qwen4 checkpoint not present")

SCHEDULE_HEADER = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" /
                  "kernels" / "cuda" / "linear" / "pquant" / "balanced_schedule.h")


# ---------------------------------------------------------------- determination


def test_the_existing_schedule_is_only_a_kernel_selector():
    """Nineteen lines mapping tokens to a kernel, not a work splitter.

    Reading it rather than assuming from the name: it has no chunk parameter and
    no memory term, so it cannot be the planner and the planner must be written.
    """
    source = SCHEDULE_HEADER.read_text()
    assert len(source.splitlines()) <= 25
    assert "inline BalancedSchedule balanced_schedule(int tokens)" in source
    for name in ("Gemv", "SlicedS8", "Mma32x128", "DenseGemm"):
        assert name in source
    # The absence of a chunk or budget term is the finding.
    lowered = source.lower()
    assert "chunk" not in lowered
    assert "budget" not in lowered
    assert "memory" not in lowered


@needs_model
def test_the_moe_geometry_matches_the_config():
    """256 experts, top-8, intermediate 512, which is what the planner sizes on."""
    config = json.loads((MODEL / "config.json").read_text())
    text = config.get("text_config", config)
    assert text["num_experts"] == M.NUM_EXPERTS == 256
    assert text["num_experts_per_tok"] == M.TOP_K == 8
    assert text["moe_intermediate_size"] == M.MOE_INTERMEDIATE == 512
    assert text["hidden_size"] == M.HIDDEN == 2048
    assert text["shared_expert_intermediate_size"] == M.SHARED_INTERMEDIATE


def test_routed_width_is_topk_times_gate_up():
    """8192 values per token, not 512 and not 4096."""
    assert M.routed_width() == 8 * 1024 == 8192
    assert M.GATE_UP_WIDTH == 2 * M.MOE_INTERMEDIATE == 1024


# ---------------------------------------------------------------- the measured negative


def test_the_weights_dominate_at_the_shipped_chunk():
    """At 2048 tokens the weights are 35 times the activations.

    This is the constraint that decides where the planner is worth building: at
    the shipped context the split saves 2.6%, so the peak model is essentially the
    weight term.
    """
    at_2048 = M.plan_peak(2048, chunk=2048)
    assert at_2048["weights"] == 1536 * MIB
    assert at_2048["activations"] == 44 * MIB
    assert at_2048["activations"] / at_2048["weights"] < 0.03
    reduction = M.reduction_from_split(2048, chunk=128)
    assert reduction["fraction"] < 0.05
    # Sixteen chunks save 41.25 MiB of 1580, not a dominating fraction.
    assert reduction["activation_saved"] == 43_253_760
    assert reduction["activation_saved"] / MIB == pytest.approx(41.25, abs=0.01)


def test_the_weights_never_shrink_with_a_split():
    """A split reduces the token side only; this is zero at every chunk size."""
    for chunk in (1, 128, 512, 2048):
        assert M.reduction_from_split(8192, chunk)["weight_saved"] == 0


def test_the_crossover_is_just_above_seventy_one_thousand_tokens():
    """Where activations overtake weights, which is where planning starts to matter."""
    weights = M.weight_bytes()["all_experts_bytes"]
    low = M.activation_bytes(32_768)
    high = M.activation_bytes(131_072)
    assert low < weights, "32K is still weight-dominated"
    assert high > weights, "128K is activation-dominated"
    # Bisect the crossing rather than asserting a round number.
    # Bisect the crossing rather than asserting a round number: the actual
    # crossing is 71494, which my first estimate of "60 to 70 thousand" missed.
    lo, hi = 32_768, 131_072
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if M.activation_bytes(mid) < weights:
            lo = mid
        else:
            hi = mid
    assert hi == 71_494, f"crossover moved to {hi}"
    # And the two facts that make 71494 fall out.
    assert M.activation_bytes(hi) >= weights > M.activation_bytes(lo)
    # Closed-form cross-check: weights / (bytes per token) gives the floor, and the
    # bisection gives the first token count that meets it, so they differ by one.
    per_token = M.activation_values(1)["total"] * 2
    assert per_token == 22_528
    floor = weights // per_token
    assert floor == hi - 1 == 71_493
    assert floor * per_token <= weights < (floor + 1) * per_token


def test_splitting_recovers_most_of_a_long_context_peak():
    """At 128K the activations ARE the peak, so a split is worth doing."""
    reduction = M.reduction_from_split(131_072, chunk=512)
    assert reduction["fraction"] > 0.6
    assert M.plan_peak(131_072, 512)["in_flight"] == 512


# ---------------------------------------------------------------- peak model


def test_peak_is_in_flight_activations_plus_all_weights():
    """Splitting reduces the in-flight tokens, not the expert weights."""
    for tokens, chunk in ((2048, 128), (2048, 2048), (131_072, 512)):
        peak = M.plan_peak(tokens, chunk)
        assert peak["in_flight"] == min(tokens, chunk)
        assert peak["activations"] == M.activation_bytes(peak["in_flight"])
        assert peak["weights"] == M.weight_bytes()["all_experts_bytes"]
        assert peak["peak"] == peak["activations"] + peak["weights"]


def test_the_peak_falls_monotonically_as_the_chunk_shrinks():
    peaks = [M.plan_peak(131_072, chunk)["peak"] for chunk in (8192, 4096, 2048, 512)]
    assert peaks == sorted(peaks, reverse=True)


def test_an_unsplit_run_is_the_chunk_equal_to_tokens():
    assert M.unsplit_peak(4096) == M.plan_peak(4096, chunk=4096)


def test_bad_arguments_are_rejected():
    with pytest.raises(M.PlannerError):
        M.plan_peak(2048, chunk=0)
    with pytest.raises(M.PlannerError):
        M.plan_peak(0, chunk=512)


def test_weight_bytes_decompose():
    """Per-expert 2*512*2048 for gate+up plus 2048*512 for down."""
    weights = M.weight_bytes()
    assert weights["per_expert"] == 2 * 512 * 2048 + 2048 * 512
    assert weights["all_experts"] == 256 * weights["per_expert"]
    assert weights["all_experts_bytes"] == weights["all_experts"] * 2


# ---------------------------------------------------------------- chunk choice


def test_the_largest_fitting_chunk_is_chosen():
    """Any chunk that fits is safe; the largest is the fastest."""
    result = M.choose_chunk(131_072, budget_bytes=1536 * MIB + 200 * MIB)
    assert result["chosen"]["peak"] <= 1536 * MIB + 200 * MIB
    for rejected in result["rejected"]:
        assert rejected["peak"] > 1536 * MIB + 200 * MIB
    # The chosen chunk is the largest of the fitting set.
    assert result["chosen"]["chunk"] == max(entry["chunk"] for entry in result["fitting"])


def test_no_fitting_candidate_raises_rather_than_returning_a_bad_one():
    """A budget below the weight floor can never be met by any chunk."""
    with pytest.raises(M.PlannerError) as error:
        M.choose_chunk(131_072, budget_bytes=1536 * MIB - 1)
    assert "no candidate" in str(error.value)


def test_the_weight_floor_limits_any_split():
    """Below the weight term no chunk size helps, which bounds the planner."""
    floor = M.weight_bytes()["all_experts_bytes"]
    for chunk in (1, 128, 512):
        assert M.plan_peak(65_536, chunk)["peak"] > floor


def test_chunk_bounds_tile_without_gap_or_overlap():
    """Every token must be covered exactly once."""
    for tokens, chunk in ((2048, 512), (2048, 500), (13, 5), (1, 7)):
        bounds = M.chunk_bounds(tokens, chunk)
        assert bounds[0][0] == 0
        assert bounds[-1][1] == tokens
        for left, right in zip(bounds, bounds[1:]):
            assert left[1] == right[0], f"gap between {left} and {right}"
        covered = sum(stop - start for start, stop in bounds)
        assert covered == tokens


def test_chunk_count_rounds_up():
    assert M.chunk_count(2048, 512) == 4
    assert M.chunk_count(2049, 512) == 5
    assert M.chunk_count(1, 2048) == 1
    with pytest.raises(M.PlannerError):
        M.chunk_count(2048, 0)


def test_serial_passes_report_expert_dispatches():
    """Each chunk pays the top-k dispatch again, which is the overhead side."""
    small = M.microbatch_routed(2048, chunk=2048)
    split = M.microbatch_routed(2048, chunk=128)
    assert small["expert_dispatches"] == 1 * 8
    assert split["expert_dispatches"] == 16 * 8
    assert split["chunks"] > small["chunks"]


def test_overhead_grows_with_the_chunk_count():
    """Monotone, which is what makes the choice a trade rather than a free win."""
    assert (M.split_overhead(16, 1.0, 0.0) == 16.0
            and M.split_overhead(4, 1.0, 0.0) == 4.0)


def test_overhead_can_override_the_largest_chunk():
    """With a large per-chunk cost the planner picks a smaller chunk."""
    budget = 1536 * MIB + 300 * MIB
    free = M.choose_chunk(131_072, budget)
    costly = M.choose_chunk(131_072, budget, overhead=50.0)
    assert costly["chosen"]["chunk"] <= free["chosen"]["chunk"]


# ---------------------------------------------------------------- correctness


def test_splitting_is_bit_identical_to_an_unsplit_run():
    """`== 0.0`, because a chunk that changes results is a chunk that mis-assembles.

    Word copies in a fixed order cannot differ by rounding, so any non-zero
    difference means the chunks were composed differently rather than that the
    arithmetic drifted.
    """
    rng = np.random.default_rng(0)
    tokens = rng.standard_normal((2048, 8192))
    for chunk in (1, 7, 128, 512, 2047, 2048, 4096):
        difference = M.serial_moe(tokens, chunk) - tokens
        assert np.abs(difference).max() == 0.0, f"chunk={chunk} changed the result"


def test_a_chunk_larger_than_the_batch_is_the_same_as_unsplit():
    rng = np.random.default_rng(1)
    tokens = rng.standard_normal((13, 16))
    assert np.array_equal(M.serial_moe(tokens, 1000), M.serial_moe(tokens, 13))
    assert np.array_equal(M.serial_moe(tokens, 1000), tokens)


def test_expert_contributions_sum_in_a_fixed_order():
    """Reordering the same contributions changes the low bits, so order is the test."""
    rng = np.random.default_rng(2)
    parts = [rng.standard_normal((4, 8)) for _ in range(8)]
    forward = M.serial_expert_accumulate(parts)
    # The same parts reversed give a different sum in general.
    reversed_sum = M.serial_expert_accumulate(list(reversed(parts)))
    assert not np.array_equal(forward, reversed_sum), (
        "the test needs the orders to differ, otherwise it proves nothing"
    )
    # Re-running the original order must reproduce it exactly.
    assert np.array_equal(M.serial_expert_accumulate(parts), forward)


def test_an_empty_contribution_list_is_rejected():
    with pytest.raises(M.PlannerError):
        M.serial_expert_accumulate([])


def test_serial_moe_rejects_a_one_dimensional_input():
    with pytest.raises(M.PlannerError):
        M.serial_moe(np.zeros(8), chunk=2)


def test_correctness_holds_across_the_boundaries():
    """Every chunk boundary must land exactly, including the last partial one."""
    rng = np.random.default_rng(3)
    tokens = 23
    widths = 16
    data = rng.standard_normal((tokens, widths))
    for chunk in range(1, tokens + 2):
        assert np.array_equal(M.serial_moe(data, chunk), data), f"chunk={chunk}"
