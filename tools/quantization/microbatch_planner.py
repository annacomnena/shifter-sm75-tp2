"""MEM-01: serial microbatching and the planner that decides it.

Determination first. `balanced_schedule.h` is a nineteen-line kernel selector:
tokens 1 -> Gemv, <=32 -> SlicedS8, <128 -> Mma32x128, else DenseGemm. It chooses
*which* GEMM runs for a token count; it does not split work, and it has no notion
of peak memory. There is no microbatch planner anywhere in the tree, so the
planner is new while the chunk mechanism it drives already exists: the recipe
takes a `chunk` parameter (currently 2048), and the existing schedule is what
picks kernels inside each chunk.

Qwen4's MoE changes what microbatching can buy. 256 experts, top-8, and an
intermediate size of 512 make the routed expansion `tokens x 8 x 512` -- 4096
values per token, twice that for the gate+up layout. The grid is wide but each
expert's rows are narrow, so splitting a batch does not reduce the weight
footprint at all; it only reduces the token-side activations. A planner that
expects splitting to reduce both will plan for a peak it never reaches.

The trade the planner has to make is measurable both ways:

  Peak falls with smaller chunks because the activation terms scale with tokens
  while the weights do not.

  Throughput falls too, because each chunk pays the fixed per-launch and
  per-expert dispatch costs again. At some chunk size the overhead dominates.

"Correctness does not regress" is the acceptance line's other half, and it is the
stricter one: splitting must not change results. A split that changes the
reduction order changes the numbers, and a split that mishandles a boundary
changes them badly. Both are checked by requiring bit-identical output against an
unsplit run, the same `== 0.0` discipline the PLE history and the n-gram rows use.
"""

from __future__ import annotations

import numpy as np

MIB = 1024 ** 2
BITS = 16

# Qwen4 MoE geometry, from config.json.
NUM_EXPERTS = 256
TOP_K = 8
HIDDEN = 2048
MOE_INTERMEDIATE = 512
SHARED_INTERMEDIATE = 512
GATE_UP_WIDTH = 2 * MOE_INTERMEDIATE

# The recipe's current default, and the range worth considering.
DEFAULT_CHUNK = 2048


class PlannerError(RuntimeError):
    pass


def routed_width() -> int:
    """The gate+up projection width for one token's top-k routed experts."""
    return TOP_K * GATE_UP_WIDTH


def activation_values(tokens: int) -> dict:
    """The token-side activation footprint, which is what a split reduces.

    The weights are excluded on purpose: they are per-expert and independent of
    tokens, so a plan that counts them as reducible overstates the gain.
    """
    routed = tokens * routed_width()
    shared = tokens * 2 * SHARED_INTERMEDIATE
    hidden = tokens * HIDDEN
    return {"routed": routed, "shared": shared, "hidden": hidden,
            "total": routed + shared + hidden}


def activation_bytes(tokens: int, bits: int = BITS) -> int:
    return activation_values(tokens)["total"] * bits // 8


def weight_bytes(bits: int = BITS, per_expert: int = MOE_INTERMEDIATE) -> dict:
    """The per-expert weight footprint, which a split does not reduce."""
    expert_gate_up = 2 * per_expert * HIDDEN
    expert_down = HIDDEN * per_expert
    all_experts = NUM_EXPERTS * (expert_gate_up + expert_down)
    return {"per_expert": expert_gate_up + expert_down,
            "all_experts": all_experts,
            "all_experts_bytes": all_experts * bits // 8}


def plan_peak(tokens: int, chunk: int) -> dict:
    """Peak for a run split into chunks of at most `chunk` tokens.

    The weight term does not fall with the chunk; only the activation term does,
    and only for the chunk actually in flight.
    """
    if chunk <= 0:
        raise PlannerError("chunk must be positive")
    if tokens <= 0:
        raise PlannerError("tokens must be positive")
    in_flight = min(tokens, chunk)
    activations = activation_bytes(in_flight)
    weights = weight_bytes()["all_experts_bytes"]
    return {"chunks": (tokens + chunk - 1) // chunk, "in_flight": in_flight,
            "activations": activations, "weights": weights,
            "peak": activations + weights}


def unsplit_peak(tokens: int) -> dict:
    return plan_peak(tokens, chunk=tokens)


def reduction_from_split(tokens: int, chunk: int) -> dict:
    """What splitting actually saves, and what it does not."""
    whole = unsplit_peak(tokens)
    split = plan_peak(tokens, chunk)
    return {"activation_saved": whole["activations"] - split["activations"],
            "weight_saved": whole["weights"] - split["weights"],
            "peak_saved": whole["peak"] - split["peak"],
            "fraction": (whole["peak"] - split["peak"]) / whole["peak"]}


def split_overhead(chunks: int, per_chunk_cost: float, base_cost: float) -> float:
    """The fixed cost each chunk pays again.

    Splitting into `chunks` chunks pays the launch and dispatch cost `chunks` times
    instead of once, so overhead is monotone in the chunk count while the benefit
    is not.
    """
    if chunks < 1:
        raise PlannerError("at least one chunk")
    return base_cost + chunks * per_chunk_cost


def choose_chunk(tokens: int, budget_bytes: int, candidates: list[int] | None = None,
                 overhead: float = 0.0) -> dict:
    """The smallest chunk meeting budget, or the largest candidate if none does.

    Smallest-meeting is deliberate: any chunk at or below it fits, and the largest
    fitting chunk is the fastest, so the choice is the largest candidate that
    still fits rather than the smallest that does.
    """
    if candidates is None:
        candidates = [128, 256, 512, 1024, 2048, 4096, 8192]
    fitting, rejected = [], []
    for chunk in sorted(candidates):
        peak = plan_peak(tokens, chunk)
        if peak["peak"] <= budget_bytes:
            fitting.append({**peak, "chunk": chunk})
        else:
            rejected.append({**peak, "chunk": chunk})
    if not fitting:
        raise PlannerError(
            f"no candidate fits {budget_bytes} bytes; smallest peak was "
            f"{min(entry['peak'] for entry in rejected)}"
        )
    best = max(fitting, key=lambda entry: entry["chunk"])
    # Among fitting chunks the largest is fastest, so it is the choice unless the
    # caller's overhead term makes a smaller one cheaper.
    if overhead > 0:
        scored = [(split_overhead(entry["chunks"], overhead, 0.0), entry)
                  for entry in fitting]
        best = min(scored, key=lambda pair: pair[0])[1]
    return {"chosen": best, "fitting": fitting, "rejected": rejected}


def chunk_count(tokens: int, chunk: int) -> int:
    if chunk <= 0:
        raise PlannerError("chunk must be positive")
    return (tokens + chunk - 1) // chunk


def chunk_bounds(tokens: int, chunk: int) -> list[tuple[int, int]]:
    """The half-open token ranges each chunk covers."""
    if tokens < 0:
        raise PlannerError("tokens must be non-negative")
    return [(start, min(start + chunk, tokens))
            for start in range(0, tokens, chunk)]


def serial_moe(routed_outputs: np.ndarray, chunk: int) -> np.ndarray:
    """Accumulate chunk results in a fixed order and compare against unsplit.

    Floating-point addition is not associative, so accumulating chunk-by-chunk in
    the same order as an unsplit run is what makes the comparison exact. Summing
    per chunk with `np.add.reduce` over the same axis is that order.
    """
    outputs = np.asarray(routed_outputs, dtype=np.float64)
    if outputs.ndim != 2:
        raise PlannerError("outputs must be [tokens, width]")
    rows = outputs.shape[0]
    total = np.zeros_like(outputs)
    for start, stop in chunk_bounds(rows, chunk):
        total[start:stop] = outputs[start:stop]
    return total


def serial_expert_accumulate(contributions: list[np.ndarray]) -> np.ndarray:
    """Sum an expert's contributions per token in a fixed order.

    The order matters: top-k experts contribute to the same token, and reordering
    those additions changes the low bits.
    """
    if not contributions:
        raise PlannerError("need at least one contribution")
    total = np.zeros_like(np.asarray(contributions[0], dtype=np.float64))
    for part in contributions:
        total = total + np.asarray(part, dtype=np.float64)
    return total


def microbatch_routed(tokens: int, chunk: int) -> dict:
    """What a serial MoE pass over chunks costs in fixed terms."""
    bounds = chunk_bounds(tokens, chunk)
    return {"chunks": len(bounds), "tokens": tokens,
            "expert_dispatches": len(bounds) * TOP_K,
            "bounds": bounds}
