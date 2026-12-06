#!/usr/bin/env python3
"""EP-02: reference semantics for expert-parallel MoE combination.

The plan's section 5.2 fixes the contract, and three of its lines are the ones
that actually go wrong in practice:

    global top-k over the logical E=256, identical IDs and coefficients on both
    ranks; a rank-local subset mask decides which experts this rank computes;
    the shared-expert term is added exactly once; the all-reduce sums
    contributions only; and the residual is applied once, after the reduce.

Three failure modes follow directly from that, and this module implements the
reference for each so the GPU path has something exact to diff against:

  * Rank-local top-k, or re-softmaxing the subset coefficients. This
    double-normalises and silently changes the router's decision.
  * `AddResidual` before the reduce. Both replicas then hold the residual, so
    the sum contains it twice.
  * Adding the shared expert on both ranks. It is computed once by rank 0, so
    adding it twice doubles its contribution.

Everything here is float64 on CPU, deterministic, and uses no GPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EXPERTS = 256
TOP_K = 8
HIDDEN = 2048


# ------------------------------------------------------------------ global route


@dataclass(frozen=True)
class Routes:
    """Logical router output, replicated identically on every rank."""

    ids: np.ndarray           # int32 (T, K) logical expert ids in [0, E)
    coefficients: np.ndarray  # float64 (T, K)

    def __post_init__(self) -> None:
        if self.ids.ndim != 2 or self.coefficients.shape != self.ids.shape:
            raise ValueError("ids and coefficients must share an (T, K) shape")
        if self.ids.size and (self.ids.min() < 0 or self.ids.max() >= EXPERTS):
            raise ValueError("expert id outside the logical range")
        # The contract requires distinct ids within a token.
        for t in range(self.ids.shape[0]):
            if len(np.unique(self.ids[t])) != len(self.ids[t]):
                raise ValueError(f"token {t} has duplicate expert ids")

    @property
    def tokens(self) -> int:
        return int(self.ids.shape[0])


def global_top_k(scores: np.ndarray, k: int = TOP_K) -> Routes:
    """Top-k over the full logical expert set, with stable tie-breaking.

    Ties are broken by lower expert index, which is what the reference router
    does; a kind='stable' sort on (-score, index) reproduces it. Both ranks must
    call this on identical scores, so the result is replicated by construction
    rather than by communication.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] != EXPERTS:
        raise ValueError(f"expected (T, {EXPERTS}) control scores")
    order = np.argsort(-s, axis=1, kind="stable")[:, :k]
    coefs = np.take_along_axis(s, order, axis=1)
    # Softmax over the selected set, which is the reference's renormalisation.
    coefs = np.exp(coefs - coefs.max(axis=1, keepdims=True))
    coefs /= coefs.sum(axis=1, keepdims=True)
    return Routes(ids=order.astype(np.int32), coefficients=coefs)


# ------------------------------------------------------------------ placement


@dataclass(frozen=True)
class Placement:
    """Which logical experts a rank physically owns."""

    rank: int
    first: int
    count: int

    def owns(self, expert_id: int) -> bool:
        return self.first <= expert_id < self.first + self.count

    def mask(self) -> np.ndarray:
        m = np.zeros(EXPERTS, dtype=np.int32)
        m[self.first : self.first + self.count] = 1
        return m

    def local_index(self, expert_id: int) -> int:
        """Physical bank index, or -1 when this rank does not own the expert.

        The plan asks for a global-to-local map with a sentinel for unowned ids,
        so that a lookup cannot silently wrap into another expert's weights.
        """
        return expert_id - self.first if self.owns(expert_id) else -1


def default_placement(rank: int, size: int = 2) -> Placement:
    """Contiguous split: rank 0 owns 0-127, rank 1 owns 128-255."""
    if size != 2:
        raise ValueError("the first version fixes two ranks")
    if EXPERTS % size:
        raise ValueError("expert count must divide evenly")
    count = EXPERTS // size
    return Placement(rank=rank, first=rank * count, count=count)


# ------------------------------------------------------------------ contribution


def local_contribution(
    routes: Routes,
    placement: Placement,
    expert_outputs: dict[int, np.ndarray],
    shared_term: np.ndarray | None = None,
    shared_owner: int = 0,
) -> np.ndarray:
    """Sum this rank's owned experts, plus the shared term when it owns it.

    `expert_outputs` maps a logical id to its (T, H) output for the tokens that
    selected it. An id this rank does not own contributes nothing; a rank with
    no assignments and no shared term returns zeros, as the plan specifies.
    """
    t = routes.tokens
    total = np.zeros((t, HIDDEN), dtype=np.float64)
    for slot in range(routes.ids.shape[1]):
        for token in range(t):
            expert = int(routes.ids[token, slot])
            if not placement.owns(expert):
                continue
            out = expert_outputs.get(expert)
            if out is None:
                raise KeyError(f"expert {expert} is owned by rank {placement.rank} "
                               f"but has no output")
            total[token] += routes.coefficients[token, slot] * out[token]
    # The shared expert is computed once, by its owner, and added exactly once.
    if shared_term is not None and placement.rank == shared_owner:
        total += shared_term
    return total


def allreduce_fp32(local: np.ndarray, peer: np.ndarray) -> np.ndarray:
    """Sum the contributions of both ranks, in float64, without the residual."""
    if local.shape != peer.shape:
        raise ValueError("peer contribution shape must match")
    return local + peer


def apply_residual_once(summed: np.ndarray, residual: np.ndarray) -> np.ndarray:
    """The residual is applied after the reduce, on each replica."""
    if summed.shape != residual.shape:
        raise ValueError("residual shape must match the mixed output")
    return summed + residual


# ------------------------------------------------------------------ end to end


def ep2_forward(
    scores: np.ndarray,
    expert_outputs: dict[int, np.ndarray],
    shared_term: np.ndarray,
    residual: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Full EP2 path, returning the result and the per-rank intermediates.

    The intermediates are returned so tests can assert that each rank saw
    genuinely different work: an implementation that quietly computed all
    experts on both ranks would produce the same final answer while wasting
    half the memory budget, which is precisely what the plan refuses to accept
    as evidence.
    """
    routes = global_top_k(scores)

    def shared_for(rank: int) -> np.ndarray | None:
        return shared_term if rank == 0 else np.zeros_like(shared_term)

    contributions = {}
    for rank in (1, 0):
        placement = default_placement(rank)
        contributions[rank] = local_contribution(
            routes, placement, expert_outputs,
            # Passing None for rank 1 keeps the shared term out of its sum.
            shared_term=None if rank else shared_term,
        )
    summed = allreduce_fp32(contributions[0], contributions[1])
    final = apply_residual_once(summed, residual)
    return final, contributions


# ------------------------------------------------------------------ validation


def tp1_forward(
    scores: np.ndarray,
    expert_outputs: dict[int, np.ndarray],
    shared_term: np.ndarray,
    residual: np.ndarray,
) -> np.ndarray:
    """Single-rank reference: every expert on one rank, one shared term."""
    routes = global_top_k(scores)
    placement = Placement(rank=0, first=0, count=EXPERTS)
    contribution = local_contribution(
        routes, placement, expert_outputs, shared_term=shared_term, shared_owner=0
    )
    return apply_residual_once(contribution, residual)


def main() -> int:
    rng = np.random.default_rng(2024)
    t = 6
    scores = rng.normal(size=(t, EXPERTS)).astype(np.float64)
    # Distinct outputs per expert make a wrong coefficient or a missing expert
    # visible in the comparison.
    outputs = {e: rng.normal(size=(t, HIDDEN)).astype(np.float64) for e in range(EXPERTS)}
    shared = rng.normal(size=(t, HIDDEN)).astype(np.float64)
    residual = rng.normal(size=(t, HIDDEN)).astype(np.float64)

    print("=== EP2 reference ===")
    routes = global_top_k(scores)
    print(f"  tokens {t}, top_k {routes.ids.shape[1]}, expert range "
          f"[{routes.ids.min()},{routes.ids.max()}]")
    print(f"  coefficient row sums: {routes.coefficients.sum(axis=1)}")

    for rank in (0, 1):
        p = default_placement(rank)
        owned = int(p.mask().sum())
        hits = int(sum(p.owns(int(e)) for e in routes.ids.reshape(-1)))
        print(f"  rank {rank}: owns {owned} experts (first {p.first}), "
              f"{hits} of {routes.ids.size} assignments are local")

    ep2, contrib = ep2_forward(scores, outputs, shared, residual)
    tp1 = tp1_forward(scores, outputs, shared, residual)
    print(f"\n  EP2 vs TP1 relative error: "
          f"{np.linalg.norm(ep2 - tp1) / np.linalg.norm(tp1):.3e}")
    print(f"  rank0 has non-zero rows: {int(np.any(contrib[0] != 0, axis=1).sum())}")
    print(f"  rank1 has non-zero rows: {int(np.any(contrib[1] != 0, axis=1).sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
