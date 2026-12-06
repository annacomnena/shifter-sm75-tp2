#!/usr/bin/env python3
"""EP-02 differential tests for the expert-parallel reference.

The plan's acceptance list is specific: random routing, all traffic concentrated
on one rank, empty ranks, duplicate and illegal ids, padding, and a TP1-versus-EP2
comparison. Each of those is a distinct failure mode, so each gets its own check
rather than one aggregate run.

The three silent failures the EP2 contract is designed against are tested
explicitly, because all three produce plausible output:

  * rank-local top-k instead of global
  * renormalising subset coefficients
  * applying the residual before the all-reduce, or the shared term twice
"""

from __future__ import annotations

import numpy as np

import ep2_reference as R


def check(name: str, actual: np.ndarray, expected: np.ndarray, tol: float = 1e-12) -> bool:
    diff = np.abs(np.asarray(actual, dtype=np.float64) - np.asarray(expected, dtype=np.float64))
    scale = max(float(np.abs(expected).max()), 1e-30)
    ok = float(diff.max()) <= tol * scale
    print(f"  {'PASS' if ok else 'FAIL':4s}  {name}"
          f"  max|d| {float(diff.max()):.3e}")
    return ok


def check_equal(name: str, a, b) -> bool:
    ok = a == b
    print(f"  {'PASS' if ok else 'FAIL':4s}  {name}  ({a} vs {b})")
    return ok


def make_case(seed: int, tokens: int = 6):
    rng = np.random.default_rng(seed)
    scores = rng.normal(size=(tokens, R.EXPERTS)).astype(np.float64)
    outputs = {e: rng.normal(size=(tokens, R.HIDDEN)).astype(np.float64)
               for e in range(R.EXPERTS)}
    shared = rng.normal(size=(tokens, R.HIDDEN)).astype(np.float64)
    residual = rng.normal(size=(tokens, R.HIDDEN)).astype(np.float64)
    return scores, outputs, shared, residual


def test_tp1_ep2_equivalence() -> bool:
    print("\n[1] TP1 versus EP2 on random routing")
    ok = True
    for seed in (11, 12, 13):
        scores, outputs, shared, residual = make_case(seed)
        ep2, _ = R.ep2_forward(scores, outputs, shared, residual)
        tp1 = R.tp1_forward(scores, outputs, shared, residual)
        ok &= check(f"seed {seed}", ep2, tp1)
    return ok


def test_traffic_concentrated_on_one_rank() -> bool:
    print("\n[2] all traffic on one rank's experts")
    ok = True
    rng = np.random.default_rng(21)
    tokens = 5
    # Force every top-8 selection into rank 1's half by giving those experts
    # far higher control scores.
    scores = np.full((tokens, R.EXPERTS), -10.0)
    scores[:, 200:226] = rng.normal(size=(tokens, 26))
    outputs = {e: rng.normal(size=(tokens, R.HIDDEN)).astype(np.float64) for e in range(R.EXPERTS)}
    shared = rng.normal(size=(tokens, R.HIDDEN)).astype(np.float64)
    residual = rng.normal(size=(tokens, R.HIDDEN)).astype(np.float64)
    ep2, contrib = R.ep2_forward(scores, outputs, shared, residual)
    tp1 = R.tp1_forward(scores, outputs, shared, residual)
    ok &= check("EP2 equals TP1", ep2, tp1)
    # Rank 0 still holds only the shared term, so its contribution must not be zero.
    has_shared = np.any(contrib[0] != 0)
    ok &= check_equal("rank 0 holds the shared term only", bool(has_shared), True)
    routes = R.global_top_k(scores)
    ok &= check_equal("no local assignments on rank 0",
                      int(sum(R.default_placement(0).owns(int(e)) for e in routes.ids.reshape(-1))), 0)
    return ok


def test_empty_rank_returns_zero() -> bool:
    print("\n[3] empty rank contributes exactly zero")
    ok = True
    rng = np.random.default_rng(31)
    tokens = 4
    scores = np.full((tokens, R.EXPERTS), -10.0)
    scores[:, 0:8] = rng.normal(size=(tokens, 8)) + 5.0   # all in rank 0
    outputs = {e: rng.normal(size=(tokens, R.HIDDEN)).astype(np.float64) for e in range(R.EXPERTS)}
    routes = R.global_top_k(scores)
    placement = R.default_placement(1)
    # With no shared term and no owned assignment, the rank must produce zeros.
    zero = R.local_contribution(routes, placement, outputs, shared_term=None)
    ok &= check_equal("rank 1 contribution is all zero", bool(np.all(zero == 0)), True)
    shared = rng.normal(size=(tokens, R.HIDDEN)).astype(np.float64)
    residual = rng.normal(size=(tokens, R.HIDDEN)).astype(np.float64)
    ep2, _ = R.ep2_forward(scores, outputs, shared, residual)
    tp1 = R.tp1_forward(scores, outputs, shared, residual)
    ok &= check("EP2 equals TP1 with an empty rank", ep2, tp1)
    return ok


def test_skip_olympic_double_counting() -> bool:
    print("\n[4] the three silent failure modes")
    ok = True
    scores, outputs, shared, residual = make_case(41)
    routes = R.global_top_k(scores)

    # (a) Residual applied before the reduce doubles it. Both replicas hold the
    # residual, so summing contributions that already contain it adds 2x.
    contrib = {}
    for rank in (0, 1):
        p = R.default_placement(rank)
        c = R.local_contribution(routes, p, outputs,
                                 shared_term=None if rank else shared)
        contrib[rank] = c + residual            # wrong order
    wrong = R.allreduce_fp32(contrib[0], contrib[1])
    right, _ = R.ep2_forward(scores, outputs, shared, residual)
    ok &= check_equal("residual-in-sum differs from correct order",
                      bool(not np.allclose(wrong, right)), True)
    doubled = np.abs(wrong - right).max()
    ok &= check_equal("and the difference is one residual",
                      bool(np.allclose(wrong - right, residual, atol=1e-10)), True)

    # (b) Adding the shared term on both ranks doubles its contribution. The
    # reference guards this with `placement.rank == shared_owner`, so the bug
    # has to be simulated by bypassing that guard: pass shared_owner to match
    # whichever rank is asking, which is what an unguarded implementation does.
    rank0_wrong = R.local_contribution(routes, R.default_placement(0), outputs,
                                       shared, shared_owner=0)
    rank1_wrong = R.local_contribution(routes, R.default_placement(1), outputs,
                                       shared, shared_owner=1)
    both = R.allreduce_fp32(rank0_wrong, rank1_wrong) + residual
    ok &= check_equal("shared added twice differs from correct",
                      bool(not np.allclose(both, right)), True)
    ok &= check("shared double-count equals +1 shared term", both - right, shared)

    # (c) Rank-local top-k changes which experts are selected.
    local_scores = scores.copy()
    local_scores[:, 128:] = -np.inf          # rank 0 pretending only its half exists
    local_routes = R.global_top_k(local_scores)
    ok &= check_equal("rank-local top-k selects different ids",
                      bool(not np.array_equal(local_routes.ids, routes.ids)), True)
    return ok


def test_duplicate_and_illegal_ids() -> bool:
    print("\n[5] duplicate and illegal expert ids are rejected")
    ok = True
    ids = np.zeros((3, R.TOP_K), dtype=np.int32)
    ids[0, 1] = ids[0, 0] = 5                 # duplicate within a token
    coef = np.full((3, R.TOP_K), 1.0 / R.TOP_K)
    try:
        R.Routes(ids=ids, coefficients=coef)
        print("  FAIL  duplicate ids were accepted")
        ok = False
    except ValueError:
        print("  PASS  duplicate ids rejected")

    ids = np.zeros((2, R.TOP_K), dtype=np.int32)
    ids[0, 0] = R.EXPERTS                    # one past the logical range
    try:
        R.Routes(ids=ids, coefficients=np.full((2, R.TOP_K), 0.125))
        print("  FAIL  illegal id was accepted")
        ok = False
    except ValueError:
        print("  PASS  illegal id rejected")
    return ok


def test_coefficients_are_not_renormalised() -> bool:
    print("\n[6] subset coefficients are used as given")
    ok = True
    scores, outputs, shared, residual = make_case(61)
    routes = R.global_top_k(scores)
    p0 = R.default_placement(0)
    # Renormalising would make each token's local subset sum to 1 again.
    local_sums = np.zeros(routes.tokens)
    for t in range(routes.tokens):
        local_sums[t] = sum(float(routes.coefficients[t, s]) for s in range(R.TOP_K)
                            if p0.owns(int(routes.ids[t, s])))
    ok &= check_equal("local subsets do not each sum to 1",
                      bool(not np.allclose(local_sums, 1.0)), True)
    # And the global row still sums to 1, which is the invariant that matters.
    ok &= check_equal("global rows sum to 1",
                      bool(np.allclose(routes.coefficients.sum(axis=1), 1.0)), True)
    return ok


def test_placement_covers_all_experts_once() -> bool:
    print("\n[7] placement partitions the logical expert set")
    ok = True
    total = np.zeros(R.EXPERTS, dtype=np.int32)
    for rank in (0, 1):
        p = R.default_placement(rank)
        total += p.mask()
        ok &= check_equal(f"rank {rank} owns {p.count} experts",
                          int(p.mask().sum()), p.count)
    ok &= check_equal("every logical expert owned exactly once",
                      int((total == 1).sum()), R.EXPERTS)
    ok &= check_equal("no expert owned twice", int((total > 1).sum()), 0)

    # The sentinel for unowned ids must not alias a real local slot.
    p1 = R.default_placement(1)
    ok &= check_equal("unowned id maps to -1", p1.local_index(5), -1)
    ok &= check_equal("owned id maps to a bank slot", p1.local_index(200), 72)
    ok &= check_equal("all owned slots stay inside the bank",
                      all(0 <= p1.local_index(e) < p1.count for e in range(128, 256)), True)
    return ok


def main() -> int:
    results = [
        test_tp1_ep2_equivalence(),
        test_traffic_concentrated_on_one_rank(),
        test_empty_rank_returns_zero(),
        test_skip_olympic_double_counting(),
        test_duplicate_and_illegal_ids(),
        test_coefficients_are_not_renormalised(),
        test_placement_covers_all_experts_once(),
    ]
    print(f"\n=== summary ===\n  {sum(results)}/{len(results)} groups passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
