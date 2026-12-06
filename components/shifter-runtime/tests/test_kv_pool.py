"""MEM-02 acceptance: elastic KV/indexer pool.

The plan's acceptance line is "多请求准入、release/prefix/rollback".

Determination first, and it splits the task rather than closing it: the
`kv_cache/append` tree is real and already accepts Qwen4's attention geometry.
`kv_cache_append_prefix` takes `full_geometry = ne[0] == 256 && (ne[1] == 2 ||
ne[1] == 4)`, and Qwen4's attention is 2 heads of 256, so it takes the full path
rather than the 8-head 128-dim paged one. The indexer is supported nowhere: both
`validate_paged_cache` and `validate_cyclic_cache` require `num_kv_heads == 8`, and
the cyclic path also requires `capacity == 2048 || 4096` from a hardcoded
registry, so a 1-head 128-dim cache is rejected by both.

That makes this existing-but-needs-a-second-kind, and the pool is what has to
admit both. The indexer is a quarter of the full-attention state, so a pool that
charges only the attention cache admits a quarter too many -- 15 requests where 12
fit at 32K with two slots in 19 GiB -- and the extras fail at allocation, which is
the wrong place to discover the mistake.

Each of the four behaviours fails differently:

  Charge both caches, or admission lies.

  Release every kind, or a quarter leaks per request and nothing fails until the
  pool has churned several times.

  Reference-count prefix sharing, because a plain free corrupts the surviving
  request's keys into plausible attention rather than a crash.

  Roll back the allocation map and not merely a count, because restoring a count
  while leaving freed pages allocated makes the next reservation take a page a
  released request's neighbour still reads.
"""

from pathlib import Path
import sys

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[3]
for _entry in (_REPO / "tools" / "quantization",):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

kv_pool = pytest.importorskip("kv_pool")
K = kv_pool
MIB = 1024 ** 2

APPEND_SOURCE = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" /
                 "kernels" / "cuda" / "kv_cache" / "append" / "kv_cache_append.cpp")

SIXTEEN_GIB = 16 * 1024 ** 3
NINETEEN_GIB = 19 * 1024 ** 3


# ---------------------------------------------------------------- determination


def test_the_runtime_accepts_qwen4s_attention_geometry():
    """2 heads of 256 takes the full path, not the 8-head 128-dim paged one."""
    assert K.runtime_accepts_attention()
    assert K.ATTENTION_KV_HEADS == 2 and K.ATTENTION_HEAD_DIM == 256
    # The paged/cyclic geometry the same file hardcodes is a different shape.
    assert K.ATTENTION_KV_HEADS != K.RUNTIME_KV_HEADS
    assert K.ATTENTION_HEAD_DIM != K.RUNTIME_HEAD_DIM


def test_the_runtime_rejects_the_indexer_geometry():
    """1 head of 128 matches neither the paged nor the cyclic validator."""
    assert not K.runtime_accepts_indexer()
    assert K.INDEXER_KV_HEADS == 1 and K.INDEXER_HEAD_DIM == 128
    # Both validators require the paged head count, so neither accepts it.
    assert K.INDEXER_KV_HEADS != K.RUNTIME_KV_HEADS


def test_the_full_geometry_branch_is_in_the_source():
    """Read the branch rather than trusting the constants' names."""
    source = APPEND_SOURCE.read_text()
    assert "kFullHeadDim" in source and "kFullHeadDim   = 256" in source
    assert "k.ne[1] == 2 || k.ne[1] == 4" in source, (
        "the full-geometry test is what lets a 2-head layer through"
    )
    assert "kKVHeads       = 8" in source


def test_the_indexer_channel_now_exists_but_only_as_storage():
    """The layout and write kernel exist; the append dispatch still does not take them.

    When this test was written the tree had no indexer channel at all, which was the
    finding. The layout and a write kernel now exist, so the assertion changes to
    what is actually true: storage primitives are present, while the append path --
    the part that must widen its hardcoded head count -- is unchanged.
    """
    tree = APPEND_SOURCE.parents[1]
    hits = sorted(path.name for path in tree.rglob("*")
                  if path.is_file() and path.suffix in (".h", ".cpp", ".cu", ".cuh")
                  and "indexer" in path.read_text(errors="ignore").lower())
    assert "indexer.cuh" in hits, f"the indexer write kernel is missing: {hits}"
    assert "layout.cuh" in hits
    # The layout declares a 128-wide, single-head, single-plane indexer cache.
    layout = (tree / "kernels" / "layout.cuh").read_text()
    assert "IndexerLayout = QuantizedRowLayout<kIndexerHeadDim, 1>" in layout
    # The append dispatch still validates against the attention geometry, so the
    # two hardcoded head checks remain the blocker for wiring this up end to end.
    append = APPEND_SOURCE.read_text()
    assert append.count("num_kv_heads != kKVHeads") >= 2


def test_the_cyclic_capacity_registry_is_hardcoded():
    """Only 2048 and 4096 are registered, so a long-context cyclic cache is refused."""
    assert K.REGISTERED_CYCLIC_CAPACITIES == (2048, 4096)
    for capacity in (8192, 32768):
        assert not K.runtime_accepts_cyclic(capacity), (
            "a capacity outside the registry must be refused"
        )
    # Even at a registered capacity the head count still excludes the indexer:
    # the registry and the head check are two independent refusals.
    for capacity in K.REGISTERED_CYCLIC_CAPACITIES:
        assert not K.runtime_accepts_cyclic(capacity, kv_heads=K.INDEXER_KV_HEADS)
    # The attention's 2 heads would also be refused here, which is why Qwen4's
    # attention goes through the paged path rather than the cyclic one.
    assert not K.runtime_accepts_cyclic(2048, kv_heads=K.ATTENTION_KV_HEADS)


# ---------------------------------------------------------------- geometry


def test_the_indexer_is_three_point_one_two_five_percent_of_attention():
    """20480 and 640 bytes per token across ten full-attention layers.

    The indexer share is 3.125%, not 25%. I originally recorded 25% after counting
    a value plane the indexer does not have (overstating by 2) and counting per
    token rather than per compressed key (overstating by 4). Together that is the
    eightfold error this asserts against.
    """
    assert K.attention_kv_per_token() == 20480
    assert K.indexer_kv_per_token() == 640
    assert K.indexer_kv_per_token() / K.attention_kv_per_token() == 0.03125
    assert K.state_per_token()["total"] == 21120
    # The wrong figure, kept so the factor is pinned rather than remembered.
    wrong = K.INDEXER_KV_HEADS * K.INDEXER_HEAD_DIM * 2 * K.FULL_LAYERS * 2
    assert wrong == 5120
    assert wrong / K.indexer_kv_per_token() == 8.0


def test_per_token_sizes_decompose_as_expected():
    """Attention has K and V; the indexer has one key per four tokens."""
    assert K.attention_kv_per_token() == 2 * 256 * 2 * 10 * 2
    # One key per COMPRESS_RATIO tokens, one plane, not two.
    assert K.indexer_bytes_per_key() == 1 * 128 * 1 * 10 * 2
    assert K.indexer_bytes_per_key() == 2560
    assert K.indexer_kv_per_token() == 2560 // 4 == 640
    assert K.INDEXER_HAS_VALUE is False
    assert K.COMPRESS_RATIO == 4


def test_request_state_scales_with_context_and_slots():
    base = K.request_state(1000)
    assert K.request_state(2000)["total"] == base["total"] * 2
    assert K.request_state(1000, slots=2)["total"] == base["total"] * 2
    # 32K single slot is 660 MiB, which is D-020's recorded figure.
    state = K.request_state(32768)
    assert state["attention"] == 640 * 1024 ** 2
    assert state["indexer"] == 20 * 1024 ** 2
    assert state["total"] == 660 * 1024 ** 2
    assert (state["attention"] + state["indexer"]) / MIB == 660


# ---------------------------------------------------------------- admission


def test_admission_charges_both_caches():
    """The over-admission is the indexer's real share, which is 3.125%."""
    double = K.max_requests(NINETEEN_GIB, 32768, 2)
    attention_only = K.max_requests_attention_only(NINETEEN_GIB, 32768, 2)
    assert double == 14
    assert attention_only == 15
    # One request, not three: the indexer is a thirty-second of the state, so the
    # over-admission is proportionally small even though it is still an over-admission.
    assert attention_only - double == 1
    assert attention_only / double < 1.10

    requests = [{"context": 32768, "slots": 2} for _ in range(attention_only)]
    result = K.admit(NINETEEN_GIB, requests)
    assert len(result["admitted"]) == 14, (
        "admitting on the attention cache alone would have taken 15"
    )
    assert len(result["refused"]) == 1
    for refused in result["refused"]:
        assert refused["shortfall"] > 0


def test_admission_refuses_rather_than_exhausting_later():
    """A refusal is returned at admission, not deferred to an allocation failure."""
    result = K.admit(SIXTEEN_GIB, [{"context": 32768, "slots": 1},
                                   {"context": 32768, "slots": 1}])
    assert all("cost" in entry for entry in result["admitted"])
    assert all("shortfall" in entry for entry in result["refused"])
    assert result["used"] <= result["usable"]


def test_reserve_shrinks_the_usable_capacity():
    """The reserve is subtracted before anything is admitted."""
    plain = K.admit(SIXTEEN_GIB, [{"context": 32768}])
    reserved = K.admit(SIXTEEN_GIB, [{"context": 32768}], reserve=2 * 1024 ** 3)
    assert reserved["usable"] == plain["usable"] - 2 * 1024 ** 3
    assert reserved["used"] <= reserved["usable"]


def test_a_reserve_larger_than_capacity_is_rejected():
    with pytest.raises(K.PoolError):
        K.admit(SIXTEEN_GIB, [{"context": 1024}], reserve=SIXTEEN_GIB)


def test_admission_mixes_context_lengths():
    """A short request may fit after a long one was refused."""
    result = K.admit(SIXTEEN_GIB, [
        {"context": 32768, "slots": 2},
        {"context": 32768, "slots": 2},
        {"context": 1024},
    ])
    admitted_contexts = [entry["context"] for entry in result["admitted"]]
    assert 1024 in admitted_contexts or len(result["refused"]) > 0
    assert result["used"] == sum(entry["cost"] for entry in result["admitted"])


# ---------------------------------------------------------------- release


def test_release_returns_every_page():
    """A single request's pages must all come back."""
    pool = K.Pool(pages=8, page_bytes=1024)
    pages = pool.admit_request(1, tokens=4096, tokens_per_page=1024)
    assert pages == [0, 1, 2, 3]
    assert pool.held_pages() == 4
    assert pool.release_request(1) == 4
    assert pool.free_pages() == 8
    pool.check_conservation()


def test_release_of_an_unknown_request_is_rejected():
    pool = K.Pool(pages=4, page_bytes=1024)
    with pytest.raises(K.PoolError):
        pool.release_request(99)


def test_a_second_admission_of_the_same_id_is_rejected():
    pool = K.Pool(pages=8, page_bytes=1024)
    pool.admit_request(1, tokens=1024, tokens_per_page=1024)
    with pytest.raises(K.PoolError):
        pool.admit_request(1, tokens=1024, tokens_per_page=1024)


def test_release_leaks_nothing_across_churn():
    """Admit and release repeatedly; the pool must end where it started."""
    pool = K.Pool(pages=16, page_bytes=1024)
    for round_index in range(20):
        request = round_index + 1
        pool.admit_request(request, tokens=4096, tokens_per_page=1024)
        assert pool.release_request(request) == 4
        assert pool.free_pages() == 16, f"leaked on round {round_index}"
    pool.check_conservation()


# ---------------------------------------------------------------- prefix sharing


def test_shared_prefix_pages_are_reference_counted():
    """Two requests sharing a page means one release must not free it."""
    pool = K.Pool(pages=8, page_bytes=1024)
    first = pool.admit_request(1, tokens=2048, tokens_per_page=1024)
    second = pool.admit_request(2, tokens=2048, tokens_per_page=1024, share=first[:1])
    assert second[0] == first[0]
    assert pool.refs(first[0]) == 2

    assert pool.release_request(1) == 1, "only the unshared page is recycled"
    assert pool.refs(first[0]) == 1, "the survivor still reads the shared page"
    assert pool.release_request(2) == 2
    assert pool.free_pages() == 8
    pool.check_conservation()


def test_sharing_a_page_nobody_holds_is_rejected():
    pool = K.Pool(pages=4, page_bytes=1024)
    with pytest.raises(K.PoolError):
        pool.admit_request(1, tokens=1024, tokens_per_page=1024, share=[3])


def test_sharing_an_out_of_range_page_is_rejected():
    pool = K.Pool(pages=4, page_bytes=1024)
    with pytest.raises(K.PoolError):
        pool.admit_request(1, tokens=1024, tokens_per_page=1024, share=[9])


def test_a_full_share_claims_no_new_pages():
    """Sharing the whole prefix must not allocate, so the pool stays full."""
    pool = K.Pool(pages=4, page_bytes=1024)
    first = pool.admit_request(1, tokens=2048, tokens_per_page=1024)
    second = pool.admit_request(2, tokens=2048, tokens_per_page=1024, share=first)
    assert second == first
    assert pool.held_pages() == 2, "a fully shared request must not add pages"
    pool.release_request(1)
    assert pool.refs(first[0]) == 1


# ---------------------------------------------------------------- rollback


def test_rollback_restores_the_allocation_map():
    """Restoring a count is not enough; the page map has to come back."""
    pool = K.Pool(pages=8, page_bytes=1024)
    first = pool.admit_request(1, tokens=2048, tokens_per_page=1024)
    mark = pool.snapshot()

    second = pool.admit_request(2, tokens=2048, tokens_per_page=1024)
    assert second == [2, 3]
    pool.release_request(2)
    pool.release_request(1)
    assert pool.free_pages() == 8

    pool.restore(mark)
    assert pool.pages_of(1) == first
    assert pool.held_pages() == 2
    assert pool.free_pages() == 6
    pool.check_conservation()


def test_rollback_makes_the_next_allocation_reuse_the_same_pages():
    """After restore, a new request must take exactly what the snapshot held."""
    pool = K.Pool(pages=8, page_bytes=1024)
    pool.admit_request(1, tokens=2048, tokens_per_page=1024)
    mark = pool.snapshot()
    pool.admit_request(2, tokens=2048, tokens_per_page=1024)
    pool.release_request(2)
    pool.restore(mark)
    again = pool.admit_request(3, tokens=2048, tokens_per_page=1024)
    assert again == [2, 3], "restore must leave the same pages free"
    pool.check_conservation()


def test_a_snapshot_from_a_different_pool_is_rejected():
    small = K.Pool(pages=4, page_bytes=1024)
    large = K.Pool(pages=8, page_bytes=1024)
    with pytest.raises(K.PoolError):
        large.restore(small.snapshot())


def test_rollback_keeps_reference_counts():
    """A shared page's count must survive a snapshot and restore."""
    pool = K.Pool(pages=8, page_bytes=1024)
    first = pool.admit_request(1, tokens=2048, tokens_per_page=1024)
    pool.admit_request(2, tokens=2048, tokens_per_page=1024, share=first[:1])
    mark = pool.snapshot()
    assert pool.refs(first[0]) == 2
    pool.release_request(2)
    assert pool.refs(first[0]) == 1
    pool.restore(mark)
    assert pool.refs(first[0]) == 2, "restore must recover the shared count"


# ---------------------------------------------------------------- conservation


def test_conservation_holds_through_a_mixed_workload():
    """Sharing, releasing and rolling back interleaved must leave no orphan."""
    pool = K.Pool(pages=16, page_bytes=1024)
    pool.admit_request(1, tokens=4096, tokens_per_page=1024)
    pool.admit_request(2, tokens=2048, tokens_per_page=1024, share=[0, 1])
    mark = pool.snapshot()
    pool.admit_request(3, tokens=2048, tokens_per_page=1024)
    pool.release_request(1)
    pool.restore(mark)
    pool.release_request(2)
    pool.release_request(1)
    pool.check_conservation()


def test_exhaustion_raises_a_specific_error():
    """Distinguish "too small" from other misuse, so a caller can retry.

    The distinction matters because a retry with a shorter context succeeds while
    a malformed request never will, and catching a generic PoolError cannot tell
    the two apart.
    """
    pool = K.Pool(pages=2, page_bytes=1024)
    with pytest.raises(K.PoolExhausted) as exhausted:
        pool.admit_request(1, tokens=8192, tokens_per_page=1024)
    assert "free" in str(exhausted.value).lower()
    # The refusal left nothing behind: no partial admission.
    assert pool.free_pages() == 2
    pool.check_conservation()
    # Misuse raises the base class instead, which a caller can distinguish.
    with pytest.raises(K.PoolError) as misuse:
        pool.admit_request(1, tokens=1024, tokens_per_page=0)
    assert not isinstance(misuse.value, K.PoolExhausted)


def test_pages_for_rounds_up():
    assert K.pages_for(2048, 1024) == 2
    assert K.pages_for(2049, 1024) == 3
    assert K.pages_for(1, 1024) == 1
    with pytest.raises(K.PoolError):
        K.pages_for(1024, 0)


def test_page_bytes_and_free_bytes_agree():
    pool = K.Pool(pages=8, page_bytes=4096)
    assert pool.free_bytes() == 8 * 4096
    pool.admit_request(1, tokens=2048, tokens_per_page=1024)
    assert pool.free_bytes() == 6 * 4096
