"""MEM-02: an elastic pool over two cache kinds with different geometry.

Determination first, as the discipline requires. The `kv_cache/` tree is real and
the append path already handles Qwen4's attention geometry:

  `kv_cache_append_prefix` takes `full_geometry = ne[0] == 256 && (ne[1] == 2 ||
  ne[1] == 4)`, so a 2-head, 256-dim layer takes the full path rather than the
  8-head 128-dim paged path. Qwen4's attention is exactly 2 heads of 256.

  The indexer is not supported anywhere. Both `validate_paged_cache` and
  `validate_cyclic_cache` require `num_kv_heads == kKVHeads`, which is 8, and the
  cyclic path additionally requires `capacity == 2048 || 4096` from a hardcoded
  registry. An indexer cache is 1 head of 128, so it is rejected by both. There is
  no indexer channel in `kv_cache/` at all.

So this is existing-but-needs-a-second-kind: the attention cache is already there,
the indexer's is not, and the pool is new. It has to admit both together, because
the indexer is a quarter of the full-attention state and a pool modelling only the
attention cache under-admits by exactly that fraction.

The pool's four behaviours come from the plan -- multi-request admission, release,
prefix sharing, rollback -- and each fails differently:

  Admission must charge both caches. Charging only the attention cache admits four
  requests where three fit, and the fourth then fails at allocation rather than at
  admission, which is the wrong place to discover it.

  Release must return every kind. A release that frees the attention pages and
  forgets the indexer's leaks a quarter per request, and does not fail until the
  pool has churned several times.

  Prefix sharing must be reference counted. If two requests share prefix pages, a
  release by one must not free pages the other still reads; a plain free corrupts
  the survivor's keys into plausible attention rather than a crash.

  Rollback must restore the allocation map, not just a count. Restoring the
  high-water count while leaving freed pages marked allocated makes the next
  reservation take a page a released request's neighbour still reads.
"""

from __future__ import annotations

import numpy as np

MIB = 1024 ** 2

# Attention: 2 kv heads of 256 per token, K and V, BF16.
ATTENTION_KV_HEADS = 2
ATTENTION_HEAD_DIM = 256
# Indexer: 1 kv head of 128, key only.
INDEXER_KV_HEADS = 1
INDEXER_HEAD_DIM = 128
# The indexer keeps no value tensor and stores the group mean, so one cached key
# covers `COMPRESS_RATIO` tokens. Both facts are easy to miss and each doubles or
# quadruples the estimate: counting a value plane overstates by 2, counting per
# token instead of per group overstates by 4, and together by 8.
INDEXER_HAS_VALUE = False
COMPRESS_RATIO = 4

FULL_LAYERS = 10              # layers 3, 7, ... 39
BITS = 16
# What `kv_cache/append` hardcodes, recorded so the mismatch is assertable.
RUNTIME_KV_HEADS = 8
RUNTIME_HEAD_DIM = 128
RUNTIME_FULL_HEAD_DIM = 256
REGISTERED_CYCLIC_CAPACITIES = (2048, 4096)


class PoolError(RuntimeError):
    pass


class PoolExhausted(PoolError):
    """Admission refused. Raising here is the point: the failure must not be OOM."""


def attention_kv_per_token(layers: int = FULL_LAYERS) -> int:
    """2048 B per token per full-attention layer's attention cache."""
    return ATTENTION_KV_HEADS * ATTENTION_HEAD_DIM * 2 * layers * BITS // 8


def indexer_bytes_per_key(layers: int = FULL_LAYERS) -> int:
    """Bytes one cached indexer key occupies, across every full-attention layer."""
    planes = 1 if not INDEXER_HAS_VALUE else 2
    return INDEXER_KV_HEADS * INDEXER_HEAD_DIM * planes * layers * BITS // 8


def indexer_kv_per_token(layers: int = FULL_LAYERS) -> int:
    """640 B per token: one key per `COMPRESS_RATIO` tokens, key only.

    Counting a value plane and counting per token both overstate; together they
    give 5120 B, which is eight times the real figure. That inflated the pool's
    admission model by the same factor.
    """
    return indexer_bytes_per_key(layers) // COMPRESS_RATIO


def state_per_token(layers: int = FULL_LAYERS) -> dict:
    """Both caches per token, which is what admission has to charge."""
    attention = attention_kv_per_token(layers)
    indexer = indexer_kv_per_token(layers)
    return {"attention": attention, "indexer": indexer, "total": attention + indexer}


def request_state(context: int, slots: int = 1, layers: int = FULL_LAYERS) -> dict:
    per = state_per_token(layers)
    return {kind: value * context * slots for kind, value in per.items()}


def runtime_accepts_attention(kv_heads: int = ATTENTION_KV_HEADS,
                              head_dim: int = ATTENTION_HEAD_DIM) -> bool:
    """Whether `kv_cache_append_prefix`'s full_geometry branch covers this shape."""
    return head_dim == RUNTIME_FULL_HEAD_DIM and kv_heads in (2, 4)


def runtime_accepts_indexer(kv_heads: int = INDEXER_KV_HEADS,
                            head_dim: int = INDEXER_HEAD_DIM) -> bool:
    """The indexer's 1 head of 128 matches neither the paged nor the cyclic checks."""
    paged = head_dim == RUNTIME_HEAD_DIM and kv_heads == RUNTIME_KV_HEADS
    cyclic = paged
    return paged or cyclic


def runtime_accepts_cyclic(capacity: int, kv_heads: int = INDEXER_KV_HEADS) -> bool:
    return capacity in REGISTERED_CYCLIC_CAPACITIES and kv_heads == RUNTIME_KV_HEADS


def admit(capacity_bytes: int, requests: list[dict], reserve: int = 0) -> dict:
    """Admit requests until the pool would exceed capacity, charging both caches."""
    usable = capacity_bytes - reserve
    if usable <= 0:
        raise PoolError(f"reserve {reserve} consumes the whole capacity {capacity_bytes}")
    admitted, refused, used = [], [], 0
    for request in requests:
        cost = request_state(request["context"], request.get("slots", 1))["total"]
        if used + cost <= usable:
            admitted.append({**request, "cost": cost})
            used += cost
        else:
            refused.append({**request, "cost": cost, "shortfall": used + cost - usable})
    return {"admitted": admitted, "refused": refused, "used": used, "usable": usable}


def max_requests(capacity_bytes: int, context: int, slots: int = 1) -> int:
    """How many identical requests fit when both caches are charged."""
    cost = request_state(context, slots)["total"]
    return capacity_bytes // cost if cost else 0


def max_requests_attention_only(capacity_bytes: int, context: int, slots: int = 1) -> int:
    """The wrong figure, kept so the over-admission is measurable."""
    cost = request_state(context, slots)["attention"]
    return capacity_bytes // cost if cost else 0


def pages_for(tokens: int, tokens_per_page: int) -> int:
    if tokens_per_page <= 0:
        raise PoolError("tokens_per_page must be positive")
    return (tokens + tokens_per_page - 1) // tokens_per_page


class Pool:
    """A per-page allocator with reference-counted prefix sharing.

    Pages are the unit because sharing operates on pages; a byte allocator would
    let two requests share a range neither can describe.
    """

    def __init__(self, pages: int, page_bytes: int):
        if pages <= 0 or page_bytes <= 0:
            raise PoolError("pages and page_bytes must be positive")
        self.pages = pages
        self.page_bytes = page_bytes
        self._refs = np.zeros(pages, dtype=np.int64)
        self._owner = np.full(pages, -1, dtype=np.int64)
        self._high_water = 0
        self._request_pages: dict[int, list[int]] = {}

    def reserve_pages(self, count: int) -> list[int]:
        if count <= 0:
            raise PoolError("a reservation must claim at least one page")
        free = np.flatnonzero(self._refs == 0)
        if len(free) < count:
            raise PoolExhausted(f"asked {count} pages, {len(free)} free of {self.pages}")
        return [int(page) for page in free[:count]]

    def admit_request(self, request_id: int, tokens: int, tokens_per_page: int,
                      share: list[int] | None = None) -> list[int]:
        """Admit a request, optionally sharing already-held prefix pages."""
        if request_id in self._request_pages:
            raise PoolError(f"request {request_id} is already admitted")
        needed = pages_for(tokens, tokens_per_page)
        pages: list[int] = []
        for page in share or []:
            if not 0 <= page < self.pages:
                raise PoolError(f"shared page {page} out of range")
            if self._refs[page] == 0:
                raise PoolError(f"page {page} has no holder to share from")
            pages.append(page)
        owned = needed - len(pages)
        if owned > 0:
            fresh = self.reserve_pages(owned)
            for page in fresh:
                pages.append(page)
        for page in pages:
            self._refs[page] += 1
            self._owner[page] = request_id
        self._request_pages[request_id] = pages
        self._high_water = max(self._high_water, self.held_pages())
        return pages

    def release_request(self, request_id: int) -> int:
        """Drop every page this request holds, returning how many were recycled."""
        pages = self._request_pages.pop(request_id, None)
        if pages is None:
            raise PoolError(f"request {request_id} is not admitted")
        recycled = 0
        for page in pages:
            self._refs[page] -= 1
            if self._refs[page] <= 0:
                self._refs[page] = 0
                self._owner[page] = -1
                recycled += 1
        return recycled

    def snapshot(self) -> dict:
        return {"refs": self._refs.copy(), "owner": self._owner.copy(),
                "high_water": self._high_water,
                "requests": {key: list(value) for key, value in self._request_pages.items()}}

    def restore(self, snapshot: dict) -> None:
        """Restore the full allocation state, not just a count."""
        if snapshot["refs"].shape != self._refs.shape:
            raise PoolError("snapshot does not match this pool's shape")
        self._refs = snapshot["refs"].copy()
        self._owner = snapshot["owner"].copy()
        self._high_water = snapshot["high_water"]
        self._request_pages = {key: list(value)
                               for key, value in snapshot["requests"].items()}

    def free_pages(self) -> int:
        return int((self._refs == 0).sum())

    def held_pages(self) -> int:
        return int((self._refs > 0).sum())

    def refs(self, page: int) -> int:
        return int(self._refs[page])

    def free_bytes(self) -> int:
        return self.free_pages() * self.page_bytes

    def pages_of(self, request_id: int) -> list[int]:
        if request_id not in self._request_pages:
            raise PoolError(f"request {request_id} is not admitted")
        return list(self._request_pages[request_id])

    def check_conservation(self) -> None:
        """Every referenced page must have an owner; no owner may be orphaned."""
        for page in range(self.pages):
            if self._refs[page] > 0 and self._owner[page] < 0:
                raise PoolError(f"page {page} is referenced with no owner")
            if self._refs[page] == 0 and self._owner[page] >= 0:
                raise PoolError(f"page {page} has an owner but no reference")


def check_against_d020(context: int = 32_768, slots: int = 2) -> dict:
    """Cross-check the pool's per-token figures against D-020's recorded number.

    D-020 records 660 MiB per slot at 32K, or 1320 MiB for two. Recomputing from
    the geometry reproduces it exactly, which is what caught an eightfold
    overestimate in the indexer: counting a value plane it does not have and
    counting per token rather than per compressed key both inflate it.

    The check is a function rather than a comment so a future edit that breaks the
    geometry fails instead of silently changing the budget.
    """
    total = state_per_token()["total"] * context * slots
    recorded = 1320 * MIB
    if total != recorded:
        raise PoolError(
            f"{context} context with {slots} slots is {total / MIB:.0f} MiB, but "
            f"D-020 records {recorded / MIB:.0f} MiB"
        )
    return {"context": context, "slots": slots, "bytes": total,
            "mib": total // MIB, "matches_d020": True}
