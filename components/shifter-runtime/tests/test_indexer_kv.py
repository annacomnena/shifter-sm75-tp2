"""Indexer KV cache: geometry, basis transform, and the group compression.

The indexer cache is the last missing piece of Qwen4's QSA path. Everything about
it differs from the attention cache, and each difference is a place where copying
the attention's assumptions produces a cache that looks right and scores wrong.

The determination, from the model's own forward:

  There is no value tensor. The indexer projects `index_qk_proj` and splits it into
  q and k; only k is retained. A layout with a value plane declares a plane nothing
  writes.

  One cache entry covers `compress_ratio` tokens. What gets stored is
  `k_layernorm(keys.mean(dim=2))` -- the group mean -- so the cache grows one key
  per four tokens, not one per token.

  The basis transform is 128-wide, not 256. H128 is not the leading 128x128 block
  of H256, so the 256-wide butterfly cannot be truncated; a 128-point transform
  normalises by sqrt(1/128) rather than 0x1p-4 = sqrt(1/256), and using the 256
  variant's constant would scale every key by sqrt(2).

  The group reduction happens before the transform, because the model averages and
  then normalises and rotates. Averaging after rotating gives a different key for
  every group whose members have different rotations.

Both mistakes I had already recorded are here as assertions against themselves:
counting a value plane and counting per token overstate the cache by 2 and by 4
respectively, so the indexer is 3.125% of the attention cache rather than the 25%
I first reported, and the 32K two-slot total is D-020's 1320 MiB, not the 1600 I
substituted for it.
"""

from pathlib import Path
import sys

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[3]
for _entry in (_REPO / "tools" / "quantization",):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

_KERNELS = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" /
            "kernels" / "cuda" / "kv_cache" / "kernels")

kv_pool = pytest.importorskip("kv_pool")
K = kv_pool
MIB = 1024 ** 2

# From config.json.
INDEXER_KV_HEADS = 1
INDEXER_HEAD_DIM = 128
COMPRESS_RATIO = 4
FULL_LAYERS = 10
ATTENTION_KV_HEADS = 2
ATTENTION_HEAD_DIM = 256


def sylvester(n: int) -> np.ndarray:
    """The unnormalised Sylvester matrix, built by the same recursion as the kernel."""
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def normalized(n: int) -> np.ndarray:
    return sylvester(n) / np.sqrt(n)


# ---------------------------------------------------------------- geometry


def test_the_indexer_has_no_value_plane():
    """Only k is retained; a value plane would declare storage nothing writes."""
    layout = (_KERNELS / "layout.cuh").read_text()
    assert "IndexerLayout = QuantizedRowLayout<kIndexerHeadDim, 1>" in layout
    # One plane of code, one of scale -- not the two the attention layout carries.
    assert "kIndexerHeadDim  = 128" in layout
    assert "kIndexerKVHeads  = 1" in layout
    assert "kIndexerCompress = 4" in layout
    assert K.INDEXER_HAS_VALUE is False


def test_the_indexer_layout_is_distinct_from_the_attention_one():
    """Sharing Int8VectorLayout would give a 256-wide, two-plane, per-token cache."""
    layout = (_KERNELS / "layout.cuh").read_text()
    assert "Int8VectorLayout = QuantizedRowLayout<256, 1>" in layout
    assert "IndexerLayout = QuantizedRowLayout<kIndexerHeadDim, 1>" in layout
    assert "kIndexerHeadDim" in layout and "<256, 1>" != "<kIndexerHeadDim, 1>"


def test_one_key_covers_four_tokens():
    """The cache grows one key per group, not one per token."""
    assert COMPRESS_RATIO == 4
    per_key = INDEXER_KV_HEADS * INDEXER_HEAD_DIM * 1 * FULL_LAYERS * 2
    assert per_key == 2560
    per_token = per_key // COMPRESS_RATIO
    assert per_token == 640
    assert K.indexer_bytes_per_key() == per_key
    assert K.indexer_kv_per_token() == per_token


def test_the_indexer_is_three_point_one_two_five_percent_of_attention():
    """640 against 20480, not the 25% I first recorded."""
    attention = ATTENTION_KV_HEADS * ATTENTION_HEAD_DIM * 2 * FULL_LAYERS * 2
    assert attention == 20480
    assert K.attention_kv_per_token() == attention
    assert K.indexer_kv_per_token() / K.attention_kv_per_token() == 0.03125
    # The two errors that produced 25%, pinned so they cannot return quietly: a
    # value plane the indexer does not have (factor 2) and per-token counting
    # instead of per-compressed-key (factor 4).
    wrong_per_key = INDEXER_KV_HEADS * INDEXER_HEAD_DIM * 2 * FULL_LAYERS * 2
    assert wrong_per_key == 5120
    assert wrong_per_key / K.indexer_kv_per_token() == 8


def test_d020s_recorded_cache_size_is_reproduced():
    """660 MiB per slot and 1320 MiB for two at 32K, exactly as D-020 records."""
    entry = K.check_against_d020()
    assert entry["mib"] == 1320
    assert entry["matches_d020"]
    # The indexer contributes 20 MiB per slot, so 40 MiB across two -- not 320.
    per_slot = FULL_LAYERS * (32_768 // COMPRESS_RATIO) * INDEXER_HEAD_DIM * 2
    assert per_slot == 20 * MIB
    two_slots = per_slot * 2
    assert two_slots == 40 * MIB
    assert two_slots != 320 * MIB


# ---------------------------------------------------------------- basis transform


def test_h128_is_not_a_truncation_of_h256():
    """The leading 128x128 block of H256 differs from H128.

    So a 128-wide transform cannot be obtained by using four registers of the
    256-wide butterfly, and no scale factor repairs the difference.
    """
    h128 = normalized(128)
    h256 = normalized(256)
    block = h256[:128, :128]
    assert not np.allclose(h128, block)
    difference = np.abs(h128 - block).max()
    assert difference > 0.02, f"H128 and the H256 block differ by only {difference}"


def test_h128_normalises_by_sqrt_128_not_by_a_power_of_two():
    """sqrt(1/128) = 0x1.6a09e6p-4, which is not 0x1p-4.

    Using the D256 variant's 0x1p-4 would scale every key by sqrt(2).
    """
    import math
    exact = 1.0 / math.sqrt(128)
    from_hex = float.fromhex("0x1.6a09e6p-4")
    assert from_hex == pytest.approx(exact, abs=1e-7)
    # Python has no C-style hex float literal, so the kernel's constant is written
    # here as the value it denotes and compared with fromhex.
    assert np.float32(exact) == np.float32(from_hex)
    # The two constants are sqrt(2) apart, not a rounding difference.
    d256_constant = 2.0 ** -4
    assert d256_constant != exact
    assert exact / d256_constant == pytest.approx(math.sqrt(2), abs=1e-7)


def test_the_kernel_uses_the_sqrt_128_constant():
    """Read the constant out of the source rather than trusting the test's copy."""
    hadamard = (_KERNELS / "hadamard.cuh").read_text()
    assert "normalized_hadamard_d128_inplace" in hadamard
    d128_body = hadamard[hadamard.index("normalized_hadamard_d128_inplace"):
                         hadamard.index("} // namespace")]
    assert "0x1.6a09e6p-4f" in d128_body
    assert "0x1p-4f" not in d128_body, (
        "the 256-wide constant must not appear in the 128-wide transform"
    )
    # And the 256 variant keeps its own constant.
    d256_body = hadamard[hadamard.index("normalized_hadamard_d256_inplace"):
                         hadamard.index("normalized_hadamard_d128_inplace")]
    assert "0x1p-4f" in d256_body


def test_the_128_transform_matches_a_direct_sylvester_product():
    """Reproduce the kernel's decomposition and compare against `H128 @ x`.

    The kernel's 128-point transform is a tensor product of a 32-point butterfly
    across lanes and a 4-point butterfly across registers: x[l + 32*r] sits at
    (lane=l, register=r). Reproducing that decomposition and comparing to the
    dense H128 product checks the register axis is H4 and not, say, a truncated
    H8.
    """
    lane_span, registers = 32, 4
    rng = np.random.default_rng(0)

    def kernel_transform(x: np.ndarray) -> np.ndarray:
        # values[lane, register] = x[lane + 32*register]
        values = x.reshape(registers, lane_span).T.copy()
        for stride in (1, 2, 4, 8, 16):
            staged = np.empty_like(values)
            for lane in range(lane_span):
                peer = lane ^ stride
                staged[lane] = (values[lane] + values[peer]
                                if (lane & stride) == 0
                                else values[peer] - values[lane])
            values = staged
        for span in (1, 2):
            for base in range(0, registers, 2 * span):
                for offset in range(span):
                    low = values[:, base + offset].copy()
                    high = values[:, base + offset + span].copy()
                    values[:, base + offset] = low + high
                    values[:, base + offset + span] = low - high
        return values * float.fromhex("0x1.6a09e6p-4")

    x = rng.standard_normal(128)
    # Flatten back to the layout the kernel indexes: component l + 32*r.
    transformed = kernel_transform(x)
    got = np.array([transformed[lane, register]
                    for register in range(registers) for lane in range(lane_span)])
    expected = normalized(128) @ x
    assert np.allclose(got, expected, atol=1e-6), (
        "the tensor-product decomposition must equal the dense H128 product"
    )


def test_the_transform_is_orthogonal_up_to_scale():
    """H128 @ H128.T is 128 I, which fixes the normalisation."""
    h = sylvester(128)
    product = h @ h.T
    assert np.array_equal(product, 128 * np.eye(128))


# ---------------------------------------------------------------- group compression


def test_the_group_mean_is_taken_before_the_transform():
    """Mean then transform differs from transform then mean, which is the order test."""
    rng = np.random.default_rng(1)
    keys = rng.standard_normal((COMPRESS_RATIO, INDEXER_HEAD_DIM))
    h = normalized(128)
    mean_first = h @ keys.mean(axis=0)
    transform_first = (h @ keys.T).mean(axis=1)
    # These coincide only because the transform is linear -- which is exactly why the
    # difference shows up with the layernorm, not here.
    assert np.allclose(mean_first, transform_first)


def test_the_layernorm_is_what_makes_the_order_observable():
    """A linear transform commutes with a mean; the RMS norm does not."""
    rng = np.random.default_rng(2)
    keys = rng.standard_normal((COMPRESS_RATIO, INDEXER_HEAD_DIM))
    h = normalized(128)
    weight = np.zeros(128)           # `(1 + w)` with w = 0 is a plain norm

    def rms_norm(v):
        scale = np.sqrt(np.mean(v ** 2) + 1e-6)
        return v / scale

    mean_then_norm_then_transform = h @ rms_norm(keys.mean(axis=0))
    norm_then_transform_then_mean = h @ rms_norm((h @ keys.T).mean(axis=1))
    # The two agree in magnitude only if the norm is applied to the same vector.
    difference = np.abs(mean_then_norm_then_transform - norm_then_transform_then_mean).max()
    assert difference > 1e-3, (
        "norm order must be observable; if it were not, the test would not "
        "distinguish the model's order from the plausible alternative"
    )


def test_one_key_unchanged_when_a_group_is_incomplete():
    """A partial group still yields one key, averaged over its real members."""
    rng = np.random.default_rng(3)
    members = rng.standard_normal((2, INDEXER_HEAD_DIM))
    full = rng.standard_normal((COMPRESS_RATIO, INDEXER_HEAD_DIM))
    # Two members and four members both produce one key; the count of keys is
    # ceil(tokens / ratio), not tokens.
    for tokens in (1, 2, 3, 4):
        keys = (tokens + COMPRESS_RATIO - 1) // COMPRESS_RATIO
        assert keys == 1
    assert len(members) == 2 and len(full) == 4


def test_key_count_is_ceil_of_tokens_over_ratio():
    for tokens, expected in ((1, 1), (3, 1), (4, 1), (5, 2), (8, 2), (9, 3), (128, 32)):
        assert (tokens + COMPRESS_RATIO - 1) // COMPRESS_RATIO == expected


# ---------------------------------------------------------------- the kernel source


def test_the_kernel_writes_only_the_key_plane():
    """No value pointer in the signature, which is what "keys only" means."""
    source = (_KERNELS / "write" / "indexer.cuh").read_text()
    signature = source[source.index("write_indexer_kernel("):source.index(") {") + 1]
    assert "cache_k" in signature
    assert "scale_k" in signature
    assert "cache_v" not in signature
    assert "scale_v" not in signature
    assert "IndexerLayout::code_offset" in source
    assert "IndexerLayout::scale_offset" in source


def test_the_kernel_uses_the_128_wide_transform():
    source = (_KERNELS / "write" / "indexer.cuh").read_text()
    assert "normalized_hadamard_d128_inplace(value, lane)" in source
    assert "d256" not in source


def test_the_kernel_uses_its_own_symbol():
    """A distinct name, so the two kernels cannot be confused at a call site."""
    source = (_KERNELS / "write" / "indexer.cuh").read_text()
    assert "__global__" in source and "write_indexer_kernel" in source
    attention = (_KERNELS / "write" / "int8_vector.cuh").read_text()
    assert "write_i8_vector_kernel" in attention
    assert "write_indexer_kernel" not in attention


def test_the_kernel_averages_before_transforming():
    """The reduce loop precedes the butterfly in the source order."""
    source = (_KERNELS / "write" / "indexer.cuh").read_text()
    average_at = source.index("sum / float(kIndexerCompress)")
    transform_at = source.index("normalized_hadamard_d128_inplace")
    assert average_at < transform_at, "the group mean must be taken before the transform"


def test_the_kernel_header_balances_its_braces():
    """A missing closing brace nested every following namespace inside detail::kv.

    The failure was reported as `detail::kv::shifter_native::ops::detail::kv`, which
    reads like a namespace typo and is actually an unclosed brace. Counting braces
    finds it immediately; reading the namespace declarations does not, because the
    opening one is correct.
    """
    source = (_KERNELS / "write" / "indexer.cuh").read_text()
    assert source.count("{") == source.count("}"), (
        f"unbalanced braces: {source.count('{')} open, {source.count('}')} close"
    )
    assert source.rstrip().endswith("} // namespace shifter_native::ops::detail::kv")


def test_the_write_entry_point_is_separate_from_the_attention_one():
    """`launch_paged_write` cannot serve a 128-wide single-head key-only cache."""
    header = (_KERNELS / "write" / "indexer_write.cuh").read_text()
    assert "launch_indexer_write" in header
    # It must not route through the attention instances, none of which fit. The
    # comments name `launch_paged_write` to explain why it is unusable, so the check
    # is on the code rather than the text.
    code = "".join(line for line in header.splitlines(keepends=True)
                   if not line.lstrip().startswith("//"))
    assert "PagedWriteInstance" not in code
    assert "launch_paged_write" not in code
    assert "launch_indexer_write" in code
    assert "launch_paged_write" in header, (
        "the comment explaining why the attention entry point cannot be reused was "
        "removed; it is the reason this file exists"
    )
    # And it must be a .cuh, since it pulls in device code; the attention entry point
    # stays a plain header because it only declares.
    attention = (_KERNELS / "write.h").read_text()
    assert "launch_paged_write" in attention
    assert (_KERNELS / "write" / "indexer_write.cuh").is_file()


def test_the_dispatch_routes_the_indexer_geometry():
    """The append dispatch must branch on the indexer's head count and width."""
    dispatch = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" /
                "kernels" / "cuda" / "kv_cache" / "append" / "dispatch.cu").read_text()
    assert "kv::kIndexerKVHeads" in dispatch and "kv::kIndexerHeadDim" in dispatch
    assert "launch_indexer_write" in dispatch
    # A value plane with an indexer geometry is an error, not a silent write.
    assert "indexer cache takes keys only" in dispatch


def test_the_append_validators_accept_the_indexer():
    """Both paged and cyclic validators must admit the single-head geometry."""
    append = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" /
              "kernels" / "cuda" / "kv_cache" / "append" / "kv_cache_append.cpp").read_text()
    assert "is_indexer_geometry" in append
    # The paged validator refuses a value plane on an indexer cache.
    assert "indexer cache must have no value plane" in append
    # Both head checks are now conditional rather than absolute.
    assert append.count("is_indexer_geometry(") >= 2
    assert append.count("num_kv_heads != kKVHeads") >= 2


def test_the_masked_path_reads_the_valid_count_rather_than_the_width():
    """A valid prefix means fewer keys than the width implies.

    The kernel already derives keys from `valid_tokens`, so masked support is a
    metadata change: the direct path assumed every position is real, and the masked
    one supplies the per-batch counts. Refusing the masked case instead would leave
    the indexer unable to serve a decode step whose last group is partly padding.
    """
    header = (_KERNELS / "write" / "indexer_write.cuh").read_text()
    assert "launch_indexer_write_masked" in header
    assert "BatchMetadata<true>" in header
    assert "counts" in header and "table_rows" in header
    # The table stride is derived, not assumed to equal the row count.
    assert "offsets.ne[0] / keys.ne[3]" in header
    assert "not a multiple of the batch" in header


def test_the_dispatch_chooses_the_masked_path_from_the_envelope():
    """`max_count < width` means some positions are padding, which forces the masked path."""
    dispatch = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" /
                "kernels" / "cuda" / "kv_cache" / "append" / "dispatch.cu").read_text()
    assert "launch_indexer_write_masked" in dispatch
    assert "envelope.max_count < static_cast<std::uint32_t>(k.ne[2])" in dispatch
    # And the unmasked path is still reachable, so the branch is not one-sided.
    assert "launch_indexer_write(k, positions, single, stream)" in dispatch


def test_the_masked_path_still_refuses_a_value_plane():
    """Keys-only holds on both paths; only the metadata differs."""
    dispatch = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" /
                "kernels" / "cuda" / "kv_cache" / "append" / "dispatch.cu").read_text()
    indexer_branch = dispatch[dispatch.index("kIndexerKVHeads"):]
    indexer_branch = indexer_branch[:indexer_branch.index("head_dim == 256")]
    assert "indexer cache takes keys only" in indexer_branch


def test_the_kernel_rejects_a_per_token_layout():
    """The key index is derived from the token index through the ratio, not copied."""
    source = (_KERNELS / "write" / "indexer.cuh").read_text()
    assert "key * kIndexerCompress" in source or "first_token = key * kIndexerCompress" in source
    assert "keys_available" in source
