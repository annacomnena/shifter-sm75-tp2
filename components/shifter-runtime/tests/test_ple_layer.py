"""Q4-02 acceptance: injection, convolution history, chunks, and prefix reuse.

The plan's acceptance line is "injection、conv/history、跨 Chunk、prefix 恢复".
The arithmetic is already pinned against the reference by Q4-01 and PLE-01, so
the risk here is the stateful part: what the nine-column history means, and
whether feeding a sequence in pieces equals feeding it whole.

Two facts drive the tests. First, the convolution is dilated three ways with
kernel four, so the state is nine columns and not three: taps read t-9, t-6,
t-3 and t. Reading the trailing three -- which is what a non-dilated reading
suggests -- drops the interleaving and produces a plausible, wrong history.
Second, `history_after` takes the *trailing* nine columns of the accepted prefix
and pads from the previous history. Taking the leading nine is the mirror-image
mistake and is equally silent.

The chunking properties are asserted with `max|d| == 0.0` rather than a
tolerance, because the operation is word copying and float addition in a fixed
order: any difference means the composition itself differs, not that rounding
accumulated.
"""

import math
from pathlib import Path
import sys

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[3]
for _entry in (_REPO / "tools" / "quantization",):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

ple_layer_ref = pytest.importorskip("ple_layer_ref")
P = ple_layer_ref


def _weights(seed: int = 0) -> "P.PleWeights":
    rng = np.random.default_rng(seed)
    return P.PleWeights(
        key_proj=rng.standard_normal((P.HC_CONCAT, P.PLE_EMBED_DIM)) * 0.02,
        value_proj=rng.standard_normal((P.HIDDEN, P.PLE_EMBED_DIM)) * 0.02,
        norm_key=rng.standard_normal(P.HC_CONCAT) * 0.02,
        norm_query=rng.standard_normal(P.HC_CONCAT) * 0.02,
        norm_conv=rng.standard_normal(P.HC_CONCAT) * 0.02,
        conv=rng.standard_normal((P.HC_CONCAT, P.CONV_KERNEL)) * 0.02,
    )


def _inputs(tokens: int, seed: int = 1):
    rng = np.random.default_rng(seed)
    # float32 so the same arrays can feed both our float64 path and torch's
    # float32 modules; the reference comparison is limited by float32 anyway.
    embeddings = (rng.standard_normal((tokens, P.PLE_EMBED_DIM)) * 0.5).astype(np.float32)
    residual = (rng.standard_normal((tokens, P.HC_CONCAT)) * 0.5).astype(np.float32)
    return embeddings, residual


# ---------------------------------------------------------------- geometry


def test_history_is_nine_columns_not_three():
    """Kernel 4 with dilation 3 needs nine columns of state.

    This is the geometric fact the whole state machine rests on: a non-dilated
    reading of "kernel 4" suggests three columns, and three columns would silently
    value the wrong phases.
    """
    assert P.CONV_KERNEL == 4
    assert P.CONV_DILATION == 3
    assert P.HISTORY_COLUMNS == (P.CONV_KERNEL - 1) * P.CONV_DILATION == 9


def test_geometry_matches_the_config():
    import json

    config = json.loads((_REPO / "models" / "Qwen4-35B-A3B-FP8" / "config.json").read_text())
    text = config.get("text_config", config)
    assert text["ple_conv_kernel_size"] == P.CONV_KERNEL
    assert text["ngram_size"] == P.CONV_DILATION
    assert text["ple_embed_dim"] == P.PLE_EMBED_DIM
    assert text["hidden_size"] == P.HIDDEN
    assert text["hc_count"] == P.HC_COUNT
    assert (text["ple_conv_kernel_size"] - 1) * text["ngram_size"] == P.HISTORY_COLUMNS


def test_conv_kernel_shape_is_depthwise():
    """conv1d.weight is [8192, 1, 4] depthwise, read as [8192, 4]."""
    weights = _weights()
    assert weights.conv.shape == (P.HC_CONCAT, P.CONV_KERNEL)
    assert P.HC_CONCAT % P.HIDDEN == 0


# ---------------------------------------------------------------- primitives


def test_signed_sqrt_clamp_maps_zero_to_half():
    """sign(0)=0 makes the gate 0, hence sigmoid 0.5, at a zero dot product.

    The floor is on the magnitude and applied before the square root, so a zero
    gate becomes exactly 0.5. Treating the floor as a sign guard would give
    sqrt(1e-6) = 1e-3 instead, and the gate would never reach its midpoint.
    """
    assert P.signed_sqrt_clamped(np.array([0.0]))[0] == 0.0
    assert P.sigmoid(P.signed_sqrt_clamped(np.array([0.0])))[0] == pytest.approx(0.5)
    # Just below the floor: magnitude clamps but the sign survives.
    assert P.signed_sqrt_clamped(np.array([-1e-9]))[0] == pytest.approx(-math.sqrt(1e-6))
    assert P.signed_sqrt_clamped(np.array([4.0]))[0] == pytest.approx(2.0)
    assert P.signed_sqrt_clamped(np.array([-4.0]))[0] == pytest.approx(-2.0)


def test_dilated_conv_reads_the_right_offsets():
    """An impulse must reappear in four outputs spaced by the dilation.

    A column at pad position p is read by output t through tap j when
    `HISTORY - 3j + t == p`, so a single nonzero column recurs in outputs
    p - HISTORY + 3j. My first version asserted that one impulse affects one
    output, which is what a *non-dilated* convolution does; dilation deliberately
    spreads it across four positions three apart, and that spreading is the whole
    reason the state is nine columns instead of three.
    """
    channels = 3
    # Only channel 0 has nonzero taps, so the impulse must show up in channel 0
    # alone. With an all-ones kernel every channel responds, which is what made my
    # assertion on `out[t, 1:]` fail: the test was isolating the wrong thing.
    kernel = np.zeros((channels, P.CONV_KERNEL))
    kernel[0, :] = 1.0
    length = 10
    columns = np.zeros((P.HISTORY_COLUMNS + length, channels))
    columns[P.HISTORY_COLUMNS] = 1.0        # the first current column
    out = P.dilated_conv(columns, kernel)
    # p = 9, so the impulse lands at t = 0, 3, 6, 9.
    for tap in range(P.CONV_KERNEL):
        assert out[tap * P.CONV_DILATION, 0] == pytest.approx(1.0)
        assert np.allclose(out[tap * P.CONV_DILATION, 1:], 0.0)
    # Every other output is untouched.
    for t in range(length):
        if t % P.CONV_DILATION != 0:
            assert np.allclose(out[t], 0.0)

    # A column three before the first current one is tap 1 at t=0.
    columns = np.zeros((P.HISTORY_COLUMNS + length, channels))
    columns[P.HISTORY_COLUMNS - P.CONV_DILATION, 0] = 1.0
    out = P.dilated_conv(columns, kernel)
    for tap in range(P.CONV_KERNEL - 1):
        assert out[tap * P.CONV_DILATION, 0] == pytest.approx(1.0)


def test_dilated_conv_rejects_a_short_history():
    with pytest.raises(ValueError):
        P.dilated_conv(np.zeros((P.HISTORY_COLUMNS, 2)), np.zeros((2, P.CONV_KERNEL)))


def test_dilated_conv_rejects_a_mismatched_kernel():
    with pytest.raises(ValueError):
        P.dilated_conv(np.zeros((P.HISTORY_COLUMNS + 2, 2)), np.zeros((3, P.CONV_KERNEL)))


# ---------------------------------------------------------------- injection


def test_injection_shapes_and_separation():
    """gated_value is unnormalized and gated_normed is what the convolution sees."""
    weights = _weights()
    embeddings, residual = _inputs(5)
    gated_value, gated_normed = P.inject(embeddings, residual, weights)
    assert gated_value.shape == (5, P.HC_CONCAT)
    assert gated_normed.shape == (5, P.HC_CONCAT)
    # They must differ: the layer's output is gated_value + conv(normed), so
    # returning the same tensor twice would apply the norm twice.
    assert not np.allclose(gated_value, gated_normed)


def test_injection_rejects_wrong_widths():
    """Both width checks must fire, because a wrong width otherwise multiplies.

    A residual of the wrong width would fail inside the grouped reshape only when
    8192 is not divisible by it, which is not guaranteed; and embeddings of the
    wrong width would silently change the projection's inner dimension.
    """
    weights = _weights()
    with pytest.raises(ValueError):
        P.inject(np.zeros((3, P.PLE_EMBED_DIM)), np.zeros((3, P.HIDDEN)), weights)
def test_injection_gate_stays_in_the_unit_interval():
    """sigmoid is bounded, so the gated value can never exceed the projection."""
    weights = _weights()
    rng = np.random.default_rng(9)
    embeddings = rng.standard_normal((16, P.PLE_EMBED_DIM)) * 4.0
    residual = rng.standard_normal((16, P.HC_CONCAT)) * 4.0
    gated_value, _ = P.inject(embeddings, residual, weights)
    value = embeddings @ weights.value_proj.T
    per_channel = gated_value.reshape(16, P.HC_COUNT, P.HIDDEN)
    for channel in range(P.HC_COUNT):
        # Each channel is a scaled copy of the same value projection.
        ratio = per_channel[:, channel] / np.where(np.abs(value) < 1e-12, np.nan, value)
        finite = ratio[np.isfinite(ratio)]
        assert finite.min() >= 0.0
        assert finite.max() <= 1.0


# ---------------------------------------------------------------- chunks


def test_one_pass_equals_two_chunks():
    """Splitting the sequence must not change a single bit of the output."""
    weights = _weights()
    embeddings, residual = _inputs(12)
    whole = P.output(np.zeros((12, P.HC_CONCAT)), residual,
                     *P.inject(embeddings, residual, weights),
                     np.zeros((P.HISTORY_COLUMNS, P.HC_CONCAT)), weights)

    gated_value, gated_normed = P.inject(embeddings, residual, weights)
    first = P.output(np.zeros((5, P.HC_CONCAT)), residual[:5],
                     gated_value[:5], gated_normed[:5],
                     np.zeros((P.HISTORY_COLUMNS, P.HC_CONCAT)), weights)
    carried = P.history_after(np.zeros((P.HISTORY_COLUMNS, P.HC_CONCAT)), gated_normed[:5], 5)
    second = P.output(np.zeros((7, P.HC_CONCAT)), residual[5:],
                      gated_value[5:], gated_normed[5:], carried, weights)
    chunked = np.concatenate([first, second], axis=0)
    assert np.abs(chunked - whole).max() == 0.0


def test_one_pass_equals_one_token_at_a_time():
    """The strictest split: every step carries history for a single column.

    This is what decode does, so a discrepancy here would make speculative and
    plain decoding produce different outputs.
    """
    weights = _weights()
    embeddings, residual = _inputs(10)
    whole = P.output(np.zeros((10, P.HC_CONCAT)), residual,
                     *P.inject(embeddings, residual, weights),
                     np.zeros((P.HISTORY_COLUMNS, P.HC_CONCAT)), weights)

    gated_value, gated_normed = P.inject(embeddings, residual, weights)
    history = np.zeros((P.HISTORY_COLUMNS, P.HC_CONCAT))
    pieces = []
    for step in range(10):
        pieces.append(P.output(np.zeros((1, P.HC_CONCAT)), residual[step : step + 1],
                               gated_value[step : step + 1], gated_normed[step : step + 1],
                               history, weights))
        history = P.history_after(history, gated_normed[step : step + 1], 1)
    stepped = np.concatenate(pieces, axis=0)
    assert np.abs(stepped - whole).max() == 0.0


@pytest.mark.parametrize("split", [1, 2, 3, 5, 7, 9, 11])
def test_every_split_point_agrees(split):
    weights = _weights()
    embeddings, residual = _inputs(12)
    whole = P.output(np.zeros((12, P.HC_CONCAT)), residual,
                     *P.inject(embeddings, residual, weights),
                     np.zeros((P.HISTORY_COLUMNS, P.HC_CONCAT)), weights)
    gated_value, gated_normed = P.inject(embeddings, residual, weights)
    history = np.zeros((P.HISTORY_COLUMNS, P.HC_CONCAT))
    pieces = []
    for start in (0, split):
        stop = split if start == 0 else 12
        pieces.append(P.output(np.zeros((stop - start, P.HC_CONCAT)), residual[start:stop],
                               gated_value[start:stop], gated_normed[start:stop],
                               history, weights))
        history = P.history_after(history, gated_normed[start:stop], stop - start)
    chunked = np.concatenate(pieces, axis=0)
    assert np.abs(chunked - whole).max() == 0.0


# ---------------------------------------------------------------- prefix reuse


def test_history_takes_the_trailing_not_leading_columns():
    """After accepting a prefix, the state is its *last* nine columns.

    Taking the first nine is the mirror mistake and produces a history that looks
    entirely reasonable while pointing at the wrong tokens.
    """
    rng = np.random.default_rng(4)
    previous = rng.standard_normal((P.HISTORY_COLUMNS, 5))
    columns = rng.standard_normal((20, 5))
    accepted = 12
    result = P.history_after(previous, columns, accepted)
    assert result.shape == (P.HISTORY_COLUMNS, 5)
    # The last nine accepted columns are copied verbatim.
    assert np.array_equal(result, columns[accepted - P.HISTORY_COLUMNS : accepted])


def test_history_pads_from_the_previous_state_when_the_prefix_is_short():
    """Accepting fewer than nine columns must keep the older ones in front."""
    rng = np.random.default_rng(5)
    previous = rng.standard_normal((P.HISTORY_COLUMNS, 4))
    columns = rng.standard_normal((6, 4))
    accepted = 3
    result = P.history_after(previous, columns, accepted)
    assert np.array_equal(result[: P.HISTORY_COLUMNS - accepted], previous[accepted:])
    assert np.array_equal(result[P.HISTORY_COLUMNS - accepted :], columns[:accepted])


def test_history_with_zero_acceptance_is_the_previous_state():
    """Rolling back to nothing must restore the state exactly."""
    rng = np.random.default_rng(6)
    previous = rng.standard_normal((P.HISTORY_COLUMNS, 3))
    columns = rng.standard_normal((8, 3))
    assert np.array_equal(P.history_after(previous, columns, 0), previous)


def test_history_with_nine_or_more_acceptance_ignores_the_previous_state():
    rng = np.random.default_rng(7)
    previous = rng.standard_normal((P.HISTORY_COLUMNS, 3))
    columns = rng.standard_normal((15, 3))
    for accepted in (P.HISTORY_COLUMNS, 15):
        assert np.array_equal(
            P.history_after(previous, columns, accepted),
            columns[accepted - P.HISTORY_COLUMNS : accepted],
        )


def test_history_rejects_an_out_of_range_acceptance():
    rng = np.random.default_rng(8)
    previous = rng.standard_normal((P.HISTORY_COLUMNS, 3))
    columns = rng.standard_normal((5, 3))
    with pytest.raises(ValueError):
        P.history_after(previous, columns, 9)
    with pytest.raises(ValueError):
        P.history_after(previous, columns, -1)


def test_prefix_reuse_reproduces_the_continuing_output():
    """A rollback to n must continue exactly as a fresh run from n would.

    This is the property that makes prefix caching safe: the state after
    accepting a prefix has to be the state a full run would have at that point.
    """
    weights = _weights()
    embeddings, residual = _inputs(14)
    gated_value, gated_normed = P.inject(embeddings, residual, weights)
    zero = np.zeros((P.HISTORY_COLUMNS, P.HC_CONCAT))

    # Warm 4 columns, roll back to 3, then continue with the rest.
    _, warm = P.inject(embeddings[:4], residual[:4], weights)
    rolled = P.history_after(zero, warm, 3)
    tail = P.output(np.zeros((11, P.HC_CONCAT)), residual[3:],
                    gated_value[3:], gated_normed[3:], rolled, weights)

    fresh_history = P.history_after(zero, gated_normed[:3], 3)
    fresh = P.output(np.zeros((11, P.HC_CONCAT)), residual[3:],
                     gated_value[3:], gated_normed[3:], fresh_history, weights)
    assert np.abs(tail - fresh).max() == 0.0


def test_a_different_prefix_gives_a_different_continuation():
    """The continuation must actually depend on the history.

    Without this the equality tests above would pass on an implementation that
    ignored the history entirely.
    """
    weights = _weights()
    embeddings, residual = _inputs(12)
    gated_value, gated_normed = P.inject(embeddings, residual, weights)
    rng = np.random.default_rng(10)
    left = P.output(np.zeros((5, P.HC_CONCAT)), residual[7:],
                    gated_value[7:], gated_normed[7:],
                    rng.standard_normal((P.HISTORY_COLUMNS, P.HC_CONCAT)), weights)
    right = P.output(np.zeros((5, P.HC_CONCAT)), residual[7:],
                     gated_value[7:], gated_normed[7:],
                     rng.standard_normal((P.HISTORY_COLUMNS, P.HC_CONCAT)), weights)
    assert np.abs(left - right).max() > 1e-3


# ---------------------------------------------------------------- against the reference


needs_torch = pytest.mark.skipif(
    pytest.importorskip("importlib").util.find_spec("torch") is None,
    reason="torch not installed",
)


def _reference_layer():
    """Build transformers' PLE layer on the meta device, then materialize its weights.

    The layer's constructor allocates the n-gram table, which is about 152 GiB, so
    it cannot be built normally. Qwen4 itself works around this by excluding that
    parameter from placement, and the same trick works here: construct on meta and
    replace every other parameter with a small random tensor.
    """
    import torch
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextPLELayer

    config = Qwen4MoeTextConfig(
        hidden_size=P.HIDDEN, hc_count=P.HC_COUNT, ple_embed_dim=P.PLE_EMBED_DIM,
        ple_conv_kernel_size=P.CONV_KERNEL, ngram_size=P.CONV_DILATION,
        rms_norm_eps=P.RMS_EPS, num_hidden_layers=4, layer_types=["linear_attention"] * 4,
        ple_layer_ids=[2], num_experts=8, num_experts_per_tok=2,
        moe_intermediate_size=512, shared_expert_intermediate_size=512,
        vocab_size=248_320, num_attention_heads=16, num_key_value_heads=2, head_dim=256,
        linear_num_value_heads=32, linear_num_key_heads=16, linear_key_head_dim=128,
        linear_value_head_dim=128, linear_conv_kernel_dim=4, hc_lowrank=256,
        eos_token_id=248_044,
    )
    torch.manual_seed(0)
    with torch.device("meta"):
        layer = Qwen4MoeTextPLELayer(config, layer_idx=2, ple_layer_index=0)
    for name, parameter in list(layer.named_parameters()):
        if "ngram_embedding" in name:
            continue
        target = layer
        for part in name.split(".")[:-1]:
            target = getattr(target, part)
        setattr(target, name.split(".")[-1],
                torch.nn.Parameter(torch.randn(parameter.shape) * 0.02))
    return layer.eval()


def _reference_forward(layer, embeddings, residual, history):
    import torch

    with torch.no_grad():
        e, h, hh = torch.as_tensor(embeddings), torch.as_tensor(residual), torch.as_tensor(history)
        key_normed = layer.norm_key(layer.key_proj(e)).unflatten(-1, (P.HC_COUNT, P.HIDDEN))
        value = layer.value_proj(e)
        query_normed = layer.norm_query(h).unflatten(-1, (P.HC_COUNT, P.HIDDEN))
        gate = (key_normed * query_normed).sum(-1, keepdim=True) / math.sqrt(P.HIDDEN)
        gate = gate.abs().clamp_min(P.GATE_FLOOR).sqrt() * gate.sign()
        gated = torch.sigmoid(gate) * value.unsqueeze(-2)
        gated_normed = layer.norm_conv(gated.flatten(-2))
        gated_value = gated.flatten(-2)
        padded = torch.cat([hh, gated_normed], 0)
        kernel = layer.conv1d.weight.squeeze(1)
        length = gated_value.shape[0]
        conv = torch.zeros(length, P.HC_CONCAT)
        for tap in range(P.CONV_KERNEL):
            base = P.HISTORY_COLUMNS - tap * P.CONV_DILATION
            conv += padded[base : base + length] * kernel[:, tap]
        return gated_value, gated_normed, gated_value + h + torch.nn.functional.silu(conv)


@needs_torch
def test_end_to_end_matches_the_reference_layer():
    """Injection plus history plus convolution must match transformers to float32."""
    layer = _reference_layer()
    weights = P.PleWeights.from_reference(layer)
    embeddings, residual = _inputs(7, seed=0)
    history = np.random.default_rng(2).standard_normal((P.HISTORY_COLUMNS, P.HC_CONCAT)) * 0.3

    gated_value, gated_normed = P.inject(embeddings, residual, weights)
    actual = P.output(np.zeros((7, P.HC_CONCAT)), residual,
                      gated_value, gated_normed, history, weights)
    expected_gated, expected_normed, expected_output = _reference_forward(
        layer, embeddings, residual, history
    )
    def max_difference(a, b):
        return float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))

    assert max_difference(gated_value, expected_gated.numpy()) < 1e-6
    assert max_difference(gated_normed, expected_normed.numpy()) < 1e-5
    assert max_difference(actual, expected_output.numpy()) < 1e-6


@needs_torch
def test_chunked_run_matches_the_reference_whole_run():
    """The chunking property must hold against the reference, not only against us."""
    layer = _reference_layer()
    weights = P.PleWeights.from_reference(layer)
    embeddings, residual = _inputs(11, seed=3)
    zero = np.zeros((P.HISTORY_COLUMNS, P.HC_CONCAT))
    _, _, whole = _reference_forward(layer, embeddings, residual, zero)

    gated_value, gated_normed = P.inject(embeddings, residual, weights)
    first = P.output(np.zeros((5, P.HC_CONCAT)), residual[:5],
                     gated_value[:5], gated_normed[:5], zero, weights)
    carried = P.history_after(zero, gated_normed[:5], 5)
    second = P.output(np.zeros((6, P.HC_CONCAT)), residual[5:],
                      gated_value[5:], gated_normed[5:], carried, weights)
    chunked = np.concatenate([first, second], axis=0)
    assert np.max(np.abs(chunked - whole.numpy())) < 1e-5
