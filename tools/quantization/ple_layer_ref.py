"""Q4-02: PLE injection, per-sequence convolution history, chunk and prefix continuity.

The PLE block is the one place in Qwen4 where a stateful kernel meets a
variable-length batch, so the interesting failures are not in the arithmetic --
the four formulas are already pinned against the reference in Q4-01 and PLE-01 --
but in the three things the plan names: injection into the hyper-connection
stream, the convolution history, and continuity across chunks and prefix reuse.

The convolution is easy to get subtly wrong because of its dilation. With
kernel 4 and dilation 3 the taps read t-9, t-6, t-3 and t, so the state is nine
columns and *not* three: reading the last three columns is the natural mistake
and it drops the three interleaved phases that dilation creates.

The whole path is validated against transformers' `Qwen4MoeTextPLELayer` rather
than against a reimplementation, and the continuity tests then assert the
property that makes chunked execution correct: feeding one sequence in pieces
must equal feeding it whole, both for the residual stream and for the history
carried between pieces.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

GIB = 1024 ** 3

# From config.json.
HIDDEN = 2048
HC_COUNT = 4
HC_CONCAT = HC_COUNT * HIDDEN       # 8192
PLE_EMBED_DIM = 2048
CONV_KERNEL = 4
CONV_DILATION = 3
HISTORY_COLUMNS = (CONV_KERNEL - 1) * CONV_DILATION   # 9
RMS_EPS = 1e-6
GATE_FLOOR = 1e-6


def rms_norm_grouped(x: np.ndarray, weight: np.ndarray, group_size: int,
                     eps: float = RMS_EPS) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    original = x.shape
    grouped = x.reshape(*original[:-1], -1, group_size)
    scaled = grouped * (1.0 / np.sqrt(np.mean(grouped ** 2, axis=-1, keepdims=True) + eps))
    return scaled.reshape(original) * (1.0 + np.asarray(weight, dtype=np.float64))


def signed_sqrt_clamped(a: np.ndarray, floor: float = GATE_FLOOR) -> np.ndarray:
    """`sign(a) * sqrt(max(|a|, floor))`, with sign(0) = 0.

    The reference is `gate.abs().clamp_min(1e-6).sqrt() * gate.sign()`. The clamp
    applies to the magnitude and *before* the square root, so a gate of zero
    becomes 0.5 rather than 0 -- the floor is a value floor, not a sign guard.
    """
    a = np.asarray(a, dtype=np.float64)
    return np.sign(a) * np.sqrt(np.maximum(np.abs(a), floor))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def silu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x * sigmoid(x)


@dataclass
class PleWeights:
    """The nine non-table PLE tensors for one layer."""

    key_proj: np.ndarray        # [8192, 2048]
    value_proj: np.ndarray      # [2048, 2048]
    norm_key: np.ndarray        # [8192]
    norm_query: np.ndarray      # [8192]
    norm_conv: np.ndarray       # [8192]
    conv: np.ndarray            # [8192, 4]

    @classmethod
    def from_reference(cls, module) -> "PleWeights":
        def detach(parameter):
            return parameter.detach().cpu().double().numpy()

        # conv1d.weight is [channels, 1, kernel] for a depthwise conv.
        return cls(
            key_proj=detach(module.key_proj.weight),
            value_proj=detach(module.value_proj.weight),
            norm_key=detach(module.norm_key.weight),
            norm_query=detach(module.norm_query.weight),
            norm_conv=detach(module.norm_conv.weight),
            conv=detach(module.conv1d.weight).reshape(HC_CONCAT, CONV_KERNEL),
        )


def inject(embeddings: np.ndarray, residual: np.ndarray, weights: PleWeights):
    """The gate half of `Qwen4MoeTextPLELayer.forward`, without the convolution.

    Returns (gated_value, gated_value_normed), both [T, 8192]. Keeping the two
    separate matters: the layer's output is `gated_value + conv(normed)`, so
    `gated_value` is the *unnormalized* value and `normed` is what the
    convolution sees. Normalizing the residual it returns would change the
    output by a per-channel factor.
    """
    embeddings = np.asarray(embeddings, dtype=np.float64)
    residual = np.asarray(residual, dtype=np.float64)
    if embeddings.shape[-1] != PLE_EMBED_DIM:
        raise ValueError(f"embeddings must be {PLE_EMBED_DIM}-wide, got {embeddings.shape[-1]}")
    if residual.shape[-1] != HC_CONCAT:
        raise ValueError(f"residual must be {HC_CONCAT}-wide, got {residual.shape[-1]}")
    if embeddings.shape[0] != residual.shape[0]:
        raise ValueError(
            f"embeddings has {embeddings.shape[0]} rows but residual has "
            f"{residual.shape[0]}; the gate pairs them positionwise"
        )

    # key_normed = norm_key(key_proj(embeddings)).unflatten(-1, (C, H))
    key_normed = rms_norm_grouped(embeddings @ weights.key_proj.T, weights.norm_key, HIDDEN)
    # value = value_proj(embeddings)
    value = embeddings @ weights.value_proj.T
    # query_normed = norm_query(residual).unflatten(-1, (C, H))
    query_normed = rms_norm_grouped(residual, weights.norm_query, HIDDEN)

    key_groups = key_normed.reshape(*key_normed.shape[:-1], HC_COUNT, HIDDEN)
    query_groups = query_normed.reshape(*query_normed.shape[:-1], HC_COUNT, HIDDEN)

    # gate = (key * query).sum(-1, keepdim=True) / sqrt(H), then the signed sqrt clamp.
    gate = (key_groups * query_groups).sum(axis=-1, keepdims=True) / math.sqrt(HIDDEN)
    gate = signed_sqrt_clamped(gate)

    # gated_value = sigmoid(gate) * value.unsqueeze(-2), flattened back to [T, 8192]
    gated = sigmoid(gate) * value.reshape(*value.shape[:-1], 1, HIDDEN)
    gated_value = gated.reshape(*gated.shape[:-2], HC_CONCAT)
    gated_normed = rms_norm_grouped(gated_value, weights.norm_conv, HIDDEN)
    return gated_value, gated_normed


def dilated_conv(columns: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Depthwise dilated conv over the last axis, with `t` reading t-9, t-6, t-3, t.

    `columns` is [HISTORY + T, D] with the history already prepended, so every tap
    index is in range. For output column t the taps are
    `columns[HISTORY + t - tap*DILATION]`, which means tap 0 reads furthest back and
    tap 3 reads the current column.

    The slicing is `columns[base : base + T]` with `base = HISTORY - tap*DILATION`,
    a fixed width of T for every tap. My first version wrote `columns[:T - shift]`,
    which shortens the slice as the tap advances and crashed on the second tap;
    the width must be constant because every tap contributes to every output
    column once the history is in place.
    """
    columns = np.asarray(columns, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    if kernel.shape != (columns.shape[-1], CONV_KERNEL):
        raise ValueError(f"kernel must be {(columns.shape[-1], CONV_KERNEL)}, got {kernel.shape}")
    if columns.shape[0] <= HISTORY_COLUMNS:
        raise ValueError("columns must carry the history prefix")
    length = columns.shape[0] - HISTORY_COLUMNS
    out = np.zeros((length, columns.shape[-1]))
    for tap in range(CONV_KERNEL):
        base = HISTORY_COLUMNS - tap * CONV_DILATION
        out += columns[base : base + length] * kernel[:, tap]
    return out


def prepend_history(current: np.ndarray, history: np.ndarray) -> np.ndarray:
    """Prepend the carried nine columns, so tap 0 at t=0 reads history column 9-9=0.

    `history` is [9, D] holding the nine columns immediately preceding t=0, in
    order. Concat then step is what the C++ contract describes as
    `before.history[b][c,9+k]` for negative `k`.
    """
    current = np.asarray(current, dtype=np.float64)
    history = np.asarray(history, dtype=np.float64)
    if history.shape != (HISTORY_COLUMNS, current.shape[-1]):
        raise ValueError(
            f"history must be {(HISTORY_COLUMNS, current.shape[-1])}, got {history.shape}"
        )
    return np.concatenate([history, current], axis=0)


def output(current: np.ndarray, residual: np.ndarray, gated_value: np.ndarray,
           gated_normed: np.ndarray, history: np.ndarray, weights: PleWeights) -> np.ndarray:
    """`gated_value + conv_add(residual, gated_normed)` with the history prepended."""
    padded = prepend_history(gated_normed, history)
    conv = dilated_conv(padded, weights.conv)
    return gated_value + residual + silu(conv)


def history_after(previous_history: np.ndarray, columns: np.ndarray,
                  accepted: int) -> np.ndarray:
    """The next history, given the previous one and the accepted record prefix."""
    previous_history = np.asarray(previous_history, dtype=np.float64)
    columns = np.asarray(columns, dtype=np.float64)
    if previous_history.shape[0] != HISTORY_COLUMNS:
        raise ValueError(f"previous history must have {HISTORY_COLUMNS} rows")
    if not 0 <= accepted <= columns.shape[0]:
        raise ValueError(f"accepted {accepted} outside [0, {columns.shape[0]}]")
    # Flatten to a single stream: the last nine columns are the previous history
    # followed by the accepted columns, which is exactly the contract's
    # "before.history[b][c,9+k] if k<0 else records.values[c,k,b]".
    combined = np.concatenate([previous_history, columns[:accepted]], axis=0)
    return combined[-HISTORY_COLUMNS:]
