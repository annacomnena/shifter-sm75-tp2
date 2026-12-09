"""Qwen4 MTP execution and speculation reference, independent of CUDA.

The installed Transformers 5.26 implementation splits Qwen4 MTP into three
pieces:

* ``MtpLayerHC`` normalizes the next-token embedding and the pre-final-mixer
  target hidden state, broadcasts the embedding over all four HC streams, runs
  the Qwen4 decoder block, and collapses the four streams with the top mixer.
* ``MtpModel`` reuses the target embedding and LM head, advances one layer by
  one token, and keeps the pre-top-mixer four-stream state as the next layer's
  conditioning. The shipped checkpoint has one physical MTP block, so depths 2
  and 3 invoke that block and logic repeatedly rather than loading more copies.
* `MtpCache` shifts query and mask offsets by ``depth + 1``. Target verification
  emits one decision for each drafted token plus one bonus/replacement position.

The decoder block itself is supplied as a callback. That keeps this reference
useful before and after the QCW4 QSA+MoE block is wired into the runtime, and it
lets tests isolate the stem, top mixer, rollover, and verification contracts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

HC_COUNT = 4
HIDDEN = 2048
HC_LOWRANK = 256
HC_CONCAT = HC_COUNT * HIDDEN
RMS_EPS = 1e-6


class MtpReferenceError(RuntimeError):
    pass


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = RMS_EPS,
             group_size: int | None = None) -> np.ndarray:
    """RMSNorm with Qwen4's ``(1 + weight)`` affine."""
    x = np.asarray(x, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    if x.shape[-1] != weight.shape[0]:
        raise MtpReferenceError(
            f"RMSNorm width {x.shape[-1]} does not match weight {weight.shape[0]}"
        )
    if group_size is not None and x.shape[-1] % group_size:
        raise MtpReferenceError(
            f"RMSNorm width {x.shape[-1]} is not divisible by group {group_size}"
        )
    if group_size is None:
        normalized = x * (1.0 / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps))
    else:
        original_shape = x.shape
        grouped = x.reshape(*original_shape[:-1], -1, group_size)
        grouped = grouped * (
            1.0 / np.sqrt(np.mean(grouped ** 2, axis=-1, keepdims=True) + eps)
        )
        normalized = grouped.reshape(original_shape)
    return normalized * (1.0 + weight)


def linear(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """PyTorch ``nn.Linear`` without bias, using its ``[out,in]`` weight order."""
    x = np.asarray(x, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    if x.shape[-1] != weight.shape[1]:
        raise MtpReferenceError(
            f"linear input width {x.shape[-1]} does not match weight {weight.shape}"
        )
    return x @ weight.T


def hyper_connection_mix(hyper_input: np.ndarray, *, norm: np.ndarray,
                         down: np.ndarray, up: np.ndarray,
                         count: int = HC_COUNT, hidden: int = HIDDEN,
                         eps: float = RMS_EPS) -> np.ndarray:
    """The official top-level ``use_combine=False`` HC final mix."""
    hyper_input = np.asarray(hyper_input, dtype=np.float64)
    if hyper_input.shape[-1] != count * hidden:
        raise MtpReferenceError(
            f"hyper input width {hyper_input.shape[-1]} != {count * hidden}"
        )
    normalized = rms_norm(hyper_input, norm, eps=eps, group_size=hidden)
    lowrank = linear(normalized, down) / count
    mixer = lowrank * (1.0 / (1.0 + np.exp(-lowrank)))
    mixer = 1.0 / (1.0 + np.exp(-linear(mixer, up)))
    mixer = mixer.reshape(*mixer.shape[:-1], count, hidden)
    streams = normalized.reshape(*normalized.shape[:-1], count, hidden)
    return np.mean(mixer * streams, axis=-2)


@dataclass(frozen=True)
class MtpStemWeights:
    """The seven checkpoint tensors that connect target state into the MTP block."""

    embedding_norm: np.ndarray  # [H]
    hidden_norm: np.ndarray  # [4H]
    e_proj: np.ndarray  # [H,H]
    h_proj: np.ndarray  # [H,H]
    top_norm: np.ndarray  # [4H]
    top_down: np.ndarray  # [hc_lowrank,4H]
    top_up: np.ndarray  # [4H,hc_lowrank]

    def validate(self) -> None:
        expected = {
            "embedding_norm": (HIDDEN,),
            "hidden_norm": (HC_CONCAT,),
            "e_proj": (HIDDEN, HIDDEN),
            "h_proj": (HIDDEN, HIDDEN),
            "top_norm": (HC_CONCAT,),
            "top_down": (HC_LOWRANK, HC_CONCAT),
            "top_up": (HC_CONCAT, HC_LOWRANK),
        }
        for name, shape in expected.items():
            actual = getattr(self, name).shape
            if actual != shape:
                raise MtpReferenceError(f"{name}: shape {actual}, expected {shape}")


@dataclass(frozen=True)
class MtpLayerOutput:
    proposal_hidden: np.ndarray  # [T,H]
    next_conditioning: np.ndarray  # [T,4H]


def layer_forward(
    inputs_embeds: np.ndarray,
    previous_hidden_state: np.ndarray,
    *,
    stem_weights: MtpStemWeights,
    decoder_block: Callable[[np.ndarray, int], np.ndarray],
    layer_idx: int,
    eps: float = RMS_EPS,
) -> MtpLayerOutput:
    """Official ``MtpLayerHC.forward`` with the decoder block delegated.

    ``previous_hidden_state`` is the target's four-stream hidden state before
    the final top mixer, not the ordinary ``[T,H]`` last hidden state. The
    returned conditioning is the post-block, pre-top-mixer ``[T,4H]`` state used
    by the next autoregressive MTP step.
    """
    embeddings = np.asarray(inputs_embeds, dtype=np.float64)
    previous = np.asarray(previous_hidden_state, dtype=np.float64)
    if embeddings.ndim != 2 or embeddings.shape[-1] != HIDDEN:
        raise MtpReferenceError(
            f"input embeddings: shape {embeddings.shape}, expected [T,{HIDDEN}]"
        )
    if previous.ndim != 2 or previous.shape[-1] != HC_CONCAT:
        raise MtpReferenceError(
            f"previous hidden state: shape {previous.shape}, expected [T,{HC_CONCAT}]"
        )
    if embeddings.shape[0] != previous.shape[0]:
        raise MtpReferenceError("input embeddings and previous hidden state lengths differ")
    stem_weights.validate()

    projected_embedding = linear(
        rms_norm(embeddings, stem_weights.embedding_norm, eps=eps), stem_weights.e_proj
    )
    normalized_hidden = rms_norm(
        previous, stem_weights.hidden_norm, eps=eps, group_size=HIDDEN
    )
    normalized_hidden = normalized_hidden.reshape(-1, HC_COUNT, HIDDEN)
    hidden = linear(normalized_hidden, stem_weights.h_proj)
    hidden = hidden + projected_embedding[:, None, :]
    hidden = hidden.reshape(-1, HC_CONCAT)

    next_conditioning = np.asarray(decoder_block(hidden, layer_idx), dtype=np.float64)
    if next_conditioning.shape != hidden.shape:
        raise MtpReferenceError(
            f"decoder block output: shape {next_conditioning.shape}, expected {hidden.shape}"
        )
    proposal_hidden = hyper_connection_mix(
        next_conditioning,
        norm=stem_weights.top_norm,
        down=stem_weights.top_down,
        up=stem_weights.top_up,
        eps=eps,
    )
    return MtpLayerOutput(proposal_hidden, next_conditioning)


@dataclass
class DraftResult:
    tokens: list[int]
    logits: np.ndarray  # [depth,V], float32


def draft(
    inputs_embeds: np.ndarray,
    target_conditioning: np.ndarray,
    input_ids: np.ndarray,
    *,
    stem_weights: MtpStemWeights,
    decoder_block: Callable[[np.ndarray, int], np.ndarray],
    embed_token: Callable[[int], np.ndarray],
    lm_head: np.ndarray,
    depth: int,
    sample: Callable[[np.ndarray], int] | None = None,
) -> DraftResult:
    """Repeatedly invoke the official one-physical-layer MTP path.

    The target conditioning has one row for every row of the first ``input_ids``.
    After each step, the newly sampled token is embedded through the shared
    main embedding and shifts into the next step's input window. The post-block
    conditioning becomes the next previous hidden.
    """
    if depth < 0:
        raise MtpReferenceError("MTP draft depth must be nonnegative")
    if depth == 0:
        return DraftResult([], np.empty((0, lm_head.shape[0]), np.float32))
    input_ids = np.asarray(input_ids, dtype=np.int64)
    conditioning = np.asarray(target_conditioning, dtype=np.float64)
    embeddings = np.asarray(inputs_embeds, dtype=np.float64)
    if input_ids.ndim != 1 or embeddings.shape != (input_ids.size, HIDDEN):
        raise MtpReferenceError("input ids and embeddings must describe the same flat token window")
    if conditioning.shape != (input_ids.size, HC_CONCAT):
        raise MtpReferenceError(
            "target conditioning must be [same length as input ids, 8192]"
        )
    if lm_head.shape[1] != HIDDEN:
        raise MtpReferenceError("shared LM head input width must be H=2048")
    sampler = sample or (lambda scores: int(np.argmax(scores)))
    tokens: list[int] = []
    logits: list[np.ndarray] = []
    for layer_idx in range(depth):
        output = layer_forward(
            embeddings,
            conditioning,
            stem_weights=stem_weights,
            decoder_block=decoder_block,
            layer_idx=layer_idx,
        )
        scores = linear(output.proposal_hidden, lm_head)[-1]
        token = int(sampler(scores))
        if not 0 <= token < lm_head.shape[0]:
            raise MtpReferenceError(f"sampled token {token} outside vocabulary")
        tokens.append(token)
        logits.append(scores.astype(np.float32))
        if layer_idx + 1 < depth:
            next_embedding = np.asarray(embed_token(token), dtype=np.float64)
            if next_embedding.shape != (HIDDEN,):
                raise MtpReferenceError(
                    f"embedding for token {token}: shape {next_embedding.shape}, "
                    f"expected ({HIDDEN},)"
                )
            embeddings = np.concatenate([embeddings[1:], next_embedding[None]], axis=0)
        conditioning = output.next_conditioning
    return DraftResult(tokens, np.stack(logits, axis=0))


def mtp_query_offsets(depths: tuple[int, ...] = (0, 1, 2, 3, 4),
                      past_length: int = 0) -> tuple[tuple[int, int], ...]:
    """Return ``(depth, query_offset)`` pairs for the official cache contract."""
    return tuple((depth, past_length + depth + 1) for depth in depths)


def mtp_mask_offsets(depths: tuple[int, ...] = (0, 1, 2, 3, 4)) -> tuple[tuple[int, int], ...]:
    """Return ``(depth, mask_offset)`` pairs for the official cache contract."""
    return tuple((depth, depth + 1) for depth in depths)


def greedy_verify(target_logits: np.ndarray, proposals: list[int]) -> tuple[list[int], int]:
    """Greedy target verification and the exact accepted-prefix count."""
    logits = np.asarray(target_logits)
    proposals = list(proposals)
    if logits.ndim != 2 or logits.shape[0] != len(proposals) + 1:
        raise MtpReferenceError(
            "greedy verification requires target logits with draft_count + 1 rows"
        )
    selected = np.argmax(logits, axis=-1).astype(np.int64)
    accepted = 0
    for index, proposal in enumerate(proposals):
        if int(selected[index]) != proposal:
            break
        accepted += 1
    return [int(token) for token in selected[: accepted + 1]], accepted


def official_greedy_verify(target_logits: np.ndarray, proposals: list[int]
                           ) -> tuple[list[int], int]:
    """Same contract as ``greedy_verify``, expressed with Transformers's rule."""
    logits = np.asarray(target_logits, dtype=np.float32)
    proposals = list(proposals)
    selected = logits.argmax(axis=-1)
    matches = 0
    for candidate, target in zip(proposals, selected):
        if candidate != target:
            break
        matches += 1
    valid = [int(token) for token in selected[: matches + 1]]
    return valid, matches


__all__ = [
    "DraftResult",
    "HC_CONCAT",
    "HC_COUNT",
    "HC_LOWRANK",
    "HIDDEN",
    "MtpLayerOutput",
    "MtpReferenceError",
    "MtpStemWeights",
    "draft",
    "greedy_verify",
    "hyper_connection_mix",
    "layer_forward",
    "linear",
    "mtp_mask_offsets",
    "mtp_query_offsets",
    "official_greedy_verify",
    "rms_norm",
]
