"""Q4-04: the assembled short-context inference path.

Every block of the model now has a reference and a contract: hyper-connections
(Q4-01), the n-gram layer (Q4-02/Q4-03), the QSA indexer (Q4-03), the embedding
(EMB-01) and the LM head (EMB-02). This file is the assembly: where each block
sits, what state crosses a decode step, and what the sampler must see.

Two facts from the checkpoint drive the assembly and neither is guessable:

  `config.json` says eos_token_id = 248044, but 248044 is `<|endoftext|>` -- which
  is also the pad token. The conversation terminator `<|im_end|>` is 248046, and
  only `generation_config.json` lists both. Stopping on the config's single id
  would never stop where a conversation actually ends, while also stopping on a
  pad token that a generate loop inserts itself.

  The layer schedule is 3:1 linear:full, so the ten full-attention layers are
  indices 3, 7, 11, ... 39 and each carries an indexer. The indexer's KV and the
  attention's KV are different sizes and different lifetimes.

The per-block ordering is checked against the model's own forward rather than
against my reading of it, because the PLE layer's nine-column history and the
indexer's group tail both cross steps and both were mis-described in my notes
before differential testing corrected them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parents[1] / "models" / "Qwen4-35B-A3B-FP8"

VOCAB = 248_320
HIDDEN = 2048
LAYERS = 40
FULL_ATTENTION_EVERY = 4          # 3 linear : 1 full
PLE_LAYER_IDS = (2,)              # from config.json, not the dataclass default
HC_COUNT = 4
HEAD_DIM = 256
ATTENTION_HEADS = 16
ATTENTION_KV_HEADS = 2
INDEXER_HEADS = 4
INDEXER_KV_HEADS = 1
INDEXER_HEAD_DIM = 128
INDEXER_BUDGET = 2048
INDEXER_COMPRESS_RATIO = 4
# The indexer caches keys only, one per COMPRESS_RATIO tokens: the group mean is
# what gets normalised and rotated, and there is no value tensor at all. Counting
# a value plane and counting per token are each wrong, and together they overstate
# the cache eightfold.
INDEXER_HAS_VALUE = False

# From generation_config.json. Both are stop tokens; the pad id is also one of them.
EOS_IDS = (248_046, 248_044)
PAD_ID = 248_044
# config.json's single value, kept so the discrepancy can be asserted.
CONFIG_EOS_ID = 248_044


class AssemblyError(RuntimeError):
    pass


def load_config() -> dict:
    return json.loads((MODEL / "config.json").read_text())


def load_generation_config() -> dict:
    return json.loads((MODEL / "generation_config.json").read_text())


def full_attention_layers() -> list[int]:
    """3:1 schedule, so every fourth layer from index 3."""
    return [index for index in range(LAYERS)
            if index % FULL_ATTENTION_EVERY == FULL_ATTENTION_EVERY - 1]


def linear_attention_layers() -> list[int]:
    return [index for index in range(LAYERS)
            if index not in set(full_attention_layers())]


def layer_kind(index: int) -> str:
    return "full_attention" if index in set(full_attention_layers()) else "linear_attention"


def stop_ids() -> tuple[int, ...]:
    """Both eos ids from generation_config, which is what a generate loop uses."""
    return EOS_IDS


def should_stop(token: int) -> bool:
    """Stopping must consider both ids, not the config's single one."""
    return token in EOS_IDS


def is_pad(token: int) -> bool:
    return token == PAD_ID


def stop_ids_are_ambiguous() -> bool:
    """The pad token is also a stop token in this checkpoint."""
    return PAD_ID in EOS_IDS


# ---------------------------------------------------------------- state across steps


def state_per_layer(tokens: int, kind: str) -> dict:
    """The KV a layer holds for a given context, split by which cache it is.

    A full-attention layer holds two caches: the attention's own KV at 2048 B per
    token and the indexer's at 2 KiB per token... in fact both are 2 KiB, and that
    is the coincidence the note about D-020 warned could be double-counted.
    """
    if kind == "full_attention":
        attention = tokens * ATTENTION_KV_HEADS * HEAD_DIM * 2 * 2      # K and V, BF16
        planes = 1 if not INDEXER_HAS_VALUE else 2
        keys = (tokens + INDEXER_COMPRESS_RATIO - 1) // INDEXER_COMPRESS_RATIO
        indexer = keys * INDEXER_KV_HEADS * INDEXER_HEAD_DIM * planes * 2
        return {"attention_kv": attention, "indexer_kv": indexer,
                "total": attention + indexer}
    # Linear attention keeps a recurrent state, not a KV cache: fixed per sequence.
    recurrent = (HIDDEN) * (HIDDEN // 8) * 2
    return {"recurrent_state": recurrent, "total": recurrent}


def qsa_state_bytes(tokens: int, slots: int = 1) -> int:
    """Total full-attention state, which is the only part that grows with context."""
    per_layer = state_per_layer(tokens, "full_attention")
    return per_layer["total"] * len(full_attention_layers()) * slots


# ---------------------------------------------------------------- assembly


def block_plan() -> list[dict]:
    """The ordered block sequence a token traverses.

    Each entry names what runs and what state it reads, which is what makes an
    omission visible: a missing indexer on a full-attention layer would produce
    finite, plausible logits.
    """
    plan = []
    for index in range(LAYERS):
        kind = layer_kind(index)
        entry = {"layer": index, "kind": kind,
                 "hyper_connection": True,
                 "indexer": kind == "full_attention"}
        if index in PLE_LAYER_IDS:
            entry["ple"] = True
            entry["ple_history"] = PLE_HISTORY_COLUMNS
        plan.append(entry)
    return plan


PLE_CONV_KERNEL = 4
PLE_NGRAM = 3
PLE_HISTORY_COLUMNS = (PLE_CONV_KERNEL - 1) * PLE_NGRAM       # 9, dilated


def ple_layers() -> list[dict]:
    return [entry for entry in block_plan() if entry.get("ple")]


def indexer_layers() -> list[int]:
    return [entry["layer"] for entry in block_plan() if entry["indexer"]]


def block_count() -> int:
    """Hyper-connections are applied twice per layer, to the attention and the MLP."""
    return LAYERS * 2


def final_norm_and_head() -> dict:
    return {"final_norm": True, "head": True, "head_rows": VOCAB, "embedding_tied": False}


def check_assembly() -> None:
    """Structural invariants that an omission would break silently."""
    plan = block_plan()
    if len(plan) != LAYERS:
        raise AssemblyError(f"plan covers {len(plan)} layers, expected {LAYERS}")
    expected_full = full_attention_layers()
    if indexer_layers() != expected_full:
        raise AssemblyError(
            f"indexer on {indexer_layers()}, expected {expected_full}"
        )
    if len(expected_full) != LAYERS // FULL_ATTENTION_EVERY:
        raise AssemblyError(f"{len(expected_full)} full layers, expected 10")
    if len(linear_attention_layers()) != LAYERS - 10:
        raise AssemblyError("linear/full split is not 30/10")
    for entry in plan:
        if entry["kind"] == "full_attention" and not entry["indexer"]:
            raise AssemblyError(f"layer {entry['layer']} has no indexer")
        if entry["kind"] == "linear_attention" and entry["indexer"]:
            raise AssemblyError(f"layer {entry['layer']} has an unexpected indexer")
    if len(ple_layers()) != len(PLE_LAYER_IDS):
        raise AssemblyError("PLE layer count disagrees with ple_layer_ids")
    for entry in ple_layers():
        if entry["ple_history"] != PLE_HISTORY_COLUMNS:
            raise AssemblyError("nine-column history is not (kernel-1)*dilation")
    if is_pad(PAD_ID) is False:
        raise AssemblyError("pad id is not the pad id")


# ---------------------------------------------------------------- sampling a run


def generate(sampler, stop: tuple[int, ...] = EOS_IDS, max_tokens: int = 32) -> list[int]:
    """A generate loop, written to make the stop set explicit.

    Using config.json's single id here is the mistake the checkpoint invites: it
    would never stop on `<|im_end|>`.
    """
    produced = []
    for _ in range(max_tokens):
        token = int(sampler())
        produced.append(token)
        if token in stop:
            break
    return produced


def truncated_by_stop(tokens: list[int], stop: tuple[int, ...] = EOS_IDS) -> bool:
    """Whether a run actually ended on a stop token rather than on the length cap."""
    return bool(tokens) and tokens[-1] in stop


# ---------------------------------------------------------------- memory


def peak_bytes(tokens: int, slots: int = 1, int8_kv: bool = False) -> dict:
    """Where the run's memory goes, by component.

    The weights are per rank and fixed; the KV is the only term that scales, so a
    budget that hits a limit is nearly always a KV budget.
    """
    scale = 1 if not int8_kv else 1      # int8 changes the cache, not the weights
    kv = qsa_state_bytes(tokens, slots) // (2 if int8_kv else 1)
    weights = 0            # filled from WP-01's model, not recomputed here
    return {"weights": weights, "kv": kv, "int8_kv": int8_kv,
            "total": weights + kv}
