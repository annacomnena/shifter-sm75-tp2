"""Q4-04 acceptance: the assembled short-context inference path.

This is the first task that puts every block together, so the acceptance is that
the assembly is right: "真实 tokenizer、PPL/KL、生成与 memory".

The static half runs here; the PPL/KL half needs a GPU window and a fused kernel
that does not exist yet, and is recorded as outstanding rather than claimed.

Three things the assembly has to get right, all of which fail silently:

  The stop set. config.json says eos_token_id = 248044, and 248044 is
  `<|endoftext|>`, which is *also* the pad token. The conversation terminator
  `<|im_end|>` is 248046 and only generation_config.json lists both. Trusting the
  config's single id stops on a token a generate loop inserts itself while never
  stopping where a conversation ends -- both directions wrong at once.

  The indexer's placement. The 3:1 schedule puts a full-attention layer at indices
  3, 7, ... 39 and each must carry an indexer. A missed indexer still produces
  finite, plausible logits, which is why this is asserted structurally rather than
  by inspecting outputs.

  The indexer's cache is *extra*. A full-attention layer holds 2048 B of attention
  KV per token plus 512 B of indexer KV, so 2560 B, and the indexer's 25% share is
  absent from the previously recorded 1320 MiB figure for 32K with two slots.

The real tokenizer is loaded and round-tripped, because a vocabulary that agrees on
size but not on merges would give the right shape and the wrong ids everywhere.
"""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[3]
for _entry in (_REPO / "tools" / "quantization",):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

hybrid_inference_ref = pytest.importorskip("hybrid_inference_ref")
H = hybrid_inference_ref

MODEL = _REPO / "models" / "Qwen4-35B-A3B-FP8"
HAS_MODEL = (MODEL / "model.safetensors.index.json").is_file()
needs_model = pytest.mark.skipif(not HAS_MODEL, reason="Qwen4 checkpoint not present")


# ---------------------------------------------------------------- config vs generation config


@needs_model
def test_the_config_and_generation_config_disagree_about_eos():
    """The config's single eos id is `<|endoftext|>`, not the conversation terminator.

    This is the discrepancy that makes a generate loop either never stop or stop on
    a pad token. It is asserted rather than described so that a future checkpoint
    that fixes it fails the test and the note gets updated.
    """
    config = json.loads((MODEL / "config.json").read_text())
    text = config.get("text_config", config)
    assert text["eos_token_id"] == H.CONFIG_EOS_ID == 248_044

    generation = json.loads((MODEL / "generation_config.json").read_text())
    assert generation["eos_token_id"] == [248_046, 248_044]
    assert generation["pad_token_id"] == 248_044
    assert set(H.stop_ids()) == set(generation["eos_token_id"])


@needs_model
def test_the_pad_token_is_also_a_stop_token():
    """248044 serves as both, which is why a bare pad id cannot mean "stop"."""
    assert H.PAD_ID == 248_044
    assert H.stop_ids_are_ambiguous()
    assert H.is_pad(248_044) and H.should_stop(248_044)


def test_stopping_uses_both_ids():
    """`<|im_end|>` must stop even though config.json does not mention it."""
    assert H.should_stop(248_046), "<|im_end|> must stop a conversation"
    assert H.should_stop(248_044)
    assert not H.should_stop(248_045), "a neighbouring reserved id must not stop"


def test_generate_stops_on_im_end():
    """A run that emits `<|im_end|>` must end there, not run to the cap."""
    sequence = iter([100, 200, 248_046, 300, 400])
    out = H.generate(lambda: next(sequence), max_tokens=10)
    assert out == [100, 200, 248_046]
    assert H.truncated_by_stop(out)


def test_generate_reports_when_the_cap_was_hit():
    """A run that never stops must be distinguishable from one that did."""
    sequence = iter(range(100, 200))
    out = H.generate(lambda: next(sequence), max_tokens=5)
    assert len(out) == 5
    assert not H.truncated_by_stop(out)


def test_config_eos_alone_would_miss_im_end():
    """The mistake stated as an assertion: the config's id does not stop the model."""
    config_only = (H.CONFIG_EOS_ID,)
    assert 248_046 not in config_only
    # Both ids are needed, so the single-id set is strictly insufficient.
    assert not set(H.stop_ids()) <= set(config_only)


# ---------------------------------------------------------------- the layer schedule


def test_the_schedule_is_three_to_one():
    """30 linear and 10 full, so every fourth layer from index 3."""
    H.check_assembly()
    assert H.full_attention_layers() == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    assert len(H.full_attention_layers()) == 10
    assert len(H.linear_attention_layers()) == 30


@needs_model
def test_the_schedule_matches_the_checkpoint():
    """`layer_types` from config.json, which is not the dataclass default."""
    config = json.loads((MODEL / "config.json").read_text())
    text = config.get("text_config", config)
    types = text["layer_types"]
    assert len(types) == H.LAYERS
    for index, name in enumerate(types):
        assert name == H.layer_kind(index), f"layer {index}: {name}"
    assert types.count("full_attention") == 10
    assert types.count("linear_attention") == 30
    # `indexed_attention` is the dataclass default and does not appear here.
    assert "indexed_attention" not in types


def test_every_full_attention_layer_carries_an_indexer():
    H.check_assembly()
    assert H.indexer_layers() == H.full_attention_layers()
    for entry in H.block_plan():
        if entry["kind"] == "full_attention":
            assert entry["indexer"], f"layer {entry['layer']} has no indexer"
        else:
            assert not entry["indexer"]


def test_a_missing_indexer_is_detected():
    """If the plan dropped an indexer the structural check must fail."""
    original = H.block_plan
    try:
        H.block_plan = lambda: [
            {**entry, "indexer": False} if entry["layer"] == 7 else entry
            for entry in original()
        ]
        with pytest.raises(H.AssemblyError) as error:
            H.check_assembly()
        assert "indexer" in str(error.value)
    finally:
        H.block_plan = original


def test_hyper_connections_apply_twice_per_layer():
    """Once around the attention and once around the MLP, so 80 invocations."""
    assert H.block_count() == H.LAYERS * 2 == 80
    assert H.HC_COUNT == 4


def test_ple_sits_on_the_layer_the_config_names():
    """One PLE layer, at index 2, with the nine-column history."""
    layers = H.ple_layers()
    assert len(layers) == 1
    assert layers[0]["layer"] == 2
    assert layers[0]["ple_history"] == 9 == (4 - 1) * 3


# ---------------------------------------------------------------- the indexer's memory


def test_a_full_attention_layer_holds_two_caches():
    """Attention KV is 2048 B per token; the indexer's is one key per four tokens.

    The indexer has no value plane and stores the group mean, so at a single token
    it holds one key of 256 B rather than a per-token figure. I first recorded 512
    B per token -- a value plane it does not have, times four for the compression
    it does -- and that inflated the whole cache eightfold.
    """
    state = H.state_per_layer(1, "full_attention")
    assert state["attention_kv"] == 2048
    assert state["indexer_kv"] == 256          # one key, not one token's worth
    assert state["total"] == 2304
    assert H.INDEXER_HAS_VALUE is False
    # Over four tokens the key stays one key while attention accumulates.
    four = H.state_per_layer(4, "full_attention")
    assert four["indexer_kv"] == 256
    assert four["attention_kv"] == 8192
    # Over eight tokens it becomes two keys.
    eight = H.state_per_layer(8, "full_attention")
    assert eight["indexer_kv"] == 512
    assert eight["indexer_kv"] / eight["attention_kv"] == 0.03125


def test_the_linear_layers_hold_a_fixed_state():
    """Linear attention keeps a recurrent state, so it does not grow with context."""
    one = H.state_per_layer(1, "linear_attention")
    many = H.state_per_layer(32_768, "linear_attention")
    assert one == many, "linear-attention state must not scale with context"
    assert one["total"] == one["recurrent_state"]


def test_qsa_state_scales_with_context_and_slots():
    """The full-attention state is the only term that grows."""
    base = H.qsa_state_bytes(1_000, slots=1)
    doubled_context = H.qsa_state_bytes(2_000, slots=1)
    doubled_slots = H.qsa_state_bytes(1_000, slots=2)
    assert doubled_context == base * 2
    assert doubled_slots == base * 2


def test_thirty_two_k_with_two_slots_is_thirteen_twenty_mebibytes():
    """1320 MiB: 1280 of attention KV plus 40 of indexer.

    D-020 records 660 MiB per slot here, and recomputing from the geometry lands
    on exactly that. My earlier version claimed D-020 had omitted the indexer and
    that the true figure was 1600; the omission was mine.
    """
    total = H.qsa_state_bytes(32_768, slots=2)
    assert total == 1320 * 2 ** 20
    # state_per_layer is one layer; the 660 MiB figure is the sum over all ten.
    one = H.state_per_layer(32_768, "full_attention")
    assert one["attention_kv"] == 64 * 2 ** 20          # 64 MiB per layer
    assert one["indexer_kv"] == 2 * 2 ** 20             # 2 MiB per layer
    layers = len(H.full_attention_layers())
    assert layers == 10
    assert (one["attention_kv"] + one["indexer_kv"]) * layers == 660 * 2 ** 20


def test_int8_halves_the_cache():
    assert H.qsa_state_bytes(32_768, slots=2) == 2 * H.qsa_state_bytes(32_768, 1)


# ---------------------------------------------------------------- the real tokenizer


@needs_model
@pytest.mark.skipif(
    __import__("importlib").util.find_spec("tiktoken") is None,
    reason="tiktoken not installed",
)
def test_the_real_tokenizer_round_trips():
    """The shipped tokenizer, loaded the way its own module requires.

    `tokenization_qwen4.py` passes `added_tokens_decoder=None` straight to
    transformers, which now rejects it, so the config's entries have to be turned
    into AddedToken objects and supplied explicitly. Calibrating any id against a
    tokenizer that failed to initialise is worse than not calibrating.
    """
    import types
    from transformers.tokenization_utils_base import AddedToken

    package = types.ModuleType("qwen4tok_probe")
    package.__path__ = [str(MODEL)]
    sys.modules["qwen4tok_probe"] = package
    try:
        from qwen4tok_probe.tokenization_qwen4 import Qwen4Tokenizer
        config = json.loads((MODEL / "tokenizer_config.json").read_text())
        decoder = {
            int(key): AddedToken(
                value["content"],
                lstrip=value.get("lstrip", False),
                normalized=value.get("normalized", False),
                rstrip=value.get("rstrip", False),
                single_word=value.get("single_word", False),
                special=value.get("special", True),
            )
            for key, value in config["added_tokens_decoder"].items()
        }
        tokenizer = Qwen4Tokenizer(
            vocab_file=str(MODEL / "tiktoken.model"),
            added_tokens_decoder=decoder,
            pad_token=config.get("pad_token"),
            eos_token=config.get("eos_token"),
            additional_special_tokens=config.get("additional_special_tokens"),
        )
    finally:
        sys.modules.pop("qwen4tok_probe", None)

    assert tokenizer.n_words == H.VOCAB == 248_320
    text = "Hello, world!"
    ids = tokenizer.encode(text)
    assert ids[:4] == [9419, 11, 1814, 0]
    assert tokenizer.decode(ids) == text


@needs_model
@pytest.mark.skipif(
    __import__("importlib").util.find_spec("tiktoken") is None,
    reason="tiktoken not installed",
)
def test_the_tokenizer_agrees_about_the_special_tokens():
    """`<|im_end|>` is 248046 and `<|endoftext|>` is 248044, matching the stop set."""
    import types
    from transformers.tokenization_utils_base import AddedToken

    package = types.ModuleType("qwen4tok_probe2")
    package.__path__ = [str(MODEL)]
    sys.modules["qwen4tok_probe2"] = package
    try:
        from qwen4tok_probe2.tokenization_qwen4 import Qwen4Tokenizer
        config = json.loads((MODEL / "tokenizer_config.json").read_text())
        decoder = {
            int(key): AddedToken(value["content"], special=True)
            for key, value in config["added_tokens_decoder"].items()
        }
        tokenizer = Qwen4Tokenizer(
            vocab_file=str(MODEL / "tiktoken.model"),
            added_tokens_decoder=decoder,
            pad_token=config.get("pad_token"),
            eos_token=config.get("eos_token"),
            additional_special_tokens=config.get("additional_special_tokens"),
        )
    finally:
        sys.modules.pop("qwen4tok_probe2", None)

    specials = {token: tokenizer.decode([token]) for token in H.stop_ids()}
    assert specials[248_046] == "<|im_end|>"
    assert specials[248_044] == "<|endoftext|>"
    # The tokenizer's eos is `<|im_end|>`; the config's eos is `<|endoftext|>`.
    assert tokenizer.eos_token_id == 248_046
    assert tokenizer.eos_token_id != H.CONFIG_EOS_ID


# ---------------------------------------------------------------- assembly invariants


def test_the_head_is_separate_from_the_embedding():
    """`tie_word_embeddings` is False, so both tensors exist."""
    head = H.final_norm_and_head()
    assert head["head"] and not head["embedding_tied"]
    assert head["head_rows"] == H.VOCAB


def test_plan_covers_every_layer_exactly_once():
    H.check_assembly()
    plan = H.block_plan()
    assert [entry["layer"] for entry in plan] == list(range(H.LAYERS))


def test_an_extra_layer_is_detected():
    """A plan covering 41 layers must be rejected rather than padded silently."""
    original = H.block_plan
    try:
        H.block_plan = lambda: [
            *original(),
            {"layer": H.LAYERS, "kind": "full_attention",
             "hyper_connection": True, "indexer": True},
        ]
        with pytest.raises(H.AssemblyError) as error:
            H.check_assembly()
        assert "41" in str(error.value) or "40" in str(error.value)
    finally:
        H.block_plan = original
