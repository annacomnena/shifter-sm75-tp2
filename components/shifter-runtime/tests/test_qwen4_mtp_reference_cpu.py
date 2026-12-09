"""Qwen4 MTP reference and proposed draft/verify path, CPU only."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[3]
for _entry in (_REPO / "tools" / "quantization",):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

mtp_ref = pytest.importorskip("qwen4_mtp_ref")
M = mtp_ref

MODEL = _REPO / "models" / "Qwen4-35B-A3B-FP8"
HAS_CHECKPOINT = (MODEL / "model.safetensors.index.json").is_file()
needs_checkpoint = pytest.mark.skipif(
    not HAS_CHECKPOINT, reason="Qwen4 checkpoint not present"
)
needs_torch = pytest.mark.skipif(
    pytest.importorskip("importlib").util.find_spec("torch") is None,
    reason="torch not installed",
)


def text_config() -> dict:
    return json.loads((MODEL / "config.json").read_text())["text_config"]


def small_stem_weights(seed: int = 0) -> M.MtpStemWeights:
    rng = np.random.default_rng(seed)
    return M.MtpStemWeights(
        embedding_norm=rng.standard_normal(M.HIDDEN) * 0.02,
        hidden_norm=rng.standard_normal(M.HC_CONCAT) * 0.02,
        e_proj=rng.standard_normal((M.HIDDEN, M.HIDDEN)) * 0.02,
        h_proj=rng.standard_normal((M.HIDDEN, M.HIDDEN)) * 0.02,
        top_norm=rng.standard_normal(M.HC_CONCAT) * 0.02,
        top_down=rng.standard_normal((M.HC_LOWRANK, M.HC_CONCAT)) * 0.02,
        top_up=rng.standard_normal((M.HC_CONCAT, M.HC_LOWRANK)) * 0.02,
    )


def checkpoint_tensor_map() -> dict:
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    names = (
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
        "mtp.hyper_connection_mixer.hc_norm.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    )
    return {name: index[name] for name in names}


def checkpoint_stem_weights() -> M.MtpStemWeights:
    from safetensors import safe_open

    weight_map = checkpoint_tensor_map()
    handles: dict[str, object] = {}
    values: dict[str, np.ndarray] = {}
    try:
        for name, shard in weight_map.items():
            if shard not in handles:
                handles[shard] = safe_open(MODEL / shard, framework="pt", device="cpu")
            values[name] = (
                handles[shard].get_tensor(name).detach().double().numpy()
            )
    finally:
        for handle in handles.values():
            handle.__exit__(None, None, None)
    return M.MtpStemWeights(
        embedding_norm=values["mtp.pre_fc_norm_embedding.weight"],
        hidden_norm=values["mtp.pre_fc_norm_hidden.weight"],
        e_proj=values["mtp.fc_embedding.weight"],
        h_proj=values["mtp.fc_hidden.weight"],
        top_norm=values["mtp.hyper_connection_mixer.hc_norm.weight"],
        top_down=values["mtp.hyper_connection_mixer.input_mix_weight_down.weight"],
        top_up=values["mtp.hyper_connection_mixer.input_mix_weight_up.weight"],
    )


def reference_config():
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    text = text_config()
    return Qwen4MoeTextConfig(
        hidden_size=text["hidden_size"],
        hc_count=text["hc_count"],
        hc_lowrank=text["hc_lowrank"],
        rms_norm_eps=text["rms_norm_eps"],
        num_hidden_layers=text["num_hidden_layers"],
        layer_types=text["layer_types"],
        ple_layer_ids=[],
        num_experts=text["num_experts"],
        num_experts_per_tok=text["num_experts_per_tok"],
        moe_intermediate_size=text["moe_intermediate_size"],
        shared_expert_intermediate_size=text["shared_expert_intermediate_size"],
        vocab_size=text["vocab_size"],
        num_attention_heads=text["num_attention_heads"],
        num_key_value_heads=text["num_key_value_heads"],
        head_dim=text["head_dim"],
        linear_num_value_heads=text["linear_num_value_heads"],
        linear_num_key_heads=text["linear_num_key_heads"],
        linear_key_head_dim=text["linear_key_head_dim"],
        linear_value_head_dim=text["linear_value_head_dim"],
        linear_conv_kernel_dim=text["linear_conv_kernel_dim"],
        partial_rotary_factor=text["partial_rotary_factor"],
        rope_parameters=text["rope_parameters"],
    )


def synthetic_block(hidden: np.ndarray, layer_idx: int) -> np.ndarray:
    x = hidden.reshape(-1, M.HC_COUNT, M.HIDDEN)
    return (
        np.roll(x, layer_idx + 1, axis=1) * 0.75
        + x * 0.25
        + 0.125 * np.tanh(x)
    ).reshape(hidden.shape)


def test_config_pins_the_one_physical_mtp_block():
    text = text_config()
    assert text["hidden_size"] == M.HIDDEN == 2048
    assert text["hc_count"] == M.HC_COUNT == 4
    assert text["hc_lowrank"] == M.HC_LOWRANK == 256
    assert text["hc_count"] * text["hidden_size"] == M.HC_CONCAT == 8192
    assert text["mtp_num_hidden_layers"] == 1
    assert text["mtp"]["layer_types"] == ["full_attention"]
    assert text["mtp_use_dedicated_embeddings"] is False


def test_stem_rejects_the_ordinary_target_hidden_width():
    weights = small_stem_weights()
    embeddings = np.zeros((2, M.HIDDEN))
    with pytest.raises(M.MtpReferenceError, match="8192"):
        M.layer_forward(
            embeddings,
            np.zeros((2, M.HIDDEN)),
            stem_weights=weights,
            decoder_block=synthetic_block,
            layer_idx=0,
        )


def test_embedding_is_broadcast_after_the_hidden_projection():
    weights = small_stem_weights(1)
    embeddings = np.random.default_rng(2).standard_normal((3, M.HIDDEN))
    previous = np.random.default_rng(3).standard_normal((3, M.HC_CONCAT))
    captured = []

    def inspect(hidden: np.ndarray, layer_idx: int) -> np.ndarray:
        captured.append(hidden.copy())
        return hidden

    output = M.layer_forward(
        embeddings,
        previous,
        stem_weights=weights,
        decoder_block=inspect,
        layer_idx=0,
    )
    assert len(captured) == 1
    normalized = M.rms_norm(
        previous, weights.hidden_norm, group_size=M.HIDDEN
    ).reshape(-1, M.HC_COUNT, M.HIDDEN)
    projected = M.linear(
        M.rms_norm(embeddings, weights.embedding_norm), weights.e_proj
    )
    expected = M.linear(normalized, weights.h_proj) + projected[:, None, :]
    assert np.max(np.abs(captured[0] - expected.reshape(expected.shape[0], -1))) < 1e-12
    assert output.proposal_hidden.shape == (3, M.HIDDEN)
    assert output.next_conditioning.shape == (3, M.HC_CONCAT)


def test_draft_depth_reuses_one_block_and_carries_conditioning():
    weights = small_stem_weights(4)
    embeddings = np.random.default_rng(5).standard_normal((5, M.HIDDEN))
    conditioning = np.random.default_rng(6).standard_normal((5, M.HC_CONCAT))
    lm_head = np.random.default_rng(7).standard_normal((13, M.HIDDEN))
    token_embeddings = np.random.default_rng(10).standard_normal((13, M.HIDDEN))
    token_embeddings[np.arange(5)] = embeddings
    calls = []

    def block(hidden: np.ndarray, layer_idx: int) -> np.ndarray:
        calls.append((block, layer_idx, hidden.shape))
        return synthetic_block(hidden, layer_idx)

    result = M.draft(
        embeddings,
        conditioning,
        np.arange(5),
        stem_weights=weights,
        decoder_block=block,
        embed_token=lambda token: token_embeddings[token],
        lm_head=lm_head,
        depth=3,
    )
    assert [call[1] for call in calls] == [0, 1, 2]
    assert all(call[0] is block for call in calls)
    assert all(call[2] == (5, M.HC_CONCAT) for call in calls)
    assert result.logits.shape == (3, 13)
    assert len(result.tokens) == 3
    assert all(np.isfinite(result.logits).ravel())


def test_draft_embeds_each_new_token_for_the_next_step():
    weights = small_stem_weights(11)
    conditioning = np.random.default_rng(12).standard_normal((3, M.HC_CONCAT))
    lm_head = np.random.default_rng(13).standard_normal((7, M.HIDDEN))
    token_embeddings = np.random.default_rng(14).standard_normal((7, M.HIDDEN))
    input_ids = np.asarray([1, 2, 3], dtype=np.int64)
    embeddings = token_embeddings[input_ids]
    windows = []
    lookups = []
    sampled_tokens = [6, 5, 4]

    def block(hidden: np.ndarray, layer_idx: int) -> np.ndarray:
        windows.append(hidden.copy())
        return hidden

    def sample(scores: np.ndarray) -> int:
        del scores
        return sampled_tokens[len(windows) - 1]

    def embed_token(token: int) -> np.ndarray:
        lookups.append(token)
        return token_embeddings[token]

    result = M.draft(
        embeddings,
        conditioning,
        input_ids,
        stem_weights=weights,
        decoder_block=block,
        embed_token=embed_token,
        lm_head=lm_head,
        depth=3,
        sample=sample,
    )

    assert result.tokens == sampled_tokens
    assert lookups == sampled_tokens[:-1]
    assert len(windows) == 3
    for step in range(3):
        previous = conditioning if step == 0 else windows[step - 1]
        next_token = input_ids[-1] if step == 0 else result.tokens[step - 1]
        expected_embedding = token_embeddings[next_token]
        expected_streams = M.linear(
            M.rms_norm(
                previous[-1], weights.hidden_norm, group_size=M.HIDDEN
            ).reshape(M.HC_COUNT, M.HIDDEN),
            weights.h_proj,
        )
        expected_contribution = M.linear(
            M.rms_norm(expected_embedding, weights.embedding_norm), weights.e_proj
        )
        expected = (expected_streams + expected_contribution).reshape(-1)
        assert np.allclose(windows[step][-1], expected)


def test_draft_rejects_a_new_token_embedding_with_the_wrong_width():
    with pytest.raises(M.MtpReferenceError, match="expected \\(2048,\\)"):
        M.draft(
            np.zeros((1, M.HIDDEN)),
            np.zeros((1, M.HC_CONCAT)),
            np.zeros(1, dtype=np.int64),
            stem_weights=small_stem_weights(15),
            decoder_block=lambda hidden, layer_idx: hidden,
            embed_token=lambda token: np.zeros(M.HIDDEN - 1),
            lm_head=np.zeros((4, M.HIDDEN)),
            depth=2,
        )


def test_zero_depth_does_not_invoke_the_block():
    calls = []

    def block(hidden: np.ndarray, layer_idx: int) -> np.ndarray:
        calls.append(layer_idx)
        return hidden

    result = M.draft(
        np.zeros((1, M.HIDDEN)),
        np.zeros((1, M.HC_CONCAT)),
        np.zeros(1, dtype=np.int64),
        stem_weights=small_stem_weights(),
        decoder_block=block,
        embed_token=lambda token: np.zeros(M.HIDDEN),
        lm_head=np.zeros((4, M.HIDDEN)),
        depth=0,
    )
    assert calls == []
    assert result.tokens == []
    assert result.logits.shape == (0, 4)


def test_cache_offsets_are_depth_plus_one_and_independent_of_facades():
    assert M.mtp_query_offsets((0, 1, 2, 3, 4)) == (
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 5)
    )
    assert M.mtp_query_offsets((0, 1, 2), past_length=7) == (
        (0, 8), (1, 9), (2, 10)
    )
    assert M.mtp_mask_offsets((0, 1, 2, 3, 4)) == (
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 5)
    )


@needs_torch
def test_cache_offsets_match_transformers_mtp_cache():
    from transformers.cache_utils import MtpCache

    cache = MtpCache()
    assert [
        cache.get_query_offset(depth) for depth in range(5)
    ] == [offset for _, offset in M.mtp_query_offsets(range(5))]
    for depth in range(5):
        _, mask_offset = cache.get_mask_sizes(2, depth)
        assert mask_offset == dict(M.mtp_mask_offsets(range(5)))[depth]


@needs_torch
@needs_checkpoint
def test_real_checkpoint_stem_and_top_mixer_match_mtp_layer_hc():
    import torch
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextGatedResidual,
        Qwen4MoeTextRMSNorm,
    )

    class DeterministicBlock(torch.nn.Module):
        def forward(self, hidden_states, **kwargs):
            streams = hidden_states.unflatten(-1, (M.HC_COUNT, M.HIDDEN))
            return (
                torch.roll(streams, 1, dims=-2) * 0.75
                + streams * 0.25
                + 0.125 * torch.tanh(streams)
            ).flatten(-2)

    config = reference_config()
    weights = checkpoint_stem_weights()
    reference = torch.nn.Module()
    reference.enorm = Qwen4MoeTextRMSNorm(M.HIDDEN, eps=config.rms_norm_eps)
    reference.hnorm = Qwen4MoeTextRMSNorm(
        M.HC_CONCAT, group_size=M.HIDDEN, eps=config.rms_norm_eps
    )
    reference.e_proj = torch.nn.Linear(M.HIDDEN, M.HIDDEN, bias=False)
    reference.h_proj = torch.nn.Linear(M.HIDDEN, M.HIDDEN, bias=False)
    with torch.no_grad():
        reference.enorm.weight.copy_(torch.as_tensor(weights.embedding_norm))
        reference.hnorm.weight.copy_(torch.as_tensor(weights.hidden_norm))
        reference.e_proj.weight.copy_(torch.as_tensor(weights.e_proj))
        reference.h_proj.weight.copy_(torch.as_tensor(weights.h_proj))

    top = Qwen4MoeTextGatedResidual(config, use_combine=False)
    with torch.no_grad():
        top.hc_norm.weight.copy_(torch.as_tensor(weights.top_norm))
        top.input_mix_weight_down.weight.copy_(torch.as_tensor(weights.top_down))
        top.input_mix_weight_up.weight.copy_(torch.as_tensor(weights.top_up))

    rng = np.random.default_rng(8)
    embeddings = torch.as_tensor(rng.standard_normal((3, M.HIDDEN)), dtype=torch.float32)
    previous = torch.as_tensor(rng.standard_normal((3, M.HC_CONCAT)), dtype=torch.float32)
    block = DeterministicBlock()
    with torch.no_grad():
        projected = reference.e_proj(reference.enorm(embeddings))
        hidden = reference.hnorm(previous)
        hidden = hidden.unflatten(-1, (M.HC_COUNT, M.HIDDEN))
        hidden = (reference.h_proj(hidden) + projected.unsqueeze(-2)).flatten(-2)
        hidden = block(hidden)
        expected = top(hidden).numpy()

    actual = M.layer_forward(
        embeddings.numpy(),
        previous.numpy(),
        stem_weights=weights,
        decoder_block=synthetic_block,
        layer_idx=0,
    )
    difference = np.abs(actual.proposal_hidden - expected)
    assert np.max(difference) < 1e-5
    assert np.max(difference) / np.max(np.abs(expected)) < 2e-6


@pytest.mark.parametrize(
    "proposals,selected,expected_tokens,expected_accepted",
    [
        ([2, 3, 4], [2, 3, 4, 5], [2, 3, 4, 5], 3),
        ([2, 3, 4], [2, 9, 4, 5], [2, 9], 1),
        ([2, 3, 4], [7, 3, 4, 5], [7], 0),
    ],
)
def test_greedy_verify_all_partial_and_zero_acceptance(
    proposals, selected, expected_tokens, expected_accepted
):
    logits = np.full((len(proposals) + 1, 12), -20.0, dtype=np.float32)
    for row, token in enumerate(selected):
        logits[row, token] = 20.0
    actual = M.greedy_verify(logits, proposals)
    assert actual == (expected_tokens, expected_accepted)
    assert M.official_greedy_verify(logits, proposals) == actual


@needs_torch
def test_greedy_verify_matches_transformers_selected_token_rule():
    import torch
    from transformers.generation.utils import _speculative_sampling

    rng = np.random.default_rng(9)
    for _ in range(50):
        depth = int(rng.integers(1, 5))
        proposals = rng.integers(0, 17, depth).tolist()
        selected = proposals.copy()
        accepted = depth
        if depth > 1:
            accepted = int(rng.integers(0, depth))
            selected[accepted] = (proposals[accepted] + 1) % 17
            accepted = accepted
        selected.append(int(rng.integers(0, 17)))
        logits = np.full((depth + 1, 17), -100.0, dtype=np.float32)
        for row, token in enumerate(selected):
            logits[row, token] = 100.0
        candidates = np.asarray([[0, *proposals]], dtype=np.int64)
        candidate_input = torch.as_tensor(candidates, dtype=torch.long)
        candidate_values = np.full((1, depth, 17), -100.0, dtype=np.float32)
        for row, token in enumerate(proposals):
            candidate_values[0, row, token] = 100.0
        candidate_logits = torch.as_tensor(candidate_values, dtype=torch.float32)
        target_logits = torch.as_tensor(logits[None], dtype=torch.float32)
        torch.manual_seed(0)
        valid, matches = _speculative_sampling(
            candidate_input,
            candidate_logits,
            depth,
            target_logits,
        )
        assert int(matches) == accepted
        selected = target_logits.argmax(dim=-1)
        expected = selected[:, : int(matches) + 1]
        assert torch.equal(valid, expected)


def test_reference_rejects_a_proposal_window_without_a_bonus_row():
    with pytest.raises(M.MtpReferenceError, match=r"draft_count \+ 1"):
        M.greedy_verify(np.zeros((3, 5)), [1, 2, 3])
