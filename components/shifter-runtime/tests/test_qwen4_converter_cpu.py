"""CPU-only end-to-end checks for the real Qwen4 conversion CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch
import numpy as np


_REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def synthetic_model(tmp_path_factory):
    return _write_checkpoint(tmp_path_factory.mktemp("qwen4-converter") / "model")
def _tensor(key: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    count = 1
    for value in shape:
        count *= value
    if dtype == torch.bfloat16:
        values = torch.arange(count, dtype=torch.float32) * 0.0001 + 0.01
        return values.reshape(shape).to(dtype)
    return torch.arange(count, dtype=dtype).reshape(shape)


def _write_checkpoint(root: Path) -> Path:
    from safetensors.torch import save_file

    if root.exists():
        return root
    root.mkdir(parents=True)
    h = 1024
    vocab = 256
    hc = 2
    hc_wide = hc * h
    hc_rank = 64
    experts = 2
    moe_ir = 512
    shared_ir = 512
    q_w = 16 * 64
    kv_w = 2 * 64
    nk, nv, dk, dv = 2, 2, 64, 64
    kw, vw = nk * dk, nv * dv
    indexer_rows = (4 + 1) * 64
    tensors: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": _tensor(
            "embed", (vocab, h), torch.bfloat16
        ),
        "lm_head.weight": _tensor("head", (vocab, h), torch.bfloat16),
        "model.language_model.hyper_connection_mixer.hc_norm.weight": _tensor(
            "hc", (hc_wide,), torch.bfloat16
        ),
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": _tensor(
            "hcd", (hc_rank, hc_wide), torch.bfloat16
        ),
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": _tensor(
            "hcu", (hc_wide, hc_rank), torch.bfloat16
        ),
    }
    for layer, layer_type in ((0, "full_attention"), (1, "linear_attention")):
        prefix = f"model.language_model.layers.{layer}."
        for kind in ("attn", "mlp"):
            for suffix, shape in (
                ("hc_norm", (hc_wide,)),
                ("input_mix_weight_down", (hc_rank, hc_wide)),
                ("input_mix_weight_up", (hc_wide, hc_rank)),
                ("block_inject_weight", (hc, hc_wide)),
            ):
                tensors[prefix + f"{kind}_hyper_connection.{suffix}.weight"] = _tensor(
                    "hc", shape, torch.bfloat16
                )
        if layer_type == "full_attention":
            tensors[prefix + "self_attn.q_proj.weight"] = _tensor(
                "q", (2 * q_w, h), torch.bfloat16
            )
            tensors[prefix + "self_attn.q_norm.weight"] = _tensor(
                "qn", (64,), torch.bfloat16
            )
            tensors[prefix + "self_attn.k_norm.weight"] = _tensor(
                "kn", (64,), torch.bfloat16
            )
            tensors[prefix + "self_attn.indexer.index_qk_proj.weight"] = _tensor(
                "index", (indexer_rows, h), torch.bfloat16
            )
            tensors[prefix + "self_attn.indexer.q_layernorm.weight"] = _tensor(
            "iq", (64,), torch.bfloat16
            )
            tensors[prefix + "self_attn.indexer.k_layernorm.weight"] = _tensor(
                "ik", (64,), torch.bfloat16
            )
        else:
            tensors[prefix + "linear_attn.in_proj_qkv.weight"] = _tensor(
                "gdk", (kw + kw + vw, h), torch.bfloat16
            )
            tensors[prefix + "linear_attn.A_log"] = _tensor(
                "alog", (nv,), torch.float32
            )
            tensors[prefix + "linear_attn.dt_bias"] = _tensor(
                "dt", (nv,), torch.float32
            )
            tensors[prefix + "linear_attn.conv1d.weight"] = _tensor(
                "conv", (kw + kw + vw, 1, 4), torch.bfloat16
            )
            tensors[prefix + "linear_attn.norm.weight"] = _tensor(
                "norm", (dv,), torch.bfloat16
            )
        tensors[prefix + "self_attn.k_proj.weight"] = _tensor(
            "k", (kv_w, h), torch.bfloat16
        )
        tensors[prefix + "self_attn.v_proj.weight"] = _tensor(
            "v", (kv_w, h), torch.bfloat16
        )
        tensors[prefix + "self_attn.o_proj.weight"] = _tensor(
            "o", (h, q_w), torch.bfloat16
        )
        if layer == 1:
            for suffix, shape in (
                ("self_attn.q_proj", (2 * q_w, h)),
                ("self_attn.q_norm", (64,)),
                ("self_attn.k_norm", (64,)),
                ("self_attn.indexer.index_qk_proj", (indexer_rows, h)),
                ("self_attn.indexer.q_layernorm", (64,)),
                ("self_attn.indexer.k_layernorm", (64,)),
            ):
                tensors.pop(prefix + suffix + ".weight", None)
        if layer_type == "full_attention":
            for suffix in (
                "linear_attn.in_proj_qkv",
                "linear_attn.A_log",
                "linear_attn.dt_bias",
                "linear_attn.conv1d",
                "linear_attn.norm",
            ):
                tensors.pop(prefix + suffix + ".weight", None)
        for name, shape in (
            ("self_attn.k_proj", (kv_w, h)),
            ("self_attn.v_proj", (kv_w, h)),
            ("self_attn.o_proj", (h, q_w)),
            ("linear_attn.in_proj_qkv", (kw + kw + vw, h)),
            ("linear_attn.in_proj_z", (vw, h)),
            ("linear_attn.in_proj_a", (nv, h)),
            ("linear_attn.in_proj_b", (nv, h)),
            ("linear_attn.out_proj", (h, vw)),
        ):
            if layer_type != "full_attention" and name.startswith("self_attn"):
                tensors.pop(prefix + name + ".weight", None)
            if layer_type == "linear_attention" and name.startswith("linear_attn.") and name not in {
                "linear_attn.in_proj_qkv",
            }:
                tensors[prefix + name + ".weight"] = _tensor(
                    "gdn", shape, torch.bfloat16
                )
        tensors[prefix + "mlp.gate.weight"] = _tensor(
            "router", (experts, h), torch.bfloat16
        )
        tensors[prefix + "mlp.shared_expert_gate.weight"] = _tensor(
            "shared_gate", (1, h), torch.bfloat16
        )
        for suffix, in_shape, out_shape in (
            ("gate_proj", moe_ir, h),
            ("up_proj", moe_ir, h),
            ("down_proj", h, moe_ir),
        ):
            for expert in range(experts):
                tensors[
                    prefix + f"mlp.experts.{expert}.{suffix}.weight"
                ] = _tensor(
                    "expert", (in_shape, out_shape), torch.bfloat16
                )
        tensors[prefix + "mlp.shared_expert.gate_proj.weight"] = _tensor(
            "share", (shared_ir, h), torch.bfloat16
        )
        tensors[prefix + "mlp.shared_expert.up_proj.weight"] = _tensor(
            "share", (shared_ir, h), torch.bfloat16
        )
        tensors[prefix + "mlp.shared_expert.down_proj.weight"] = _tensor(
            "share", (h, shared_ir), torch.bfloat16
        )
    save_file(tensors, root / "model.safetensors")
    (root / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    key: "model.safetensors"
                    for key in tensors
                }
            }
        )
    )
    config = {
        "architectures": ["Qwen4MoeForCausalLM"],
        "model_type": "qwen4_moe",
        "text_config": {
            "hidden_size": h,
            "vocab_size": vocab,
            "num_hidden_layers": 2,
            "max_position_embeddings": 64,
            "tie_word_embeddings": False,
            "rms_norm_eps": 1e-6,
            "layer_types": ["full_attention", "linear_attention"],
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "rope_parameters": {
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [3, 3, 2],
            },
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 64,
            "linear_num_value_heads": 2,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "num_experts": experts,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": moe_ir,
            "shared_expert_intermediate_size": shared_ir,
            "hc_count": hc,
            "hc_lowrank": hc_rank,
            "ple_layer_ids": [],
            "ple_embed_dim": 64,
            "ple_conv_kernel_size": 3,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "eos_token_id": 1,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 64,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
        },
    }
    (root / "config.json").write_text(json.dumps(config))
    visible_bytes = [*range(33, 127), *range(161, 173), *range(174, 256)]
    byte_symbols = [*visible_bytes, *range(256, 512 - len(visible_bytes))]
    tokenizer = {
        "model": {"type": "BPE", "vocab": {chr(code): i for i, code in enumerate(byte_symbols)}, "merges": []},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "behavior": "Isolated", "pattern": {"Regex":
             r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"}},
            {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
        ]},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [],
    }
    (root / "tokenizer.json").write_text(json.dumps(tokenizer))
    (root / "tokenizer_config.json").write_text('{"added_tokens_decoder": {}}')
    (root / "chat_template.jinja").write_text("x")
    (root / "generation_config.json").write_text('{"eos_token_id": 1}')
    return root


def _command(model: Path, output: Path, staging: Path, *, iterations: int = 0) -> list[str]:
    return [
        sys.executable,
        "-c",
        (
            "import runpy,sys; import torch; "
            "bad=lambda *a,**k: (_ for _ in ()).throw(AssertionError('CUDA called')); "
            "[setattr(torch.cuda,n,bad) for n in ('is_available','device_count')]; "
            "sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')"
        ),
        str(_REPO / "tools/quantization/qwen4_convert.py"),
        "--model",
        str(model),
        "--output",
        str(output),
        "--device",
        "cpu",
        "--workers",
        "1",
        "--iterations",
        str(iterations),
        "--staging-dir",
        str(staging),
    ]


def _run(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": os.path.join(str(_REPO), "tools", "quantization"),
        },
    )


def _interrupt(
    model: Path,
    output: Path,
    staging: Path,
    after: int | None = None,
    *,
    expert_banks: int | None = None,
) -> subprocess.CompletedProcess:
    extra = []
    if after is not None:
        extra.extend(["--interrupt-after-objects", str(after)])
    if expert_banks is not None:
        extra.extend(["--interrupt-after-expert-banks", str(expert_banks)])
    return _run(
        _command(model, output, staging)
        + extra
    )


def test_temporary_disk_checks_shared_filesystem_total():
    from artifact_resume import ResumeError
    from qwen4_convert import _check_temporary_disk

    kwargs = {
        "remaining_staging": 60,
        "writer_required": 70,
    }
    _check_temporary_disk(
        output_free=130,
        staging_free=130,
        same_filesystem=True,
        **kwargs,
    )
    for output_free, staging_free in ((129, 200), (200, 129)):
        with pytest.raises(ResumeError, match="shared filesystem"):
            _check_temporary_disk(
                output_free=output_free,
                staging_free=staging_free,
                same_filesystem=True,
                **kwargs,
            )


def test_temporary_disk_checks_separate_filesystems_independently():
    from artifact_resume import ResumeError
    from qwen4_convert import _check_temporary_disk

    kwargs = {
        "remaining_staging": 60,
        "writer_required": 70,
        "same_filesystem": False,
    }
    _check_temporary_disk(
        output_free=70,
        staging_free=60,
        **kwargs,
    )
    with pytest.raises(ResumeError, match="output filesystem"):
        _check_temporary_disk(
            output_free=69,
            staging_free=60,
            **kwargs,
        )
    with pytest.raises(ResumeError, match="staging filesystem"):
        _check_temporary_disk(
            output_free=70,
            staging_free=59,
            **kwargs,
        )


def test_converter_rejects_workers_other_than_one(tmp_path: Path):
    from qwen4_convert import convert_checkpoint

    with pytest.raises(ValueError, match="exactly one worker"):
        convert_checkpoint(
            tmp_path / "model",
            tmp_path / "qwen4.shiftr",
            workers=2,
        )


def test_qwen4_converter_cli_cpu_only_and_indexer(tmp_path: Path, synthetic_model: Path):
    pytest.importorskip("safetensors")
    pytest.importorskip("shifter_quant")
    model = tmp_path / "model"
    shutil.copytree(synthetic_model, model)
    output = tmp_path / "qwen4.shiftr"
    staging = tmp_path / "staging"
    command = _command(model, output, staging)
    result = _run(command)
    assert result.returncode == 0, result.stderr
    assert output.exists()
    assert not output.with_name(output.name + ".resume.json").exists()
    from artifact_resume import read_back, read_manifest
    from safetensors.torch import load_file

    manifest = read_manifest(output)
    indexer = [
        item for item in manifest["objects"]
        if "indexer.index_qk_proj" in item["id"]
    ]
    assert len(indexer) == 1
    assert indexer[0]["shape"] == [320, 1024]
    assert set(manifest["bindings"]) & {
        "text/layers/0/attention/query",
        "text/layers/0/attention/indexer/index_qk_proj",
    } == {
        "text/layers/0/attention/query",
        "text/layers/0/attention/indexer/index_qk_proj",
    }
    tensors = load_file(model / "model.safetensors")
    layer0 = "model.language_model.layers.0."
    layer1 = "model.language_model.layers.1."

    q_proj = tensors[layer0 + "self_attn.q_proj.weight"]
    q_width = 16 * 64
    row_order = np.arange(2 * q_width).reshape(-1, 2, 64)
    q_rows = torch.from_numpy(row_order[:, 0, :].ravel())
    gate_rows = torch.from_numpy(row_order[:, 1, :].ravel())
    expected_attention_body = torch.cat(
        (
            q_proj[q_rows],
            tensors[layer0 + "self_attn.k_proj.weight"],
            q_proj[gate_rows],
            tensors[layer0 + "self_attn.v_proj.weight"],
        ),
        dim=0,
    )
    expected_attention = (
        expected_attention_body.contiguous().view(torch.uint16).numpy().tobytes()
    )
    assert read_back(output, "text.layers.0.attn.qkv") == expected_attention

    expected_gdn = torch.cat(
        (
            tensors[layer1 + "linear_attn.in_proj_qkv.weight"],
            tensors[layer1 + "linear_attn.in_proj_z.weight"],
        ),
        dim=0,
    ).contiguous()
    assert (
        read_back(output, "text.layers.1.gdn.qkv")
        == expected_gdn.view(torch.uint16).numpy().tobytes()
    )
    expected_control = torch.cat(
        (
            tensors[layer1 + "linear_attn.in_proj_a.weight"],
            tensors[layer1 + "linear_attn.in_proj_b.weight"],
        ),
        dim=0,
    ).contiguous()
    assert (
        read_back(output, "text.layers.1.gdn.ab_control")
        == expected_control.view(torch.uint16).numpy().tobytes()
    )


def test_qwen4_converter_cli_resume_matches_baseline(tmp_path: Path, synthetic_model: Path):
    pytest.importorskip("safetensors")
    pytest.importorskip("shifter_quant")
    model = tmp_path / "model"
    shutil.copytree(synthetic_model, model)
    baseline = tmp_path / "baseline.shiftr"
    result = _run(_command(model, baseline, tmp_path / "baseline-staging"))
    assert result.returncode == 0, result.stderr

    interrupted = tmp_path / "resumed.shiftr"
    first = _interrupt(
        model,
        interrupted,
        tmp_path / "resume-staging",
        expert_banks=0,
    )
    assert first.returncode != 0, first.stderr
    assert not interrupted.exists()
    journal = interrupted.with_name(interrupted.name + ".resume.json")
    journal_record = json.loads(journal.read_text())
    for oid in (
        "text.layers.0.moe.experts.gate_up",
        "text.layers.0.moe.experts.down",
    ):
        assert journal_record["objects"][oid]["storage"] == "planes"
    resumed = _run(_command(model, interrupted, tmp_path / "resume-staging"))
    assert resumed.returncode == 0, resumed.stderr
    from artifact_resume import read_back, read_manifest

    baseline_manifest = read_manifest(baseline)
    resumed_manifest = read_manifest(interrupted)
    assert resumed_manifest == baseline_manifest
    for obj in baseline_manifest["objects"]:
        assert read_back(interrupted, obj["id"]) == read_back(baseline, obj["id"])


def test_resume_rejects_a_changed_source_tensor(tmp_path: Path, synthetic_model: Path):
    pytest.importorskip("safetensors")
    pytest.importorskip("shifter_quant")
    from artifact_resume import ResumeError
    from safetensors.torch import load_file, save_file

    model = tmp_path / "model"
    shutil.copytree(synthetic_model, model)
    output = tmp_path / "qwen4.shiftr"
    staging = tmp_path / "staging"
    first = _interrupt(model, output, staging, 2)
    assert first.returncode != 0, first.stderr
    assert output.with_name(output.name + ".resume.json").exists()

    tensors = load_file(model / "model.safetensors")
    tensors["lm_head.weight"] = tensors["lm_head.weight"].clone()
    tensors["lm_head.weight"][0, 0] = tensors["lm_head.weight"][0, 0].to(
        torch.float32
    ) + 0.1
    save_file(tensors, model / "model.safetensors")

    from qwen4_convert import convert_checkpoint

    with pytest.raises(ResumeError, match="settings changed"):
        convert_checkpoint(model, output, iterations=0, staging_dir=staging)
    assert output.with_name(output.name + ".resume.json").exists()
    assert Path(staging, output.name + ".staging.d").exists()


def test_resume_rejects_changed_codec_and_iterations(tmp_path: Path, synthetic_model: Path):
    pytest.importorskip("safetensors")
    pytest.importorskip("shifter_quant")
    from artifact_resume import ResumeError
    from qwen4_convert import convert_checkpoint

    model = tmp_path / "model"
    shutil.copytree(synthetic_model, model)
    output = tmp_path / "qwen4.shiftr"
    staging = tmp_path / "staging"
    first = _interrupt(model, output, staging, 2)
    assert first.returncode != 0, first.stderr

    with pytest.raises(ResumeError, match="settings changed"):
        convert_checkpoint(
            model,
            output,
            expert_dn_codec="sq4-g8-a1s1-v1",
            iterations=0,
            staging_dir=staging,
        )
    with pytest.raises(ResumeError, match="settings changed"):
        convert_checkpoint(model, output, iterations=1, staging_dir=staging)


def test_resume_rejects_damaged_staging_and_preserves_materials(
    tmp_path: Path, synthetic_model: Path
):
    pytest.importorskip("safetensors")
    pytest.importorskip("shifter_quant")
    from artifact_resume import ResumeError
    from qwen4_convert import convert_checkpoint

    model = tmp_path / "model"
    shutil.copytree(synthetic_model, model)
    output = tmp_path / "qwen4.shiftr"
    staging = tmp_path / "staging"
    first = _interrupt(model, output, staging, 2)
    assert first.returncode != 0, first.stderr

    journal = output.with_name(output.name + ".resume.json")
    staging_root = staging / (output.name + ".staging.d")
    completed = json.loads(journal.read_text())["objects"]
    assert completed
    object_id, record = next(iter(completed.items()))
    object_path = staging_root / "objects" / object_id
    payload = object_path / "00.bin"
    if payload.exists():
        payload.write_bytes(b"\0" * payload.stat().st_size)
    else:
        shutil.rmtree(object_path)

    with pytest.raises(ResumeError, match="missing or corrupt"):
        convert_checkpoint(model, output, iterations=0, staging_dir=staging)
    assert journal.exists()
    assert staging_root.exists()


def test_resume_rejects_switching_staging_directory(
    tmp_path: Path, synthetic_model: Path
):
    pytest.importorskip("safetensors")
    pytest.importorskip("shifter_quant")
    from artifact_resume import ResumeError
    from qwen4_convert import convert_checkpoint

    model = tmp_path / "model"
    shutil.copytree(synthetic_model, model)
    output = tmp_path / "qwen4.shiftr"
    staging = tmp_path / "staging"
    first = _interrupt(model, output, staging, 2)
    assert first.returncode != 0, first.stderr

    with pytest.raises(ResumeError, match="refusing to switch"):
        convert_checkpoint(
            model,
            output,
            iterations=0,
            staging_dir=tmp_path / "other-staging",
        )
    assert output.with_name(output.name + ".resume.json").exists()
    assert Path(staging, output.name + ".staging.d").exists()


def test_stale_source_does_not_create_the_requested_new_staging_dir(
    tmp_path: Path, synthetic_model: Path
):
    pytest.importorskip("safetensors")
    pytest.importorskip("shifter_quant")
    from artifact_resume import ResumeError
    from safetensors.torch import load_file, save_file
    from qwen4_convert import convert_checkpoint

    model = tmp_path / "model"
    shutil.copytree(synthetic_model, model)
    output = tmp_path / "qwen4.shiftr"
    staging = tmp_path / "staging"
    first = _interrupt(model, output, staging, 2)
    assert first.returncode != 0, first.stderr

    tensors = load_file(model / "model.safetensors")
    tensors["lm_head.weight"] = tensors["lm_head.weight"].clone()
    tensors["lm_head.weight"][0, 0] = tensors["lm_head.weight"][0, 0].to(
        torch.float32
    ) + 0.1
    save_file(tensors, model / "model.safetensors")

    new_staging = tmp_path / "must-not-be-created"
    with pytest.raises(ResumeError, match="settings changed"):
        convert_checkpoint(
            model,
            output,
            iterations=0,
            staging_dir=new_staging,
        )
    assert not new_staging.exists()
    assert output.with_name(output.name + ".resume.json").exists()


def test_qwen4_converter_include_mtp(tmp_path: Path, synthetic_model: Path):
    pytest.importorskip("safetensors")
    pytest.importorskip("shifter_quant")
    from safetensors.torch import load_file, save_file
    from shifter.weights.adapters.native_artifact.reader import Artifact
    from qwen4_convert import convert_checkpoint

    model = tmp_path / "model-mtp"
    shutil.copytree(synthetic_model, model)
    tensors = load_file(model / "model.safetensors")
    # Copy layer 0 (full_attention + HC + MoE) into mtp.layers.0 and add MTP stem/top-HC.
    for key, value in list(tensors.items()):
        if key.startswith("model.language_model.layers.0."):
            suffix = key[len("model.language_model.layers.0."):]
            tensors["mtp.layers.0." + suffix] = value.clone()
    h = tensors["lm_head.weight"].shape[1]
    hc_wide = tensors["model.language_model.hyper_connection_mixer.hc_norm.weight"].shape[0]
    hc_rank = tensors["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"].shape[0]
    tensors["mtp.pre_fc_norm_embedding.weight"] = _tensor("e", (h,), torch.bfloat16)
    tensors["mtp.pre_fc_norm_hidden.weight"] = _tensor("h", (hc_wide,), torch.bfloat16)
    tensors["mtp.fc_embedding.weight"] = _tensor("ep", (h, h), torch.bfloat16)
    tensors["mtp.fc_hidden.weight"] = _tensor("hp", (h, h), torch.bfloat16)
    tensors["mtp.hyper_connection_mixer.hc_norm.weight"] = _tensor("tn", (hc_wide,), torch.bfloat16)
    tensors["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = _tensor("td", (hc_rank, hc_wide), torch.bfloat16)
    tensors["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = _tensor("tu", (hc_wide, hc_rank), torch.bfloat16)
    save_file(tensors, model / "model.safetensors")
    (model / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "model.safetensors" for key in tensors}})
    )

    output = tmp_path / "qwen4-mtp.shiftr"
    convert_checkpoint(model, output, iterations=0, staging_dir=tmp_path / "staging", include_mtp=True)

    with Artifact(output) as artifact:
        assert "mtp" in artifact.directory.components
        mtp_comp = artifact.directory.components["mtp"]
        assert mtp_comp["config"]["architectures"] == ["Qwen4MoeMTP"]
        for param in (
            "mtp/embedding_norm",
            "mtp/hidden_norm",
            "mtp/e_proj",
            "mtp/h_proj",
            "mtp/hyper_connection/hc_norm",
            "mtp/hyper_connection/input_mix_weight_down",
            "mtp/hyper_connection/input_mix_weight_up",
            "mtp/layers/0/attn_hyper_connection/block_inject_weight",
            "mtp/layers/0/mlp_hyper_connection/block_inject_weight",
            "mtp/layers/0/attention/indexer/index_qk_proj",
            "mtp/layers/0/moe/router",
            "mtp/layers/0/moe/experts/0/gate",
        ):
            assert param in artifact.directory.bindings, f"missing {param}"
        head_inputs = {u["input"] for u in artifact.directory.uses if u["parameter"] == "text/output_head"}
        assert {"text/final_hidden", "mtp/final_hidden"} <= head_inputs
        expected_mtp_objects = {
            "mtp/embedding_norm": "mtp.embedding_norm",
            "mtp/hidden_norm": "mtp.hidden_norm",
            "mtp/e_proj": "mtp.e_proj",
            "mtp/h_proj": "mtp.h_proj",
            "mtp/hyper_connection/hc_norm": "mtp.hyper_connection.hc_norm",
            "mtp/hyper_connection/input_mix_weight_down": (
                "mtp.hyper_connection.input_mix_weight_down"
            ),
            "mtp/hyper_connection/input_mix_weight_up": (
                "mtp.hyper_connection.input_mix_weight_up"
            ),
        }
        for parameter, object_id in expected_mtp_objects.items():
            assert artifact.directory.bindings[parameter]["object"] == object_id
            shape = artifact.by_id[object_id].shape
            expected_shape = {
                "mtp/embedding_norm": (h,),
                "mtp/hidden_norm": (hc_wide,),
                "mtp/e_proj": (h, h),
                "mtp/h_proj": (h, h),
                "mtp/hyper_connection/hc_norm": (hc_wide,),
                "mtp/hyper_connection/input_mix_weight_down": (hc_rank, hc_wide),
                "mtp/hyper_connection/input_mix_weight_up": (hc_wide, hc_rank),
            }[parameter]
            assert shape == expected_shape

        assert artifact.directory.bindings["text/output_head"]["object"] == (
            "text.output_head"
        )
        assert not any(
            name.startswith("mtp.")
            and any(token in name for token in ("embed_tokens", "lm_head", "shared_head"))
            for name in artifact.by_id
        )
