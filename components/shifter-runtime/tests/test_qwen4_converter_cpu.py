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
    vocab = 32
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
                "mrope_section": [8, 12, 12],
            },
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 64,
            "linear_num_value_heads": 2,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "intermediate_size": shared_ir,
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
    for kind in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        (root / kind).write_text("{}" if kind.endswith(".json") else "x")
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
    from artifact_resume import read_manifest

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
