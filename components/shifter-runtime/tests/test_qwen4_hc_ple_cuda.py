"""CUDA unit tests for Qwen4 HC ops, H=2048 PLE ops, and non-residual BF16 P2P sum."""

import importlib.util
import math
import subprocess
import sysconfig
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA device unavailable", allow_module_level=True)


def _u16_to_bf16(arr, shape) -> torch.Tensor:
    return torch.from_numpy(arr).view(torch.bfloat16).reshape(shape)


def _bf16_to_u16(t: torch.Tensor):
    return t.contiguous().to(torch.bfloat16).view(torch.uint16).cpu().numpy()


@pytest.fixture(scope="module")
def probe(tmp_path_factory, native_lib_dir):
    root = Path(__file__).resolve().parents[1]
    out_dir = tmp_path_factory.mktemp("qwen4_hc_ple_probe")
    output = out_dir / ("_qwen4_hc_ple_probe" + sysconfig.get_config_var("EXT_SUFFIX"))
    includes = subprocess.check_output(
        ["/home/annacomnena/miniconda3/bin/python3", "-m", "pybind11", "--includes"],
        text=True,
    ).split()
    cmd = [
        "c++",
        "-O3",
        "-shared",
        "-fPIC",
        "-std=c++20",
        *includes,
        f"-I{root / 'src'}",
        "-I/usr/local/cuda/include",
        str(root / "tests/native/qwen4_hc_ple_probe.cpp"),
        f"-L{native_lib_dir}",
        f"-Wl,-rpath,{native_lib_dir}",
        "-lshifter_native_ops",
        "-lshifter_native_core",
        "-lshifter_native_cpu",
        "-L/usr/local/cuda/lib64",
        "-lcudart",
        "-o",
        str(output),
    ]
    subprocess.check_call(cmd)
    spec = importlib.util.spec_from_file_location("_qwen4_hc_ple_probe", output)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    return float(torch.linalg.norm(af - bf) / (torch.linalg.norm(bf) + 1e-8))


@pytest.mark.parametrize("tokens", [1, 7, 33, 129])
def test_qwen4_hc_expand_step_matches_reference(probe, tokens: int):
    torch.manual_seed(1234 + tokens)
    hidden, streams, rank, eps = 2048, 4, 256, 1e-6
    wide = hidden * streams

    emb = (torch.randn(tokens, hidden) * 0.5).to(torch.bfloat16)
    expanded = _u16_to_bf16(
        probe.run_hc_expand(_bf16_to_u16(emb), hidden, streams, tokens), (tokens, wide)
    )
    expected_expand = emb.unsqueeze(1).expand(tokens, streams, hidden).reshape(tokens, wide)
    assert torch.equal(expanded, expected_expand)

    residual = (torch.randn(tokens, wide) * 0.5).to(torch.bfloat16)
    norm_w = (torch.randn(wide) * 0.05).to(torch.bfloat16)
    down_w = (torch.randn(rank, wide) * 0.02).to(torch.bfloat16)
    up_w = (torch.randn(wide, rank) * 0.02).to(torch.bfloat16)
    inject_w = (torch.randn(streams, wide) * 0.02).to(torch.bfloat16)
    block_out = (torch.randn(tokens, hidden) * 0.3).to(torch.bfloat16)

    mixed_u16, inj_f32, updated_u16 = probe.run_hc_step(
        _bf16_to_u16(residual),
        _bf16_to_u16(norm_w),
        _bf16_to_u16(down_w),
        _bf16_to_u16(up_w),
        _bf16_to_u16(inject_w),
        _bf16_to_u16(block_out),
        hidden,
        streams,
        rank,
        tokens,
        eps,
    )

    # PyTorch FP32 reference matching Qwen4MoeTextGatedResidual.
    rf = residual.float().view(tokens, streams, hidden)
    inv_rms = torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = rf * inv_rms * (1.0 + norm_w.float().view(1, streams, hidden))
    normed_flat = normed.reshape(tokens, wide)
    down = normed_flat @ down_w.float().t()
    lowrank = torch.nn.functional.silu(down / streams)
    gates = lowrank @ up_w.float().t()
    w = torch.sigmoid(gates).view(tokens, streams, hidden)
    ref_mixed = (w * normed).mean(dim=1)
    ref_inj = 2.0 * torch.sigmoid((normed_flat @ inject_w.float().t()) / streams)
    ref_updated = residual.float() + (ref_inj.unsqueeze(-1) * block_out.float().unsqueeze(1)).reshape(tokens, wide)

    mixed = _u16_to_bf16(mixed_u16, (tokens, hidden))
    inj = torch.from_numpy(inj_f32).reshape(tokens, streams)
    updated = _u16_to_bf16(updated_u16, (tokens, wide))

    assert _rel_l2(mixed, ref_mixed) < 0.015
    assert _rel_l2(inj, ref_inj) < 0.01
    assert _rel_l2(updated, ref_updated) < 0.015


def test_ple_2048_matches_reference_and_chunk_exact(probe):
    torch.manual_seed(42)
    embed_dim, hidden, streams, tokens, split, eps = 2048, 2048, 4, 21, 7, 1e-6
    wide = hidden * streams

    emb = (torch.randn(tokens, embed_dim) * 0.4).to(torch.bfloat16)
    key_proj = (torch.randn(wide, embed_dim) * 0.02).to(torch.bfloat16)
    val_proj = (torch.randn(hidden, embed_dim) * 0.02).to(torch.bfloat16)
    residual = (torch.randn(tokens, wide) * 0.4).to(torch.bfloat16)
    norm_key = (torch.randn(wide) * 0.05).to(torch.bfloat16)
    norm_query = (torch.randn(wide) * 0.05).to(torch.bfloat16)
    norm_conv = (torch.randn(wide) * 0.05).to(torch.bfloat16)
    conv_kernel = (torch.randn(wide, 4) * 0.1).to(torch.bfloat16)

    full_u16, chunked_u16 = probe.run_ple_2048_sequence(
        _bf16_to_u16(emb),
        _bf16_to_u16(key_proj),
        _bf16_to_u16(val_proj),
        _bf16_to_u16(residual),
        _bf16_to_u16(norm_key),
        _bf16_to_u16(norm_query),
        _bf16_to_u16(norm_conv),
        _bf16_to_u16(conv_kernel.t()),
        eps,
        embed_dim,
        hidden,
        streams,
        tokens,
        split,
    )

    full = _u16_to_bf16(full_u16, (tokens, wide))
    chunked = _u16_to_bf16(chunked_u16, (tokens, wide))
    assert torch.equal(full, chunked), f"max|d|={(full.float() - chunked.float()).abs().max()}"

    def group_rmsnorm(x, weight):
        xf = x.float().view(tokens, streams, hidden)
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (xf * inv * (1.0 + weight.float().view(1, streams, hidden))).reshape(tokens, wide)

    key_n = group_rmsnorm(emb.float() @ key_proj.float().t(), norm_key).view(tokens, streams, hidden)
    query_n = group_rmsnorm(residual, norm_query).view(tokens, streams, hidden)
    val = emb.float() @ val_proj.float().t()
    gate_raw = (key_n * query_n).sum(dim=-1, keepdim=True) / math.sqrt(hidden)
    gate = torch.sqrt(gate_raw.abs().clamp_min(1e-6)) * gate_raw.sign()
    gated = (torch.sigmoid(gate) * val.unsqueeze(1)).reshape(tokens, wide)
    normed = group_rmsnorm(gated, norm_conv)
    padded = torch.nn.functional.pad(normed.t().unsqueeze(0), (9, 0))
    conv_out = torch.nn.functional.conv1d(
        padded, conv_kernel.float().unsqueeze(1), dilation=3, groups=wide
    )[0].t()
    ref = residual.float() + gated + torch.nn.functional.silu(conv_out)
    assert _rel_l2(full, ref) < 0.015


def test_p2p_sum_contribution_bf16_dual_gpu(probe):
    if torch.cuda.device_count() < 2:
        pytest.skip("Need 2 GPUs")
    torch.manual_seed(99)
    hidden, tokens = 2048, 17
    a = (torch.randn(tokens, hidden) * 0.5).to(torch.bfloat16)
    b = (torch.randn(tokens, hidden) * 0.5).to(torch.bfloat16)
    out0_u16, out1_u16 = probe.run_p2p_sum_bf16(_bf16_to_u16(a), _bf16_to_u16(b), hidden, tokens)
    o0 = _u16_to_bf16(out0_u16, (tokens, hidden))
    o1 = _u16_to_bf16(out1_u16, (tokens, hidden))
    expected = (a.float() + b.float()).to(torch.bfloat16)
    assert torch.equal(o0, expected)
    assert torch.equal(o1, expected)
