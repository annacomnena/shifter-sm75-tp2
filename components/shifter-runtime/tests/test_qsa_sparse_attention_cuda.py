"""CUDA verification for sparse_softmax_attention against exact softmax & tail 2056."""

import importlib.util
import math
import subprocess
import sysconfig
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA device unavailable", allow_module_level=True)


def _bf16_to_u16(t: torch.Tensor) -> np.ndarray:
    return t.contiguous().to(torch.bfloat16).view(torch.uint16).cpu().numpy()


def _u16_to_bf16(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr)).view(torch.bfloat16)


def _exact_sparse_softmax_ref(
    q_bf16: torch.Tensor,
    k_cache_bf16: torch.Tensor,
    v_cache_bf16: torch.Tensor,
    selection: np.ndarray,
    scale: float,
) -> torch.Tensor:
    """Exact FP32 softmax over selected cache rows (matching BF16 K and FP16 V storage)."""
    batch, width, qh, dim = q_bf16.shape
    kvh = k_cache_bf16.shape[2]
    group = qh // kvh
    qf = q_bf16.float()
    kf = k_cache_bf16.float()
    # KV cache stores V in FP16 on SM75 BF16 cache path.
    vf = v_cache_bf16.to(torch.float16).float()
    out = torch.zeros_like(qf)
    for b in range(batch):
        for w in range(width):
            sel = selection[b, w]
            valid_pos = sel[sel >= 0]
            if len(valid_pos) == 0:
                continue
            pos_t = torch.from_numpy(valid_pos.astype(np.int64))
            ks = kf[b, pos_t]  # [N, kvh, D]
            vs = vf[b, pos_t]  # [N, kvh, D]
            for q_h in range(qh):
                kv_h = q_h // group
                logits = torch.matmul(ks[:, kv_h], qf[b, w, q_h]) * scale
                probs = torch.softmax(logits, dim=0)
                out[b, w, q_h] = torch.matmul(probs, vs[:, kv_h])
    return out.to(torch.bfloat16)


@pytest.fixture(scope="module")
def probe(tmp_path_factory, native_lib_dir):
    root = Path(__file__).resolve().parents[1]
    out_dir = tmp_path_factory.mktemp("qsa_sparse_attention_probe")
    output = out_dir / ("_qsa_sparse_attention_probe" + sysconfig.get_config_var("EXT_SUFFIX"))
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
        str(root / "tests/native/qsa_sparse_attention_probe.cpp"),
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
    spec = importlib.util.spec_from_file_location("_qsa_sparse_attention_probe", output)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("qh,kh", [(8, 1), (16, 2)])
def test_sparse_full_selection_matches_dense_and_ref(probe, qh, kh):
    torch.manual_seed(75)
    cap, width, batch = 128, 17, 1
    scale = 1.0 / math.sqrt(256.0)
    q = (torch.randn(batch, width, qh, 256) * 0.5).to(torch.bfloat16)
    k = (torch.randn(batch, width, kh, 256) * 0.5).to(torch.bfloat16)
    v = (torch.randn(batch, width, kh, 256) * 0.5).to(torch.bfloat16)
    sel = np.full((batch, width, width), -1, dtype=np.int32)
    for t in range(width):
        sel[0, t, : t + 1] = np.arange(t + 1, dtype=np.int32)

    c_sparse = probe.SparseKvCache(qh, kh, cap, batch)
    got_sparse = _u16_to_bf16(
        c_sparse.run_sparse(_bf16_to_u16(q), _bf16_to_u16(k), _bf16_to_u16(v), sel, 0, width, [width], scale)
    )
    ref = _exact_sparse_softmax_ref(q, k, v, sel, scale)
    max_diff = float((got_sparse.float() - ref.float()).abs().max().item())
    assert max_diff <= 0.02

    if qh == 16 and kh == 2:
        c_dense = probe.SparseKvCache(qh, kh, cap, batch)
        got_dense = _u16_to_bf16(
            c_dense.run_dense(_bf16_to_u16(q), _bf16_to_u16(k), _bf16_to_u16(v), 0, width, [width], scale)
        )
        assert float((got_sparse.float() - got_dense.float()).abs().max().item()) <= 0.02


@pytest.mark.parametrize("qh,kh", [(8, 1), (16, 2)])
def test_sparse_over_budget_2057_tail_2056_and_excluded_invariance(probe, qh, kh):
    """Verify exact sparse softmax over 2048 selected + tail 2056, ignoring excluded rows."""
    torch.manual_seed(2056)
    length = 2057
    cap = 2112
    scale = 1.0 / math.sqrt(256.0)

    k_all = (torch.randn(1, length, kh, 256) * 0.4).to(torch.bfloat16)
    v_all = (torch.randn(1, length, kh, 256) * 0.4).to(torch.bfloat16)
    q_prefill_dummy = (torch.randn(1, length - 1, qh, 256) * 0.4).to(torch.bfloat16)
    q_last = (torch.randn(1, 1, qh, 256) * 0.4).to(torch.bfloat16)

    cache = probe.SparseKvCache(qh, kh, cap, 1)
    # Populate positions 0..2055 (in chunk 2056) via sparse/write.
    dummy_sel = np.zeros((1, length - 1, 1), dtype=np.int32)
    cache.run_sparse(
        _bf16_to_u16(q_prefill_dummy),
        _bf16_to_u16(k_all[:, :-1]),
        _bf16_to_u16(v_all[:, :-1]),
        dummy_sel,
        0,
        length - 1,
        [length - 1],
        scale,
    )

    # Select positions 8..2055 (512 groups = 2048 budget) + tail 2056 + two -1 padding slots = 2051.
    sel = np.full((1, 1, 2051), -1, dtype=np.int32)
    sel[0, 0, :2048] = np.arange(8, 2056, dtype=np.int32)
    sel[0, 0, 2048] = 2056

    got_clean = _u16_to_bf16(
        cache.run_sparse(
            _bf16_to_u16(q_last),
            _bf16_to_u16(k_all[:, -1:]),
            _bf16_to_u16(v_all[:, -1:]),
            sel,
            2056,
            1,
            [1],
            scale,
        )
    )
    ref = _exact_sparse_softmax_ref(q_last, k_all, v_all, sel, scale)
    max_diff = float((got_clean.float() - ref.float()).abs().max().item())
    rel_l2 = float(torch.linalg.norm(got_clean.float() - ref.float()) / torch.linalg.norm(ref.float()))
    assert max_diff <= 0.015, f"max_diff={max_diff}"
    assert rel_l2 <= 0.005, f"rel_l2={rel_l2}"

    # Verify -1 padding never steals softmax probability mass (compare 2049 vs 2051 with -1s).
    sel_tight = sel[:, :, :2049].copy()
    got_tight = _u16_to_bf16(
        cache.run_sparse(
            _bf16_to_u16(q_last),
            _bf16_to_u16(k_all[:, -1:]),
            _bf16_to_u16(v_all[:, -1:]),
            sel_tight,
            2056,
            1,
            [1],
            scale,
        )
    )
    assert torch.equal(got_clean.view(torch.uint16), got_tight.view(torch.uint16))

    # Poison excluded positions 0..7 with BF16 NaN (0x7fc0) and confirm output is bit-identical.
    cache.poison_positions(0, list(range(8)), 0x7FC0)
    got_poisoned = _u16_to_bf16(
        cache.run_sparse(
            _bf16_to_u16(q_last),
            _bf16_to_u16(k_all[:, -1:]),
            _bf16_to_u16(v_all[:, -1:]),
            sel,
            2056,
            1,
            [1],
            scale,
        )
    )
    assert torch.equal(got_clean.view(torch.uint16), got_poisoned.view(torch.uint16))


def test_sparse_multibatch_mixed_validity(probe):
    torch.manual_seed(99)
    qh, kh, cap, batch, width = 8, 1, 128, 2, 3
    scale = 1.0 / math.sqrt(256.0)
    q = (torch.randn(batch, width, qh, 256) * 0.4).to(torch.bfloat16)
    k = (torch.randn(batch, width, kh, 256) * 0.4).to(torch.bfloat16)
    v = (torch.randn(batch, width, kh, 256) * 0.4).to(torch.bfloat16)
    sel = np.full((batch, width, 4), -1, dtype=np.int32)
    sel[0, 0, :1] = [0]
    sel[0, 1, :2] = [0, 1]
    sel[0, 2, :3] = [0, 1, 2]
    sel[1, 0, :1] = [0]
    sel[1, 1, :2] = [0, 1]

    c = probe.SparseKvCache(qh, kh, cap, batch)
    got = _u16_to_bf16(
        c.run_sparse(_bf16_to_u16(q), _bf16_to_u16(k), _bf16_to_u16(v), sel, 0, width, [3, 2], scale)
    )
    ref = _exact_sparse_softmax_ref(q, k, v, sel, scale)
    assert float((got[0].float() - ref[0].float()).abs().max().item()) <= 0.015
    assert float((got[1, :2].float() - ref[1, :2].float()).abs().max().item()) <= 0.015
    assert torch.all(got[1, 2] == 0)
