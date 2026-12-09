"""Exactness of the SM75 small-M BF16 projection selection.

The registered decode shapes switch from cuBLAS to a weight-reuse SIMT body for
T<=8. Dyadic BF16 operands keep every FP32 product and partial sum exact, so the
integer oracle must match the kernel output word-for-word regardless of the
accumulation order chosen by the schedule.
"""
import importlib.util
from pathlib import Path
import subprocess
import sys
import sysconfig

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module")
def probe(tmp_path_factory, native_lib_dir, quant_cuda_include):
    pytest.importorskip("pybind11")
    root = Path(__file__).resolve().parents[1]
    output = tmp_path_factory.mktemp("bf16-small-m") / (
        "_qwen4_bf16_small_m_probe" + sysconfig.get_config_var("EXT_SUFFIX")
    )
    includes = subprocess.check_output(
        ["/home/annacomnena/miniconda3/bin/python3", "-m", "pybind11", "--includes"], text=True
    ).split()
    cmd = [
        "c++",
        "-O2",
        "-shared",
        "-fPIC",
        "-std=c++20",
        *includes,
        f"-I{root / 'src'}",
        "-I/usr/local/cuda/include",
        str(root / "tests/native/qwen4_bf16_small_m_probe.cpp"),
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
    spec = importlib.util.spec_from_file_location("_qwen4_bf16_small_m_probe", output)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SHAPES = [
    (12288, 2048),
    (9216, 2048),
    (8192, 2048),
    (2048, 4096),
    (2048, 2048),
    (640, 2048),
    (64, 2048),
    (257, 2048),
    (4096, 2048),
    (256, 2048),
    (256, 8192),
    (8192, 256),
    (4, 8192),
]


@pytest.mark.parametrize("tokens", [1, 2, 7, 8])
@pytest.mark.parametrize("n,k", SHAPES)
def test_decode_window_matches_exact_oracle(probe, n, k, tokens):
    rng = np.random.default_rng(n + k + tokens)
    codes_w = rng.integers(-8, 8, (n, k), dtype=np.int16)
    codes_x = rng.integers(-8, 8, (tokens, k), dtype=np.int16)
    weights = (torch.from_numpy(codes_w).double() / 8).to(torch.bfloat16)
    x = (torch.from_numpy(codes_x).double() / 8).to(torch.bfloat16)
    got = torch.from_numpy(
        probe.run_linear(
            weights.view(torch.uint16).numpy().reshape(-1),
            x.view(torch.uint16).numpy().reshape(-1),
            n,
            k,
        )
    ).view(torch.bfloat16).reshape(tokens, n)
    # float64 holds every dyadic product and partial sum exactly.
    expected = (x.double() @ weights.double().t()).bfloat16()
    assert torch.equal(got, expected)
