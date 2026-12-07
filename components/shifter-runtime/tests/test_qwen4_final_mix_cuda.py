"""Compare the native final HC mixer with Qwen4's BF16 operator boundaries."""

import importlib.util
from pathlib import Path
import subprocess
import sys
import sysconfig

import pytest


torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module")
def probe(tmp_path_factory, native_lib_dir):
    pytest.importorskip("pybind11")
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME is None:
        pytest.skip("CUDA toolkit required")
    root = Path(__file__).resolve().parents[1]
    output = tmp_path_factory.mktemp("final_mix") / (
        "_qwen4_final_mix_probe" + sysconfig.get_config_var("EXT_SUFFIX")
    )
    includes = subprocess.check_output([sys.executable, "-m", "pybind11", "--includes"],
                                       text=True).split()
    subprocess.run([
        "c++", "-O2", "-shared", "-std=c++20", "-fPIC", *includes,
        "-I" + str(root / "src"), "-I" + str(Path(CUDA_HOME) / "include"),
        str(root / "tests/native/qwen4_final_mix_probe.cpp"),
        "-L" + str(native_lib_dir), "-lshifter_native_ops", "-lshifter_native_core",
        "-Wl,-rpath," + str(native_lib_dir), "-o", str(output),
    ], check=True)
    spec = importlib.util.spec_from_file_location("_qwen4_final_mix_probe", output)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("tokens", [1, 33])
def test_final_mix_matches_qwen4_reference(probe, tokens):
    rng = torch.Generator().manual_seed(47)
    hidden, streams, rank = 2048, 4, 256
    wide = hidden * streams
    x = torch.randn((tokens, streams, hidden), generator=rng).bfloat16()
    x *= torch.arange(1, streams + 1).view(1, streams, 1)
    norm = (torch.randn(wide, generator=rng) * 0.2).bfloat16()
    down = (torch.randn((rank, wide), generator=rng) * wide**-0.5).bfloat16()
    up = (torch.randn((wide, rank), generator=rng) * rank**-0.5).bfloat16()

    xf = x.float()
    normalized = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6))
    normalized = (normalized.flatten(1) * (1 + norm.float())).bfloat16()
    gates = torch.sigmoid(torch.nn.functional.silu((normalized @ down.T) / streams) @ up.T)
    expected = (gates * normalized).view(tokens, streams, hidden).mean(1)

    words = probe.run(*(tensor.view(torch.uint16).numpy()
                        for tensor in (x.flatten(1), norm, down, up)))
    got = torch.from_numpy(words).view(torch.bfloat16)
    torch.testing.assert_close(got.float(), expected.float(), rtol=0.015, atol=0.006)
