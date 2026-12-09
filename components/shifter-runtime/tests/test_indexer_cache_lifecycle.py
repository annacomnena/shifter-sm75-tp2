"""Host-only QSA indexer cache lifecycle and planning checks."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sysconfig

import pytest

_COMPONENT = Path(__file__).resolve().parents[1]
_REPO = _COMPONENT.parents[1]
_BUILD = _REPO / "build-sm75" / "cuda"


def _feature_flags() -> list[str]:
    return [
        "-DSHIFTER_NATIVE_HAS_E0M3=0",
        "-DSHIFTER_NATIVE_HAS_FP8_MMA=0",
        "-DSHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH=0",
        "-DSHIFTER_NATIVE_HAS_SM75_CUTLASS=1",
        "-DSHIFTER_NATIVE_HAS_TMA=0",
        "-DSHQ_CUDA_ENABLE_E0M3=0",
        "-DSHQ_CUDA_ENABLE_FP8_MMA=0",
    ]


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    if not (_BUILD / "models/libshifter_native_model_execution.a").is_file():
        pytest.skip("build the qwen3.5 execution target to run this host probe")
    pytest.importorskip("pybind11")
    includes = subprocess.check_output(
        [sysconfig.get_config_var("PYTHON"), "-m", "pybind11", "--includes"],
        text=True,
    ).split()
    extension = sysconfig.get_config_var("EXT_SUFFIX")
    output = tmp_path_factory.mktemp("indexer-cache-lifecycle") / (
        "_indexer_cache_lifecycle_probe" + extension
    )
    compile = [
        "c++",
        "-O2",
        "-shared",
        "-std=c++20",
        "-fPIC",
        *includes,
        f"-I{_COMPONENT / 'src'}",
        *_feature_flags(),
        str(_COMPONENT / "tests/native/indexer_cache_lifecycle_probe.cpp"),
        str(_BUILD / "models/CMakeFiles/shifter_native_model_execution.dir/"
                   "__/__/shifter/qwen3_5/native/state/decoder_state.cpp.o"),
        str(_BUILD / "models/CMakeFiles/shifter_native_model_execution.dir/"
                   "common/context/storage.cpp.o"),
        f"-L{_BUILD / 'lib'}",
        "-lshifter_native_core",
        "-L/usr/local/cuda-13.0/lib64",
        "-lcudart",
        "-Wl,--exclude-libs,ALL",
        "-Wl,-Bsymbolic-functions",
        "-Wl,-rpath," + str(_BUILD / "lib"),
        "-o",
        str(output),
    ]
    result = subprocess.run(compile, capture_output=True, text=True,
                            env=os.environ | {flag[2:].split("=")[0]: flag.split("=", 1)[1]
                                             for flag in _feature_flags()})
    assert result.returncode == 0, result.stderr
    spec = importlib.util.spec_from_file_location("_indexer_cache_lifecycle_probe", output)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_indexer_cache_is_keys_only_and_compressed(probe):
    result = probe.inspect(512, 10, 4)
    assert result["text_planes"] == 20
    assert result["indexer_planes"] == 10
    assert result["text_pages"] > result["indexer_pages"]
    assert result["page_positions"] == 64
    assert result["indexer_positions"] == 128
    assert result["indexer_source_tokens_per_position"] == 4


def test_indexer_position_scale_is_four_source_tokens_per_group(probe):
    result = probe.inspect(512, 10, 4)
    assert result["indexer_position_unit"] == "compressed_group"
    assert result["indexer_source_tokens_per_position"] == 4
    assert result["indexer_positions"] == result["source_capacity"] // 4
    assert result["indexer_pages"] == 2


def test_old_dense_plan_remains_valid(probe):
    result = probe.inspect(512, 0, 0)
    assert result["text_planes"] == 20
    assert result["indexer_planes"] == 0
    assert result["indexer_positions"] == 0
    assert result["indexer_position_unit"] == ""


def test_mtp_indexer_cache_is_independent_and_one_layer(probe):
    result = probe.inspect(512, 10, 4, 1)
    assert result["indexer_planes"] == 10
    assert result["mtp_indexer_layers"] == 1
    assert result["mtp_indexer_source_tokens_per_position"] == 4

