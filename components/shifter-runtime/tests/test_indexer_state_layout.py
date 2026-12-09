"""Host-only checks for the planned Qwen4 indexer cache and tail state."""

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


@pytest.fixture(scope="module")
def probe(tmp_path_factory, native_lib_dir):
    pytest.importorskip("pybind11")
    includes = subprocess.check_output(
        [sysconfig.get_config_var("PYTHON"), "-m", "pybind11", "--includes"],
        text=True,
    ).split()
    output = tmp_path_factory.mktemp("indexer-state-layout") / (
        "_indexer_state_layout_probe" + sysconfig.get_config_var("EXT_SUFFIX")
    )
    environment = os.environ | {
        "SHIFTER_NATIVE_HAS_E0M3": "0",
        "SHIFTER_NATIVE_HAS_FP8_MMA": "0",
        "SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH": "0",
        "SHIFTER_NATIVE_HAS_SM75_CUTLASS": "1",
        "SHIFTER_NATIVE_HAS_TMA": "0",
        "SHQ_CUDA_ENABLE_E0M3": "0",
        "SHQ_CUDA_ENABLE_FP8_MMA": "0",
    }
    compile = [
        "c++",
        "-O2",
        "-shared",
        "-std=c++20",
        "-fPIC",
        *includes,
        f"-I{_COMPONENT / 'src'}",
        *_feature_flags(),
        str(_COMPONENT / "tests/native/indexer_state_layout_probe.cpp"),
        str(_BUILD / "models/CMakeFiles/shifter_native_model_execution.dir/"
                   "__/__/shifter/qwen3_5/native/state/state_image.cpp.o"),
        str(_BUILD / "models/CMakeFiles/shifter_native_model_execution.dir/"
                   "__/__/shifter/qwen3_5/native/program/resources.cpp.o"),
        str(_BUILD / "models/libshifter_native_model_execution.a"),
        str(_BUILD / "models/libshifter_native_model_loading.a"),
        f"-L{native_lib_dir}",
        "-Wl,-rpath," + str(native_lib_dir),
        "-lshifter_native_ops",
        "-lshifter_native_core",
        "-lshifter_native_cpu",
        f"-L{_BUILD / 'artifact'}",
        "-lshifter_native_artifact",
        f"-L{_BUILD / 'runtime'}",
        "-lshifter_native_runtime_support",
        f"-L{_BUILD / 'deployment'}",
        "-lshifter_native_deployment",
        f"-L{_BUILD / 'text'}",
        "-lshifter_native_text",
        "-Wl,--exclude-libs,ALL",
        "-Wl,-Bsymbolic-functions",
        "-o",
        str(output),
    ]
    try:
        subprocess.run(compile, check=True, capture_output=True, text=True, env=environment)
    except subprocess.CalledProcessError as error:
        pytest.fail(error.stderr)
    spec = importlib.util.spec_from_file_location("_indexer_state_layout_probe", output)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


@pytest.mark.parametrize("layers", [1, 2, 10])
def test_indexer_cache_has_one_bf16_key_plane_per_layer(probe, layers):
    result = probe.inspect(layers, 3)
    assert result["layer_planes"] == layers


def test_indexer_state_uses_three_tail_slots_and_three_rotation_slots(probe):
    result = probe.inspect(10, 3)
    assert result["layer_planes"] == 10
    assert result["tail_planes"] == 10
    assert result["rotation_planes"] == 10
    assert result["tail_count_planes"] == 10
    assert result["frontier_planes"] == 10
    assert result["frontier_actual_elements"] == 1


def test_mtp_indexer_state_is_one_independent_layer(probe):
    result = probe.inspect(10, 3)
    assert result["mtp_layer_planes"] == 1
    assert result["mtp_tail_planes"] == 1
    assert result["mtp_frontier_planes"] == 1
    assert result["mtp_snapshot_bytes"] > 0
