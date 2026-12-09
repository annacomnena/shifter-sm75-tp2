"""Build and run the minimal T16 W4GU/W5Down grouped routed benchmark."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import sysconfig

import pytest


COMPONENT = Path(__file__).resolve().parents[1]
REPO = COMPONENT.parents[1]
SOURCE = COMPONENT / "tests" / "native" / "moe_dispatch_bench.cu"


def _includes(prefix: str) -> list[str]:
    return [f"-I{path}" for path in (
        COMPONENT / "src",
        REPO / "components" / "shifter-quant" / "include",
    )]


@pytest.fixture(scope="session")
def bench(tmp_path_factory):
    pytest.importorskip("pybind11")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    build_dir = Path(os.environ.get(
        "SHIFTER_NATIVE_BUILD_DIR",
        REPO / "build-sm75" / "cuda",
    ))
    library = build_dir / "lib"
    generated = build_dir / "generated"
    for directory in (library, generated):
        if not directory.is_dir():
            pytest.skip(f"missing native build directory: {directory}")

    from torch.utils.cpp_extension import CUDA_HOME
    if CUDA_HOME is None:
        pytest.skip("CUDA compiler required")

    output = tmp_path_factory.mktemp("moe-dispatch") / (
        "_moe_dispatch_bench" + sysconfig.get_config_var("EXT_SUFFIX")
    )
    includes = subprocess.check_output(
        [sys.executable, "-m", "pybind11", "--includes"],
        text=True,
    ).split()
    compile_command = [
        str(Path(CUDA_HOME) / "bin" / "nvcc"),
        "-O3",
        "-std=c++20",
        "-arch=sm_75",
        "-shared",
        "-Xcompiler=-fPIC",
        f"-I{generated}",
        *_includes(""),
        "-DSHIFTER_NATIVE_COMPILED_ARCHITECTURE=\"75-real\"",
        "-DSHIFTER_NATIVE_HAS_TMA=0",
        "-DSHIFTER_NATIVE_HAS_FP8_MMA=0",
        "-DSHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH=0",
        "-DSHIFTER_NATIVE_HAS_SM75_CUTLASS=1",
        "-DSHIFTER_NATIVE_HAS_E0M3=0",
        *includes,
        str(SOURCE),
        f"-L{library}",
        "-lshifter_native_ops",
        "-lshifter_native_core",
        "-lshifter_native_pquant_e0",
        f"-Xlinker=-rpath,{library}",
        "-o",
        str(output),
    ]
    completed = subprocess.run(
        compile_command,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode:
        raise AssertionError(
            "compile failed\n"
            f"command: {' '.join(compile_command)}\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )
    spec = importlib.util.spec_from_file_location("_moe_dispatch_bench", output)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_t16_w4gu_w5down_bt32_bt64(bench, tmp_path):
    contract = dict(bench.layout_contract(16))
    assert contract["production_columns"] == 32
    assert contract["production_tile_columns"] == 0
    assert contract["32"]["builder_bytes"] <= contract["production_query_bytes"]
    assert contract["64"]["builder_bytes"] <= contract["production_query_bytes"]
    assert contract["32"]["allocator_job_slots"] == 260
    assert contract["64"]["allocator_job_slots"] == 258

    result = dict(bench.benchmark(0, 16, rounds=5, warmups=2))
    assert result["entry"] == "production_grouped_chain_manual"
    assert result["bank"] == "synthetic_affine_all_experts"
    assert result["coverage"] == "All_subset_only_no_EP_index_or_absent_expert"
    assert result["selected_assignments"] == 128
    assert result["active_experts"] == 128
    assert result["max_assignments_per_expert"] == 1
    assert result["bt32"]["scan_jobs"] == 128
    assert result["bt64"]["scan_jobs"] == 128
    assert len(result["bt32"]["gpu_ms"]) == 5
    assert len(result["bt64"]["gpu_ms"]) == 5
    assert len(result["bt32"]["wall_ms"]) == 5
    assert len(result["bt64"]["wall_ms"]) == 5
    assert result["bt32"]["warmups"] == 2
    assert result["bt64"]["warmups"] == 2
    assert result["bt32"]["measured_rounds"] == 5
    assert result["bt64"]["measured_rounds"] == 5
    assert result["bt32"]["packed_slots"] == 128
    assert result["bt64"]["packed_slots"] == 128
    assert result["bt32"]["allocator_job_slots"] == 260
    assert result["bt64"]["allocator_job_slots"] == 258
    assert result["bt32"]["padded_compute_slots"] == 4096
    assert result["bt64"]["padded_compute_slots"] == 8192
    assert result["bt32"]["padding_utilization"] == 128 / 4096
    assert result["bt64"]["padding_utilization"] == 128 / 8192
    assert result["bt32"]["allocator_job_slot_utilization"] == 128 / 260
    assert result["bt64"]["allocator_job_slot_utilization"] == 128 / 258
    assert result["bt32"]["job_min"] == result["bt32"]["job_median"]
    assert result["bt32"]["job_median"] == result["bt32"]["job_max"] == 1
    assert result["bt64"]["job_min"] == result["bt64"]["job_median"]
    assert result["bt64"]["job_median"] == result["bt64"]["job_max"] == 1
    assert result["bt32"]["workspace_peak_bytes"] <= result[
        "bt32"
    ]["workspace_capacity_bytes"]
    assert result["bt64"]["workspace_peak_bytes"] <= result[
        "bt64"
    ]["workspace_capacity_bytes"]
    assert result["relative_l2"] <= result["schedule_equivalence_limit"]
    assert result["bt32_checksum"] != 0
    assert result["bt64_checksum"] != 0
    assert result["pair_order"] == [
        "BT32_BT64", "BT64_BT32", "BT32_BT64", "BT64_BT32", "BT32_BT64"
    ]
    output = tmp_path / "moe_dispatch_bench.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


def test_t1024_uniform256_w4gu_w5down_bt32_bt64(bench, tmp_path):
    contract = dict(bench.layout_contract(1024))
    assert contract["tokens"] == 1024
    assert contract["production_columns"] == 64
    assert contract["production_tile_columns"] == 0
    for tile in ("32", "64"):
        assert contract[tile]["grouping_bytes"] <= contract[
            tile
        ]["builder_bytes"]
    assert contract["32"]["builder_bytes"] == 56_989_184
    assert contract["64"]["builder_bytes"] == 56_988_160
    assert contract["production_query_bytes"] == contract["64"]["builder_bytes"]
    assert contract["32"]["grouping_bytes"] == 300_304
    assert contract["64"]["grouping_bytes"] == 299_280
    assert contract["32"]["allocator_job_slots"] == 512
    assert contract["64"]["allocator_job_slots"] == 384

    result = dict(bench.benchmark(0, 1024, rounds=5, warmups=2))
    assert result["case"] == "T1024_8topk_uniform256_All"
    assert result["entry"] == "production_grouped_chain_manual"
    assert result["bank"] == "synthetic_affine_all_experts"
    assert result["coverage"] == "All_subset_only_no_EP_index_or_absent_expert"
    assert result["tokens"] == 1024
    assert result["selected_assignments"] == 8192
    assert result["active_experts"] == 256
    assert result["max_assignments_per_expert"] == 32
    for tile, allocator, padded in (("32", 512, 8192), ("64", 384, 16384)):
        stats = result[f"bt{tile}"]
        assert stats["scan_jobs"] == 256
        assert stats["active_jobs"] == 256
        assert stats["packed_slots"] == 256
        assert stats["allocator_job_slots"] == allocator
        assert stats["allocator_job_slot_utilization"] == 256 / allocator
        assert stats["padded_compute_slots"] == padded
        assert stats["padding_utilization"] == 8192 / padded
        assert stats["job_min"] == 32
        assert stats["job_median"] == 32
        assert stats["job_max"] == 32
        assert stats["workspace_peak_bytes"] <= stats[
            "workspace_capacity_bytes"
        ]
        assert len(stats["gpu_ms"]) == len(stats["wall_ms"]) == 5
        assert stats["warmups"] == 2
        assert stats["measured_rounds"] == 5
    assert result["relative_l2"] <= result["schedule_equivalence_limit"]
    assert result["bt32_checksum"] == result["bt64_checksum"]
    assert result["pair_order"] == [
        "BT32_BT64", "BT64_BT32", "BT32_BT64", "BT64_BT32", "BT32_BT64"
    ]
    output = tmp_path / "moe_dispatch_t1024.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


@pytest.mark.parametrize(
    ("route_case", "active", "count"),
    [("uniform64", 64, 128), ("hot8", 8, 1024)],
)
def test_t1024_route_distribution_bt32_bt64(
    bench, tmp_path, route_case, active, count
):
    contract = dict(bench.layout_contract(1024))
    assert contract["32"]["allocator_job_slots"] == 512
    assert contract["64"]["allocator_job_slots"] == 384

    result = dict(
        bench.benchmark(
            0, 1024, rounds=5, warmups=2, route_case=route_case
        )
    )
    assert result["route_case"] == route_case
    assert result["case"] == f"T1024_8topk_{route_case}_All"
    assert result["tokens"] == 1024
    assert result["selected_assignments"] == 8192
    assert result["active_experts"] == active
    assert result["max_assignments_per_expert"] == count
    assert sum(result["route_histogram"]) == 8192
    assert sum(c > 0 for c in result["route_histogram"]) == active
    assert max(result["route_histogram"]) == count

    for tile, jobs, width in (("32", 256, 32), ("64", 128, 64)):
        stats = result[f"bt{tile}"]
        assert stats["scan_jobs"] == jobs
        assert stats["active_jobs"] == jobs
        assert stats["packed_slots"] == jobs
        assert stats["padded_compute_slots"] == 8192
        assert stats["job_min"] == width
        assert stats["job_median"] == width
        assert stats["job_max"] == width
        assert stats["workspace_peak_bytes"] <= stats[
            "workspace_capacity_bytes"
        ]
        assert len(stats["gpu_ms"]) == len(stats["wall_ms"]) == 5
        assert stats["warmups"] == 2
        assert stats["measured_rounds"] == 5
    assert result["bt32"]["workspace_capacity_bytes"] == 56_989_184
    assert result["bt64"]["workspace_capacity_bytes"] == 56_988_160
    assert result["relative_l2"] <= result["schedule_equivalence_limit"]
    assert result["bt32_checksum"] == result["bt64_checksum"]
    assert result["pair_order"] == [
        "BT32_BT64", "BT64_BT32", "BT32_BT64", "BT64_BT32", "BT32_BT64"
    ]

    output = tmp_path / f"moe_dispatch_t1024_{route_case}.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


@pytest.mark.parametrize(
    (
        "tokens",
        "route_case",
        "selected",
        "active",
        "count",
        "jobs",
        "fixed_allocator",
        "adaptive_capacity",
        "fixed_capacity",
    ),
    [
        (16, "auto", 32, 128, 1, 128, 260, 894_464, 894_464),
        (1024, "auto", 32, 256, 32, 256, 512, 56_989_184, 56_989_184),
        (1024, "uniform64", 64, 64, 128, 128, 384, 56_989_184, 56_988_160),
        (1024, "hot8", 64, 8, 1024, 128, 384, 56_989_184, 56_988_160),
    ],
)
def test_grouped_adaptive_tile_selector_and_fixed_equivalence(
    bench,
    tmp_path,
    tokens,
    route_case,
    selected,
    active,
    count,
    jobs,
    fixed_allocator,
    adaptive_capacity,
    fixed_capacity,
):
    result = dict(
        bench.benchmark_adaptive(
            0, tokens, rounds=5, warmups=2, route_case=route_case
        )
    )

    assert result["schema"] == "shifter.moe_dispatch_bench.adaptive.v1"
    if tokens == 16:
        expected_case = "T16_8topk_spread128_All"
    elif route_case == "auto":
        expected_case = "T1024_8topk_uniform256_All"
    else:
        expected_case = f"T1024_8topk_{route_case}_All"
    assert result["case"] == expected_case
    assert result["tokens"] == tokens
    assert result["route_case"] == route_case
    assert result["selected_assignments"] == tokens * 8
    assert sum(result["route_histogram"]) == tokens * 8
    assert sum(value > 0 for value in result["route_histogram"]) == active
    assert max(result["route_histogram"]) == count

    assert result["expected_columns"] == selected
    assert result["selected_columns"] == selected
    for path_name, allocator in (
        ("fixed", fixed_allocator),
        ("adaptive", 512 if tokens == 1024 else 260),
    ):
        stats = result[path_name]
        assert stats["scan_jobs"] == jobs
        assert stats["active_jobs"] == jobs
        assert stats["packed_slots"] == jobs
        assert stats["allocator_job_slots"] == allocator
        assert stats["job_min"] == (
            1 if tokens == 16 else selected
        )
        assert stats["job_median"] == stats["job_min"]
        assert stats["job_max"] == stats["job_min"]
        assert stats["padded_compute_slots"] == selected * jobs
        assert stats["padding_utilization"] == tokens * 8 / (
            selected * jobs
        )
        assert stats["workspace_capacity_bytes"] == (
            adaptive_capacity if path_name == "adaptive" else fixed_capacity
        )
        assert stats["workspace_peak_bytes"] <= stats[
            "workspace_capacity_bytes"
        ]
        assert len(stats["gpu_ms"]) == 5
        assert len(stats["wall_ms"]) == 5
        assert stats["warmups"] == 2
        assert stats["measured_rounds"] == 5

    assert result["adaptive"]["workspace_capacity_bytes"] >= result[
        "fixed"
    ]["workspace_capacity_bytes"]
    assert result["fixed_checksum"] == result["adaptive_checksum"]
    assert result["relative_l2"] <= result["schedule_equivalence_limit"]
    assert math.isfinite(result["relative_l2"])
    assert math.isfinite(result["max_abs"])
    assert result["pair_order"] == [
        "FIXED_ADAPTIVE",
        "ADAPTIVE_FIXED",
        "FIXED_ADAPTIVE",
        "ADAPTIVE_FIXED",
        "FIXED_ADAPTIVE",
    ]

    output = tmp_path / f"moe_dispatch_adaptive_{tokens}_{route_case}.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))
