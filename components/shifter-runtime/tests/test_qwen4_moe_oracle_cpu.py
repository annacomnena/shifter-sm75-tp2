"""CPU-only regression checks for the independent Qwen4 MoE oracle."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import pytest


_REPO = Path(__file__).resolve().parents[3]
_ORACLE_PATH = _REPO / "tools" / "qwen4_moe_reference.py"
_SPEC = importlib.util.spec_from_file_location("qwen4_moe_reference", _ORACLE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
ORACLE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ORACLE
_SPEC.loader.exec_module(ORACLE)


def _relative_l2(actual: np.ndarray, expected: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    return float(
        np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    )


def _fixture_paths() -> tuple[Path, str]:
    bank = os.environ.get("QWEN4_MOE_BANK")
    output_root = os.environ.get("QWEN4_MOE_OUTPUT_ROOT")
    if not bank or not output_root:
        pytest.skip(
            "set QWEN4_MOE_BANK and QWEN4_MOE_OUTPUT_ROOT for the real T1 check"
        )
    bank_path = Path(bank)
    if not bank_path.is_file():
        pytest.skip(f"QWEN4_MOE_BANK is not a readable file: {bank_path}")
    prefix = output_root.format(tokens=1, mode="a16")
    required = (
        prefix + ".0",
        prefix + ".1",
        prefix + ".complete.0",
        prefix + ".complete.1",
        prefix + ".complete.sum.0",
        prefix + ".complete.sum.1",
        output_root.format(tokens=1, mode="a8") + ".0",
        output_root.format(tokens=1, mode="a8") + ".1",
        output_root.format(tokens=1, mode="a8") + ".complete.0",
        output_root.format(tokens=1, mode="a8") + ".complete.1",
        output_root.format(tokens=1, mode="a8") + ".complete.sum.0",
        output_root.format(tokens=1, mode="a8") + ".complete.sum.1",
    )
    missing = [path for path in required if not Path(path).is_file()]
    if missing:
        pytest.skip("required T1 probe outputs are absent: " + ", ".join(missing))
    return bank_path, output_root


@pytest.fixture(scope="module")
def t1_report() -> dict[str, object]:
    bank, output_root = _fixture_paths()
    return ORACLE.compare_fixture(bank, output_root, tokens=(1,))


def test_channel_panel_decodes_m128_values_exactly() -> None:
    codes = np.arange(128 * 512, dtype=np.int32).reshape(128, 512)
    codes = ((codes * 37 + 11) % 255 - 127).astype(np.int8)
    output_words = np.full(128, 0x3F80, dtype=np.uint16)
    input_words = np.full(512, 0x3F00, dtype=np.uint16)
    input_words[[17, 401]] = np.array([0x3F7F, 0x3F01], dtype=np.uint16)
    scale_words = np.concatenate((output_words, input_words)).reshape(1, -1)
    matrix = ORACLE.ChannelMatrix(
        codes,
        scale_words,
        ORACLE.bf16_to_float32(scale_words),
    )

    decoded = matrix.value_panel(0, 128)
    expected = (
        codes.astype(np.float64)
        * matrix.scales[0, :128].astype(np.float64)[:, None]
        * matrix.scales[0, 128:].astype(np.float64)[None, :]
    )
    np.testing.assert_array_equal(decoded, expected)

    panel = matrix.panel(0)
    np.testing.assert_array_equal(panel.codes, codes)
    np.testing.assert_array_equal(panel.input_scales, matrix.scales[0, 128:])
    np.testing.assert_array_equal(panel.output_scales, matrix.scales[0, :128])
    assert panel.panel == 0


def test_a16_projection_returns_token_major_rows() -> None:
    rows, columns = 128, 512
    codes = (
        ((np.arange(rows * columns, dtype=np.int64) * 13) % 61 - 30)
        .astype(np.int8)
        .reshape(rows, columns)
    )
    scales = np.ones((1, 128 + columns), dtype=np.float32)
    matrix = ORACLE.ChannelMatrix(
        codes,
        ORACLE.float32_to_bf16_words(scales),
        scales,
    )
    token_input = np.linspace(-0.75, 1.25, columns, dtype=np.float32).reshape(1, -1)

    actual = ORACLE.channel_a16_projection(
        matrix,
        [matrix.panel(0)],
        token_input,
        fused_input_scale=False,
    )
    expected = token_input.astype(np.float64) @ codes.astype(np.float64).T

    assert actual.shape == (1, rows)
    assert _relative_l2(actual, expected) < 5e-6


def test_router_zero_logits_use_id_tie_break() -> None:
    control = np.zeros(
        (ORACLE.EXPERTS + 1, ORACLE.HIDDEN),
        dtype=np.float32,
    )
    result = ORACLE.topk_router(control, ORACLE.fixture_input(1))

    np.testing.assert_array_equal(
        result.ids,
        np.arange(ORACLE.TOP_K, dtype=np.int32).reshape(1, -1),
    )
    np.testing.assert_array_equal(
        result.coefficients,
        np.full((1, ORACLE.TOP_K), np.float32(0.125)),
    )
    np.testing.assert_array_equal(
        result.shared_coefficient,
        np.array([np.float32(0.5)]),
    )


def test_protected_quantization_keeps_outliers_exact() -> None:
    values = np.linspace(-0.2, 0.2, ORACLE.INTERMEDIATE, dtype=np.float32)
    columns = np.array([17, 401], dtype=np.int32)
    values[columns] = np.array([18.0, -21.0], dtype=np.float32)
    scales = np.ones(ORACLE.INTERMEDIATE, dtype=np.float32)

    activation = ORACLE.protected_activation_block(
        values,
        scales,
        kernel_columns=ORACLE.INTERMEDIATE,
    )

    np.testing.assert_array_equal(activation.codes[columns], 0)
    np.testing.assert_array_equal(activation.columns, columns)
    np.testing.assert_array_equal(activation.outliers, values[columns])
    assert activation.codes.dtype == np.int32
    assert np.all((-127 <= activation.codes) & (activation.codes <= 127))
    assert activation.threshold > 0
    assert activation.scale > 0


def test_t1_a16_matches_persisted_probe_outputs(
    t1_report: dict[str, object],
) -> None:
    case = t1_report["cases"]["T1-a16"]
    for suffix in (".0", ".1", ".complete.0", ".complete.1"):
        metric = case["metrics"][suffix]
        assert metric["relative_l2"] < 1e-5, (suffix, metric)


def test_t1_a8_expert0_matches_at_fp32_noise(
    t1_report: dict[str, object],
) -> None:
    metric = t1_report["cases"]["T1-a8"]["metrics"][".0"]
    assert metric["relative_l2"] < 1e-6, metric


def test_t1_a8_experts_match_independent_oracle(
    t1_report: dict[str, object],
) -> None:
    case = t1_report["cases"]["T1-a8"]
    for suffix in (".0", ".1", ".complete.0", ".complete.1",
                   ".complete.sum.0", ".complete.sum.1"):
        metric = case["metrics"][suffix]
        assert metric["relative_l2"] < 1e-6, (suffix, metric)


def test_cached_and_standalone_protected_quantization_are_distinct() -> None:
    rng = np.random.default_rng(19)
    values = rng.normal(0.0, 0.2, ORACLE.INTERMEDIATE).astype(np.float32)
    columns = [406, 316, 434, 94, 10, 454, 453, 102, 323]
    values[columns] = np.geomspace(20.0, 8.0, len(columns), dtype=np.float32)
    scales = np.ones(ORACLE.INTERMEDIATE, dtype=np.float32)

    cached = ORACLE.protected_activation_block(
        values,
        scales,
        kernel_columns=ORACLE.INTERMEDIATE,
    )
    standalone = ORACLE.standalone_activation(
        values,
        scales,
        kernel_columns=ORACLE.INTERMEDIATE,
    )

    np.testing.assert_array_equal(cached.values, standalone.values)
    assert int(cached.columns.size) <= 32
    assert int(standalone.columns.size) <= 32
    assert cached.scale != standalone.scale
    np.testing.assert_array_equal(cached.columns, standalone.columns)


def test_standalone_scale_matches_source_fp32_division() -> None:
    values = np.zeros(ORACLE.HIDDEN, dtype=np.float32)
    values[:9] = 20.0
    values[100] = 2.0
    scales = np.ones(ORACLE.HIDDEN, dtype=np.float32)

    activation = ORACLE.standalone_activation(
        values,
        scales,
        kernel_columns=ORACLE.HIDDEN,
    )

    expected_energy = np.float32(
        np.float32(9.0) * np.float32(20.0) * np.float32(20.0)
        + np.float32(2.0) * np.float32(2.0)
    )
    expected_threshold = np.float32(
        np.float32(6.0)
        * np.sqrt(np.float32(expected_energy / np.float32(ORACLE.HIDDEN)))
    )
    expected_scale = np.float32(np.float32(2.0) / np.float32(127.0))
    assert activation.threshold == expected_threshold
    assert activation.scale == expected_scale
    assert int(activation.columns.size) == 9


def test_standalone_quantization_keeps_forty_outliers_at_fixed_threshold() -> None:
    values = np.zeros(ORACLE.HIDDEN, dtype=np.float32)
    values[:40] = 1.0
    scales = np.ones(ORACLE.HIDDEN, dtype=np.float32)

    activation = ORACLE.standalone_activation(
        values,
        scales,
        kernel_columns=ORACLE.HIDDEN,
    )

    expected_energy = np.float32(40.0)
    expected_threshold = np.float32(
        np.float32(6.0)
        * np.sqrt(np.float32(expected_energy / np.float32(ORACLE.HIDDEN)))
    )
    assert activation.threshold == expected_threshold
    assert int(activation.columns.size) == 40
    np.testing.assert_array_equal(
        activation.columns,
        np.arange(40, dtype=np.int32),
    )
    np.testing.assert_array_equal(activation.codes, 0)
    np.testing.assert_array_equal(activation.outliers, np.ones(40, dtype=np.float32))
    assert activation.scale == np.float32(1e-30)
