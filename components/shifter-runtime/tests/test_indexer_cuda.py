"""GPU side of the indexer consumer: score and top-k against the CPU reference."""

import importlib.util
from pathlib import Path
import subprocess
import sys
import sysconfig

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

_REPO = Path(__file__).resolve().parents[3]
_SRC = _REPO / "components" / "shifter-runtime" / "src"


@pytest.fixture(scope="module")
def probe(tmp_path_factory, quant_cuda_include, native_lib_dir):
    pytest.importorskip("pybind11")
    from torch.utils.cpp_extension import CUDA_HOME
    root = _REPO / "components" / "shifter-runtime"
    includes = subprocess.check_output(
        [sys.executable, "-m", "pybind11", "--includes"], text=True).split()
    output = tmp_path_factory.mktemp("indexer") / (
        "_indexer_probe" + sysconfig.get_config_var("EXT_SUFFIX"))
    subprocess.run(
        [str(Path(CUDA_HOME) / "bin/nvcc"), "-O3", "-std=c++20", "-shared",
         "-Xcompiler=-fPIC", "-arch=sm_75",
         "-I" + str(_SRC), "-I" + str(root / "src"), quant_cuda_include, *includes,
         str(root / "tests" / "native" / "indexer_probe.cu"),
         "-L" + str(native_lib_dir), "-lshifter_native_core",
         "-Xlinker=-rpath," + str(native_lib_dir), "-o", str(output)],
        check=True, capture_output=True, text=True)
    spec = importlib.util.spec_from_file_location("_indexer_probe", output)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference_scores(query, keys, scales):
    """relu(q @ k^T).sum over heads / sqrt(128), in float64.

    query is [heads, dim] and keys is [groups, dim], so the product is [heads, groups]
    and summing over heads leaves one score per group.
    """
    scaled = keys.astype(np.float64) * scales[:, None].astype(np.float64)
    products = query.astype(np.float64) @ scaled.T      # [heads, groups]
    return np.maximum(products, 0.0).sum(axis=0) / np.sqrt(128)


def test_score_matches_the_reference(probe):
    rng = np.random.default_rng(0)
    query = rng.standard_normal((4, 128)).astype(np.float32)
    keys = rng.integers(-127, 128, size=(37, 128)).astype(np.int8)
    scales = (rng.random(37) * 0.01 + 0.001).astype(np.float32)
    got = probe.score(query, keys, scales)
    expected = reference_scores(query, keys, scales)
    np.testing.assert_allclose(got, expected, rtol=2e-5, atol=2e-5)


def test_score_uses_relu_per_product(probe):
    """A negative product contributes nothing, so its sign is observable."""
    query = np.ones((4, 128), dtype=np.float32) * 0.01
    keys = np.zeros((2, 128), dtype=np.int8)
    keys[0, :] = 100      # positive products
    keys[1, :] = -100     # negative products
    scales = np.ones(2, dtype=np.float32)
    got = probe.score(query, keys, scales)
    assert got[0] > 0
    assert got[1] == 0.0


def test_topk_matches_the_reference_order(probe):
    rng = np.random.default_rng(1)
    scores = rng.standard_normal((1, 64)).astype(np.float32)
    got = probe.topk(scores, 8)
    expected = np.argsort(-scores[0], kind="stable")[:8]
    assert got[0].tolist() == expected.tolist()


def test_topk_skips_non_finite_candidates(probe):
    """-inf marks a masked group; no budget can make it selectable."""
    scores = np.full((1, 8), -np.inf, dtype=np.float32)
    scores[0, 2] = 5.0
    scores[0, 5] = 1.0
    got = probe.topk(scores, 4)
    assert got[0].tolist()[:2] == [2, 5]
    assert got[0].tolist()[2:] == [-1, -1]


def test_topk_pads_with_minus_one(probe):
    scores = np.arange(4, dtype=np.float32)
    got = probe.topk(scores.reshape(1, -1), 6)
    assert got[0].tolist()[:4] == [3, 2, 1, 0]
    assert got[0].tolist()[4:] == [-1, -1]


def test_topk_ties_use_the_lowest_index(probe):
    scores = np.array([[2.0, 2.0, 2.0, 1.0]], dtype=np.float32)
    got = probe.topk(scores, 3)
    assert got[0].tolist() == [0, 1, 2]


def test_topk_handles_the_production_group_count(probe):
    """512 groups, the real budget, so the pass count is not a toy value."""
    rng = np.random.default_rng(2)
    scores = rng.standard_normal((1, 512)).astype(np.float32)
    got = probe.topk(scores, 512)
    expected = np.argsort(-scores[0], kind="stable")
    assert got[0].tolist() == expected.tolist()
    # Every group appears exactly once.
    assert sorted(got[0].tolist()) == list(range(512))


def test_topk_output_scores_strictly_non_increasing(probe):
    """The chosen groups' scores must descend, which is what selection means.

    They are *not* ordered by index: the highest scorer can be anywhere, which is
    why the first version of the kernel -- which scanned past the previous pick --
    dropped every group below it and returned one selection. A taken-set replaced
    that, and this asserts the property that actually holds.
    """
    rng = np.random.default_rng(3)
    scores = rng.standard_normal((1, 40)).astype(np.float32)
    got = probe.topk(scores, 20)[0]
    values = scores[0][got]
    assert all(np.diff(values) >= 0) is False, "scores must descend, not ascend"
    assert all(np.diff(values) <= 0), f"not descending: {values}"
    assert len(set(got.tolist())) == 20, "each group may appear once"


def test_ranks_to_kv_matches_searchsorted(probe):
    """`searchsorted(mask, rank, right=True) - 1 + mask[0]`, exactly."""
    cumulative = np.array([0, 0, 1, 2, 2, 3, 4, 5], dtype=np.int32)
    ranks = np.array([1, 3, 4, 5, 7], dtype=np.int32)
    got = probe.ranks_to_kv(ranks, cumulative)
    expected = np.searchsorted(cumulative, ranks, side="right") - 1 + cumulative[0]
    np.testing.assert_array_equal(got, expected.astype(np.int32))


def test_ranks_to_kv_preserves_the_absent_marker(probe):
    """-1 must stay -1; searching it would land on a real key."""
    cumulative = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    ranks = np.array([-1, 2, -1], dtype=np.int32)
    got = probe.ranks_to_kv(ranks, cumulative)
    assert got.tolist() == [-1, 2, -1]


def test_ranks_to_kv_handles_a_packed_prefix(probe):
    """A negative prefix reserves capacity; ranks inside the hole resolve negative."""
    plain = np.array([0, 3, 6, 9, 12], dtype=np.int32)
    packed = np.array([-3, 0, 3, 6, 9, 12], dtype=np.int32)
    ranks = np.array([3, 6, 9], dtype=np.int32)
    got_plain = probe.ranks_to_kv(ranks, plain)
    got_packed = probe.ranks_to_kv(ranks, packed)
    np.testing.assert_array_equal(
        got_plain,
        (np.searchsorted(plain, ranks, side="right") - 1 + plain[0]).astype(np.int32))
    np.testing.assert_array_equal(
        got_packed,
        (np.searchsorted(packed, ranks, side="right") - 1 + packed[0]).astype(np.int32))


def test_ranks_to_kv_handles_unsorted_ranks(probe):
    """Groups are ordered by score, so the ranks are not monotone."""
    cumulative = np.array([0] + list(range(1, 65)), dtype=np.int32)
    rng = np.random.default_rng(4)
    ranks = np.sort(rng.integers(1, 65, size=32)).astype(np.int32)
    shuffled = ranks.copy()
    rng.shuffle(shuffled)
    got = probe.ranks_to_kv(shuffled, cumulative)
    expected = (np.searchsorted(cumulative, shuffled, side="right") - 1
                + cumulative[0]).astype(np.int32)
    np.testing.assert_array_equal(got, expected)


def test_ranks_to_kv_handles_a_full_budget(probe):
    """The real budget of 2048 ranks plus the tail, so the search is not a toy."""
    cumulative = np.array([0] + list(range(1, 8193)), dtype=np.int32)
    ranks = np.arange(1, 2049, dtype=np.int32)
    got = probe.ranks_to_kv(ranks, cumulative)
    expected = (np.searchsorted(cumulative, ranks, side="right") - 1
                + cumulative[0]).astype(np.int32)
    np.testing.assert_array_equal(got, expected)


def test_expand_groups_matches_the_reference(probe):
    """Each group becomes `group_size` consecutive ranks, padded to the budget."""
    groups = np.array([3, 0, 7], dtype=np.int32)
    got = probe.expand_groups(groups, 16, 4)
    expected = np.concatenate([
        np.array([3 * 4 + o for o in range(4)]),
        np.array([0 * 4 + o for o in range(4)]),
        np.array([7 * 4 + o for o in range(4)]),
        np.full(4, -1),
    ]).astype(np.int32)
    np.testing.assert_array_equal(got, expected)


def test_expand_groups_preserves_the_absent_marker(probe):
    """-1 must not become -1 + offset: that would invent real positions."""
    groups = np.array([2, -1, -1, 5], dtype=np.int32)
    got = probe.expand_groups(groups, 16, 4)
    assert got[:4].tolist() == [8, 9, 10, 11]
    assert got[4:12].tolist() == [-1] * 8
    assert got[12:16].tolist() == [20, 21, 22, 23]


def test_expand_groups_pads_past_the_selection(probe):
    """A short selection still fills the whole budget, so attention's width is fixed."""
    groups = np.array([1], dtype=np.int32)
    got = probe.expand_groups(groups, 8, 4)
    assert got[:4].tolist() == [4, 5, 6, 7]
    assert got[4:].tolist() == [-1] * 4


def test_expand_groups_handles_group_size_two(probe):
    """group_size 2 is the other configuration the reference allows."""
    groups = np.array([5, -1, 0], dtype=np.int32)
    got = probe.expand_groups(groups, 6, 2)
    assert got.tolist() == [10, 11, -1, -1, 0, 1]


def test_expand_groups_handles_the_real_budget(probe):
    """2048 budget at group_size 4 is the production width."""
    groups = np.arange(512, dtype=np.int32)
    got = probe.expand_groups(groups, 2048, 4)
    np.testing.assert_array_equal(got, np.arange(2048, dtype=np.int32))


@pytest.mark.parametrize('length', [2056, 2057])
def test_over_budget_complete_group_indices(probe, length):
    scores = np.arange(length // 4, dtype=np.float32)[None, :]
    selected_groups = probe.topk(scores, 512)[0]
    ranks = probe.expand_groups(selected_groups, 2048, 4)
    physical = probe.ranks_to_kv(ranks, np.arange(length + 1, dtype=np.int32))
    # The pending decode tail has its own path. Neither boundary adds a complete group.
    np.testing.assert_array_equal(np.sort(physical), np.arange(8, 2056))


def test_ranks_to_kv_consumes_expanded_ranks(probe):
    """The two kernels compose: expand then search lands the expanded positions."""
    cumulative = np.array([0] + list(range(1, 2049)), dtype=np.int32)
    groups = np.array([5, 1, 9], dtype=np.int32)
    ranks = probe.expand_groups(groups, 32, 4)
    got = probe.ranks_to_kv(ranks, cumulative)
    expected = np.array(
        [cumulative[max(r, 0)] if r >= 0 else -1 for r in ranks.tolist()], dtype=np.int32)
    # -1 preserves the marker; everything else lands on the rank it points at.
    assert got[:12].tolist() == [20, 21, 22, 23, 4, 5, 6, 7, 36, 37, 38, 39]
    assert got[12:].tolist() == [-1] * 20
    del expected
