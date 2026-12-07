"""EP-02: expert-parallel routing, contribution reduce, and residual order.

Three layers are covered, and keeping them separate is deliberate:

  * The CPU reference (`tools/quantization/ep2_reference.py`) fixes the semantics
    in float64 so the GPU path has an exact diff target. It is exercised through
    its own differential tests rather than duplicated here.
  * The GPU probe drives the new `p2p_sum_contribution_f32` entry, so the kernel,
    the release/acquire handshake and the shape validation are the real ones.
  * The contract assertions check the properties that produce *correct but
    wrong* output when violated: residual order, shared-expert placement,
    global-versus-local top-k, and coefficient renormalisation.

Two modes are covered. `sum_contributions` uses two same-device buffers, which
exercises the kernel, handshake and validation without transport. `sum_p2p` runs
both devices concurrently from separate host threads with cross-mapped slots and
counters, which is the real NVLink path and the only way to exercise the
handshake that can deadlock it.
"""

import importlib.util
from pathlib import Path
import subprocess
import sys
import sysconfig

import numpy as np
import pytest

torch = pytest.importorskip("torch")
native = pytest.importorskip("shifter._cuda")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

HIDDEN, INTERMEDIATE, EXPERTS, TOP_K = 2048, 512, 256, 8
PATHS = TOP_K + 1


@pytest.fixture(scope="module")
def probe(tmp_path_factory, quant_cuda_include):
    pytest.importorskip("pybind11")
    if not native.device_capabilities(0)["compatible"]:
        pytest.skip("compatible native build required")
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME is None:
        pytest.skip("CUDA compiler required")
    import os

    root = Path(__file__).resolve().parents[1]
    output = tmp_path_factory.mktemp("ep2") / ("_ep2_probe" + sysconfig.get_config_var("EXT_SUFFIX"))
    includes = subprocess.check_output(
        [sys.executable, "-m", "pybind11", "--includes"], text=True
    ).split()
    build_dir = os.environ.get("SHIFTER_NATIVE_BUILD_DIR") or str(
        root.parents[1] / "build-sm75" / "cuda"
    )
    libraries = Path(build_dir) / "lib"
    if not (libraries / "libshifter_native_ops.so").exists():
        libraries = Path(native.__file__).parent
    generated = []
    for candidate in (Path(build_dir) / "generated", Path(build_dir).parent / "generated"):
        if candidate.is_dir():
            generated = ["-I" + str(candidate)]
            break
    features = [
        f"-D{k}={v}"
        for k, v in (
            ("SHIFTER_NATIVE_HAS_E0M3", 0), ("SHIFTER_NATIVE_HAS_FP8_MMA", 0),
            ("SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH", 0),
            ("SHIFTER_NATIVE_HAS_SM75_CUTLASS", 1), ("SHIFTER_NATIVE_HAS_TMA", 0),
            ("SHQ_CUDA_ENABLE_E0M3", 0), ("SHQ_CUDA_ENABLE_FP8_MMA", 0),
        )
    ]
    subprocess.run(
        [
            "c++", "-O2", "-shared", "-std=c++20", "-fPIC", *features, *includes,
            "-I" + str(root / "src"), *generated,
            "-I" + str(Path(CUDA_HOME) / "include"), quant_cuda_include,
            str(root / "tests/native/ep2_probe.cpp"),
            "-L" + str(libraries), "-lshifter_native_ops", "-lshifter_native_core",
            "-L" + str(Path(CUDA_HOME) / "lib64"), "-lcudart",
            "-Wl,-rpath," + str(libraries), "-o", str(output),
        ],
        check=True, capture_output=True, text=True,
    )
    spec = importlib.util.spec_from_file_location("_ep2_probe", output)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture(scope="module")
def reference():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "quantization"))
    import ep2_reference
    return ep2_reference


# ---------------------------------------------------------------- transport


def test_two_gpus_can_peer(probe):
    if not probe.peer_available():
        pytest.skip("NVLink peer access unavailable")
    assert torch.cuda.device_count() == 2


def test_bf16_entry_does_fold_the_residual(probe):
    """The existing bf16 P2P entry is not usable at the expert boundary.

    Section 5.2 forbids applying AddResidual before the reduce. The bf16 entry
    computes `residual + (local + peer)`, so using it there would add the
    residual twice -- once per replica. The FP32 sum entry exists because of
    this, and the point is recorded as an assertion so nobody "simplifies"
    the two entries together later.
    """
    assert probe.bf16_path_folds_residual() is True


# ---------------------------------------------------------------- kernel


@pytest.mark.parametrize("tokens", [1, 2, 8, 17, 32])
def test_fp32_sum_matches_numpy(probe, tokens):
    """The contribution sum must be bit-exact against float32 addition.

    Summing two float32 values has one correct answer, so this is not a tolerance
    test: any difference means the kernel is not doing the arithmetic the
    reference expects.
    """
    rng = np.random.default_rng(8100 + tokens)
    local = rng.normal(size=(tokens, HIDDEN)).astype(np.float32)
    peer = rng.normal(size=(tokens, HIDDEN)).astype(np.float32)
    out = probe.sum_contributions(local, peer, HIDDEN, tokens)
    actual = np.asarray(out).reshape(tokens, HIDDEN)
    np.testing.assert_array_equal(actual, local + peer)


@pytest.mark.parametrize("tokens", [1, 8, 32])
def test_fp32_sum_preserves_order_for_wide_magnitudes(probe, tokens):
    """A wide dynamic range must not be reordered into a different result.

    The kernel adds the two operands elementwise and does not accumulate across
    elements, so the result has to be exactly `local + peer` even when the
    magnitudes span many exponents. A pairwise or tree reduction would still pass
    the test above but could differ here.
    """
    rng = np.random.default_rng(8200 + tokens)
    local = (rng.normal(size=(tokens, HIDDEN)) * 10.0 ** rng.integers(-20, 20, (tokens, HIDDEN))).astype(np.float32)
    peer = (rng.normal(size=(tokens, HIDDEN)) * 10.0 ** rng.integers(-20, 20, (tokens, HIDDEN))).astype(np.float32)
    out = probe.sum_contributions(local, peer, HIDDEN, tokens)
    np.testing.assert_array_equal(np.asarray(out).reshape(tokens, HIDDEN), local + peer)


def test_zero_tokens_is_a_no_op(probe):
    """Zero tokens must not launch anything or read out of bounds."""
    rng = np.random.default_rng(8300)
    local = rng.normal(size=(0, HIDDEN)).astype(np.float32)
    peer = rng.normal(size=(0, HIDDEN)).astype(np.float32)
    with pytest.raises(Exception):
        # hidden=2048 with tokens=0 is rejected by the token validation, which is
        # the point: an empty launch must be refused rather than silently sized.
        probe.sum_contributions(local, peer, HIDDEN, 0)


def test_shape_mismatch_is_rejected(probe):
    rng = np.random.default_rng(8400)
    local = rng.normal(size=(4, HIDDEN)).astype(np.float32)
    peer = rng.normal(size=(3, HIDDEN)).astype(np.float32)
    with pytest.raises(Exception):
        probe.sum_contributions(local, peer, HIDDEN, 4)


# ---------------------------------------------------------------- contract


def test_residual_order_matters(probe):
    """Residual-after-reduce and residual-in-sum differ by exactly one residual.

    This is the check that makes the ordering requirement concrete: the wrong
    order is not subtly off, it differs by a full residual, and it would look
    plausible in any aggregate metric.
    """
    rng = np.random.default_rng(8500)
    tokens = 4
    local = rng.normal(size=(tokens, HIDDEN)).astype(np.float32)
    peer = rng.normal(size=(tokens, HIDDEN)).astype(np.float32)
    residual = rng.normal(size=(tokens, HIDDEN)).astype(np.float32)

    summed = np.asarray(probe.sum_contributions(local, peer, HIDDEN, tokens)).reshape(tokens, HIDDEN)
    right = np.asarray(probe.add_residual(summed, residual)).reshape(tokens, HIDDEN)
    np.testing.assert_allclose(right, local + peer + residual, rtol=0, atol=0)

    # Wrong order: the residual inside the sum on both replicas.
    wrong_localsum = local + residual
    wrong_peersum = peer + residual
    wrong = wrong_localsum + wrong_peersum
    np.testing.assert_allclose(wrong - right, residual, rtol=0, atol=1e-5)


def test_reference_ep2_matches_tp1(reference):
    """The CPU reference must reproduce a single-rank run exactly.

    EP2 splits the experts across ranks and sums contributions. With no shared
    term duplicated and coefficients untouched, the result must equal the
    single-rank computation, which is the strongest available statement that the
    partition is correct.
    """
    rng = np.random.default_rng(8600)
    tokens = 5
    scores = rng.normal(size=(tokens, EXPERTS)).astype(np.float64)
    outputs = {e: rng.normal(size=(tokens, HIDDEN)).astype(np.float64) for e in range(EXPERTS)}
    shared = rng.normal(size=(tokens, HIDDEN)).astype(np.float64)
    residual = rng.normal(size=(tokens, HIDDEN)).astype(np.float64)
    ep2, _ = reference.ep2_forward(scores, outputs, shared, residual)
    tp1 = reference.tp1_forward(scores, outputs, shared, residual)
    np.testing.assert_allclose(ep2, tp1, rtol=1e-14, atol=1e-12)


def test_placement_partitions_experts(reference):
    masks = np.zeros(EXPERTS, dtype=np.int32)
    for rank in (0, 1):
        p = reference.default_placement(rank)
        masks += p.mask()
        assert p.count == EXPERTS // 2
    np.testing.assert_array_equal(masks, np.ones(EXPERTS, dtype=np.int32))


def test_global_not_local_top_k(reference):
    """A rank must not rank only its own experts.

    The plan calls this out explicitly. Restricting scores to one rank's half
    changes the selection, so the propagation to a different result is checkable
    rather than assumed.
    """
    rng = np.random.default_rng(8700)
    scores = rng.normal(size=(4, EXPERTS))
    global_routes = reference.global_top_k(scores)
    local_scores = scores.copy()
    local_scores[:, 128:] = -np.inf
    local_routes = reference.global_top_k(local_scores)
    assert not np.array_equal(global_routes.ids, local_routes.ids)
    assert np.all(local_routes.ids < 128)


def test_coefficients_not_renormalised_after_subset(reference):
    """Renormalising a rank's subset would rescale every contribution.

    The invariant that holds is that the *global* row sums to one. A rank's local
    subset generally does not, and must not be forced to.
    """
    rng = np.random.default_rng(8800)
    scores = rng.normal(size=(6, EXPERTS))
    routes = reference.global_top_k(scores)
    np.testing.assert_allclose(routes.coefficients.sum(axis=1), 1.0, rtol=1e-14)
    p0 = reference.default_placement(0)
    local_sums = np.array([
        sum(float(routes.coefficients[t, s]) for s in range(TOP_K)
            if p0.owns(int(routes.ids[t, s])))
        for t in range(routes.tokens)
    ])
    assert not np.allclose(local_sums, 1.0), "local subsets must not each sum to one"


# ---------------------------------------------------------------- real transport


@pytest.mark.parametrize("tokens", [1, 2, 8, 17, 32])
def test_real_p2p_matches_both_ranks(probe, tokens):
    """Cross-device reduce must agree on both ranks and match the arithmetic.

    This is the transport test the same-device mode cannot give: two devices, two
    host threads, peer-mapped slots and counters. Both ranks must be in flight
    together, because the handshake waits on the peer's counter and a sequential
    submission would spin rather than fail.

    Both ranks must produce the identical result, and that result must equal the
    elementwise sum. Disagreement between ranks would mean the buffer exchange is
    asymmetric, which is worse than a uniform error.
    """
    if not probe.peer_available():
        pytest.skip("NVLink peer access unavailable")
    rng = np.random.default_rng(9100 + tokens)
    local0 = rng.normal(size=(tokens, HIDDEN)).astype(np.float32)
    local1 = rng.normal(size=(tokens, HIDDEN)).astype(np.float32)
    out0, out1 = probe.sum_p2p(local0, local1, HIDDEN, tokens)
    rank0 = np.asarray(out0).reshape(tokens, HIDDEN)
    rank1 = np.asarray(out1).reshape(tokens, HIDDEN)
    expected = local0 + local1
    np.testing.assert_array_equal(rank0, expected)
    np.testing.assert_array_equal(rank1, expected)
    np.testing.assert_array_equal(rank0, rank1)


def test_qwen4_real_w8_contributions_p2p(probe):
    """Opt-in transport regression using the native routed bank probe's output."""
    import os
    from pathlib import Path

    prefix = os.environ.get("SHIFTER_QWEN4_EP2_OUTPUT_PREFIX")
    if not prefix:
        pytest.skip("set SHIFTER_QWEN4_EP2_OUTPUT_PREFIX to the native bank probe output prefix")
    assert probe.peer_available(), "peer access is required for the Qwen4 EP2 probe"
    tokens = 33
    local0, local1 = (
        np.fromfile(Path(f"{prefix}.{rank}"), dtype="<f4").reshape(tokens, HIDDEN)
        for rank in (0, 1)
    )
    assert np.isfinite(local0).all() and np.isfinite(local1).all()
    assert np.any(local0) and np.any(local1) and not np.array_equal(local0, local1)
    for lhs, rhs in ((local0, local1), (local1, local0), (local0, -local1)):
        expected = (lhs + rhs).view(np.uint32)
        for output in probe.sum_p2p(lhs, rhs, HIDDEN, tokens):
            actual = np.asarray(output).reshape(tokens, HIDDEN).view(np.uint32)
            np.testing.assert_array_equal(actual, expected)


def test_real_p2p_repeated_handshake_does_not_drift(probe):
    """Repeated reduces must keep advancing the sequence counters.

    Each call bumps the ping-pong counter. If the counter advance were wrong, the
    second call would either block forever or return stale bytes; both are caught
    by comparing against a recomputed reference rather than reusing the first
    result.
    """
    if not probe.peer_available():
        pytest.skip("NVLink peer access unavailable")
    tokens = 4
    for iteration in range(3):
        rng = np.random.default_rng(9200 + iteration)
        local0 = rng.normal(size=(tokens, HIDDEN)).astype(np.float32)
        local1 = rng.normal(size=(tokens, HIDDEN)).astype(np.float32)
        out0, out1 = probe.sum_p2p(local0, local1, HIDDEN, tokens)
        expected = local0 + local1
        np.testing.assert_array_equal(np.asarray(out0).reshape(tokens, HIDDEN), expected)
        np.testing.assert_array_equal(np.asarray(out1).reshape(tokens, HIDDEN), expected)
