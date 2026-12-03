# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
import shifter_quant as sq
from shifter_quant import _binding as B
from shifter_quant.cuda import Linear, DeviceBuffer, available

pytestmark = pytest.mark.skipif(
    not available(), reason="CUDA backend/device unavailable"
)


def weights(codec="shi4-g8-v1", n=24, k=512, rotated=True):
    rng = np.random.default_rng(42)
    info = B.CODECS[codec][1]
    q = rng.integers(
        -(1 << (info.base_bits - 1)), 1 << (info.base_bits - 1), (n, k), dtype=np.int8
    )
    low = -(1 << (info.group_bits - 1)) if info.group_signed else 0
    high = (1 << (info.group_bits - int(info.group_signed))) - 1
    r = rng.integers(
        low,
        high + 1,
        (n, k // info.group_size if info.group_bits else 0),
        dtype=np.int8,
    )
    signs = rng.integers(0, 2, k, dtype=np.int8) * 2 - 1 if rotated else None
    return sq.QuantizedTensor.from_codes(
        q,
        r,
        codec,
        signs=signs,
        scale_out=np.full(n, 0.125, np.float32),
        scale_in=np.where(np.arange(k) % 3, 0.5, 1)[None, :],
    )


def zvalue(w, x):
    z = x if w.signs is None else sq.hadamard(x, w.signs)
    return z * B.expand_bf16(w.scale_in[0])


def qactivation(z, levels, clip=1, cap=0):
    z = z.copy()
    residual = np.zeros_like(z)
    if cap:
        for row in range(len(z)):
            threshold = np.float32(6) * np.sqrt(np.mean(z[row] ** 2, dtype=np.float32))
            indices = np.flatnonzero(np.abs(z[row]) > threshold)
            selected = indices[np.lexsort((indices, -np.abs(z[row, indices])))[:cap]]
            residual[row, selected] = z[row, selected]
            z[row, selected] = 0
    scale = np.maximum(
        np.abs(z).max(axis=1) * np.float32(clip) / np.float32(levels), np.float32(1e-30)
    )
    q = np.clip(np.rint(z / scale[:, None]), -levels, levels).astype(np.int32)
    return q, scale, residual


@pytest.mark.parametrize("codec", sq.codecs())
def test_integer_profile(codec):
    w = weights(codec)
    x = np.random.default_rng(7).normal(size=(3, 512)).astype(np.float32)
    z = zvalue(w, x)
    a, scale, _ = qactivation(z, 127)
    expected = (
        (a @ w.decode_operands().astype(np.int32).T).astype(np.float32)
        * scale[:, None]
        * B.expand_bf16(w.scale_out)
    )
    with Linear(w, activation="a8") as plan:
        np.testing.assert_allclose(plan(x), expected, rtol=4e-5, atol=4e-4)
        assert plan.info["activation"] == "a8"


@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 7])
def test_plain_int4_compact_matches_blas(tokens):
    w = weights(sq.Format.shi(4, group=1, correction_bits=0), n=25)
    x = np.random.default_rng(13).normal(size=(tokens, 512)).astype(np.float32)
    with Linear(w, activation="a8") as compact, Linear(w, activation="a8", implementation="blas") as blas:
        assert compact.execution(tokens) == "compact-int8-channel-v1"
        np.testing.assert_array_equal(compact(x), blas(x))


@pytest.mark.parametrize("tokens", [1, 2, 4, 5, 8, 9, 17, 32, 128, 257, 2048, 8192])
def test_shapes_and_double_equivalence(tokens):
    w = weights(n=16)
    x = np.random.default_rng(8).normal(size=(tokens, 512)).astype(np.float32)
    z = zvalue(w, x)
    q, r = w.codes()
    base = np.clip(q.astype(np.int32), -7, 7)
    correction = np.clip(r.astype(np.int32), -7, 7)
    a, sa, _ = qactivation(z, 7, 0.875)
    summed = z.reshape(tokens, 64, 8).sum(axis=2, dtype=np.float32)
    ac, sc, _ = qactivation(summed, 7, 0.875)
    expected = (
        16 * (a @ base.T).astype(np.float32) * sa[:, None]
        + (ac @ correction.T).astype(np.float32) * sc[:, None]
    ) * B.expand_bf16(w.scale_out)
    with Linear(
        w, activation="a4", clipping_factor=0.875, implementation="int8", passes=2
    ) as widened:
        y = widened(x)
        np.testing.assert_allclose(y, expected, rtol=5e-5, atol=5e-4)
    with Linear(w, activation="a4", clipping_factor=0.875, passes=2) as native:
        fast = native(x)
        np.testing.assert_allclose(fast, y, rtol=5e-5, atol=5e-4)
        assert native.info["implementation"] in (
            "e0m3-double-v1",
            "sm75-s4-double-v1",
            "int8-widened-double-a4-v1",
        )


@pytest.mark.parametrize("cap", [0, 1, 4, 64])
def test_protection_and_a16(cap):
    w = weights(rotated=False)
    x = np.random.default_rng(1).normal(size=(5, 512)).astype(np.float32)
    x[:, 12] = 100
    x[:, 45] = -80
    z = zvalue(w, x)
    a, scale, residual = qactivation(z, 127, cap=cap)
    p = w.decode_operands().astype(np.int32)
    expected = (
        (a @ p.T).astype(np.float32) * scale[:, None]
        + residual @ p.astype(np.float32).T
    ) * B.expand_bf16(w.scale_out)
    with Linear(w, activation="a8", protection_cap=cap) as plan:
        np.testing.assert_allclose(plan(x), expected, rtol=5e-5, atol=0.002)
    with Linear(w, activation="a16") as plan:
        zhalf = (
            z.astype(np.float16).astype(np.float32)
            if plan.info["architecture"].startswith("sm_7")
            else B.expand_bf16(B.bf16_words(z))
        )
        expected16 = (zhalf @ p.astype(np.float32).T) * B.expand_bf16(w.scale_out)
        np.testing.assert_allclose(plan(x), expected16, rtol=5e-5, atol=0.002)


def test_device_pointers_and_lifetime():
    w = weights("sq5-g16-a2s2-msb-v1")
    x = np.ones((7, 512), np.float32)
    with (
        Linear(w) as plan,
        DeviceBuffer(x.nbytes) as source,
        DeviceBuffer(7 * 24 * 4) as dest,
        DeviceBuffer(plan.workspace_bytes(7)) as scratch,
    ):
        source.upload(x)
        plan.run_device(source.address, dest.address, 7, scratch)
        np.testing.assert_allclose(dest.download((7, 24)), plan(x), rtol=0, atol=0)
    with pytest.raises(ValueError):
        plan(x)


@pytest.mark.parametrize("codec", sq.codecs())
def test_gpu_fitting(codec):
    x = np.random.default_rng(5).normal(size=(3, 512)).astype(np.float32)
    a = sq.quantize(x, codec, device="cuda", iterations=1)
    b = sq.quantize(x, codec, device="cuda", iterations=1)
    np.testing.assert_array_equal(a.data, b.data)
    assert np.linalg.norm(a.dequantize() - x) / np.linalg.norm(x) < 0.4


@pytest.mark.parametrize("activation", ("a4", "a8", "a16"))
def test_stream_and_graph_capture(activation):
    import ctypes as C

    w = weights(n=16)
    x = np.random.default_rng(33).normal(size=(9, 512)).astype(np.float32)
    stream, graph, executable = C.c_void_p(), C.c_void_p(), C.c_void_p()
    make = B.signature("cudaStreamCreateWithFlags", [C.POINTER(C.c_void_p), C.c_uint])
    begin = B.signature("cudaStreamBeginCapture", [C.c_void_p, C.c_int])
    end = B.signature("cudaStreamEndCapture", [C.c_void_p, C.POINTER(C.c_void_p)])
    instantiate = B.signature(
        "cudaGraphInstantiateWithFlags",
        [C.POINTER(C.c_void_p), C.c_void_p, C.c_ulonglong],
    )
    launch = B.signature("cudaGraphLaunch", [C.c_void_p, C.c_void_p])
    sync = B.signature("cudaStreamSynchronize", [C.c_void_p])
    destroy = B.signature("cudaStreamDestroy", [C.c_void_p])
    destroy_graph = B.signature("cudaGraphDestroy", [C.c_void_p])
    destroy_exec = B.signature("cudaGraphExecDestroy", [C.c_void_p])
    B.check(make(C.byref(stream), 1))
    try:
        with (
            Linear(w, activation=activation) as plan,
            DeviceBuffer(x.nbytes, device=0) as src,
            DeviceBuffer(9 * 16 * 4, device=0) as dst,
            DeviceBuffer(plan.workspace_bytes(9), device=0) as scratch,
        ):
            src.upload(x)
            expected = plan(x)
            plan.run_device(src.address, dst.address, 9, scratch, stream=stream.value)
            B.check(sync(stream))
            B.check(begin(stream, 0))
            plan.run_device(src.address, dst.address, 9, scratch, stream=stream.value)
            B.check(end(stream, C.byref(graph)))
            B.check(instantiate(C.byref(executable), graph, 0))
            B.check(launch(executable, stream))
            B.check(sync(stream))
            np.testing.assert_allclose(
                dst.download((9, 16)), expected, rtol=5e-5, atol=0.002
            )
    finally:
        if executable.value:
            destroy_exec(executable)
        if graph.value:
            destroy_graph(graph)
        destroy(stream)


def test_device_buffer_validation():
    with (
        Linear(weights(n=16)) as plan,
        DeviceBuffer(9 * 512 * 4) as src,
        DeviceBuffer(9 * 16 * 4) as dst,
        DeviceBuffer(plan.workspace_bytes(9) + 256) as scratch,
    ):
        with pytest.raises(ValueError):
            plan.run_device(src.address, src.address, 9, scratch)
        with pytest.raises(ValueError):
            plan.run_device(src.address, dst.address + 1, 9, scratch)
        import ctypes as C

        with pytest.raises(ValueError):
            B.check(
                __import__("shifter_quant.cuda", fromlist=["_run"])._run(
                    plan._handle,
                    src.address,
                    0,
                    9,
                    dst.address,
                    scratch.address + 1,
                    scratch.nbytes - 1,
                    0,
                )
            )


@pytest.mark.parametrize("codec", (*sq.codecs(), sq.Format.shi(3, 8)))
@pytest.mark.parametrize("activation", ("a8", "a16"))
@pytest.mark.parametrize("tokens", (1, 2, 4))
def test_compact_matches_blas(codec, activation, tokens):
    w = weights(codec, n=19)
    x = np.random.default_rng(9).normal(size=(tokens, 512)).astype(np.float32)
    with (
        Linear(w, activation=activation, implementation="blas") as ref,
        Linear(w, activation=activation, implementation="compact") as compact,
    ):
        np.testing.assert_allclose(compact(x), ref(x), rtol=5e-5, atol=0.002)
        assert compact.workspace_bytes(tokens) < ref.workspace_bytes(tokens)
        assert compact.execution(tokens).startswith("compact-")
        with pytest.raises(ValueError):
            compact.workspace_bytes(5)


@pytest.mark.parametrize("codec", (sq.Format.sq(4, 8, 1, 1), sq.Format(4, 1, 0)))
@pytest.mark.parametrize("tokens", (5, 8, 9))
def test_packed_int8_proposal_batches_match_blas(codec, tokens):
    w = weights(codec, n=19)
    x = np.random.default_rng(9).normal(size=(tokens, 512)).astype(np.float32)
    with Linear(w, activation="a8") as selected, Linear(w, activation="a8", implementation="blas") as ref:
        np.testing.assert_allclose(selected(x), ref(x), rtol=5e-5, atol=0.002)
        if tokens <= 8:
            assert selected.execution(tokens).startswith("compact-")
            assert selected.workspace_bytes(tokens) < ref.workspace_bytes(tokens)
        else:
            # Above the compact width the selected plan and the blas reference both
            # run channel-scaled INT8. SM75 selects a CUTLASS schedule while
            # SM8x/SM12x select the cuBLAS path, so compare the family, not the
            # backend name.
            assert selected.execution(tokens).endswith("-int8-channel-v1")
            assert ref.execution(tokens).endswith("-int8-channel-v1")


@pytest.mark.parametrize("cap", (1, 16, 64))
def test_compact_outlier_protection(cap):
    w = weights(n=19, rotated=False)
    x = np.random.default_rng(19).normal(size=(3, 512)).astype(np.float32)
    x[:, 3] = 100
    x[:, 7] = -80
    with (
        Linear(w, activation="a8", protection_cap=cap, implementation="blas") as ref,
        Linear(
            w, activation="a8", protection_cap=cap, implementation="compact"
        ) as compact,
    ):
        np.testing.assert_allclose(compact(x), ref(x), rtol=5e-5, atol=0.002)


@pytest.mark.parametrize("activation", ("a4", "a8", "a16"))
@pytest.mark.parametrize("tokens", (3, 17))
def test_multiple_input_scale_domains(activation, tokens):
    original = weights(n=19)
    q, r = original.codes()
    ci = np.stack(
        [np.where(np.arange(512) % 3, 0.5, 1), np.where(np.arange(512) % 2, 0.25, 2)]
    ).astype(np.float32)
    w = sq.QuantizedTensor.from_codes(
        q,
        r,
        original.codec,
        scale_in=ci,
        scale_out=B.expand_bf16(original.scale_out),
        segments=[(0, 7, 0), (7, 19, 1)],
        signs=original.signs,
    )
    x = np.random.default_rng(92).normal(size=(tokens, 512)).astype(np.float32)
    pieces = []
    for a, b, domain in w.segments:
        sub = sq.QuantizedTensor.from_codes(
            q[a:b],
            r[a:b],
            original.codec,
            scale_in=ci[domain : domain + 1],
            scale_out=B.expand_bf16(w.scale_out[a:b]),
            signs=w.signs,
        )
        with Linear(sub, activation=activation, passes=3) as part:
            pieces.append(part(x))
    with Linear(w, activation=activation, passes=3) as plan:
        np.testing.assert_allclose(
            plan(x), np.concatenate(pieces, axis=-1), rtol=5e-5, atol=0.002
        )
