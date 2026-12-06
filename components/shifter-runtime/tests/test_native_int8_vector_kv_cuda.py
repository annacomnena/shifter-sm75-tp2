"""Whole-vector KV: independent codec/attention oracle and noncontiguous page guards."""
import importlib.util
from pathlib import Path
import subprocess,sys,sysconfig
import numpy as np
import pytest

torch=pytest.importorskip('torch')
native=pytest.importorskip('shifter._cuda')
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')

@pytest.fixture(scope='module')
def probe(tmp_path_factory,native_lib_dir):
    pytest.importorskip('pybind11')
    if not native.device_capabilities(0)['compatible']:
        pytest.skip('compatible native device required')
    from torch.utils.cpp_extension import CUDA_HOME
    root=Path(__file__).resolve().parents[1];library=native_lib_dir
    output=tmp_path_factory.mktemp('int8-vector-kv')/('_int8_vector_kv_probe'+sysconfig.get_config_var('EXT_SUFFIX'))
    inc=subprocess.check_output([sys.executable,'-m','pybind11','--includes'],text=True).split()
    subprocess.run(['c++','-O2','-std=c++20','-shared','-fPIC',*inc,'-I'+str(root/'src'),'-I'+str(Path(CUDA_HOME)/'include'),str(root/'tests/native/int8_vector_kv_probe.cpp'),'-L'+str(library),'-lshifter_native_ops','-lshifter_native_core','-L'+str(Path(CUDA_HOME)/'lib64'),'-lcudart','-Wl,-rpath,'+str(library),'-o',str(output)],check=True,capture_output=True,text=True)
    spec=importlib.util.spec_from_file_location('_int8_vector_kv_probe',output);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def hadamard(x):
    # Independent full-vector butterfly in feature order, FP32 intermediates.
    y=x.float().clone()
    for step in [1,2,4,8,16,32,64,128]:
        blocks=y.reshape(*y.shape[:-1],-1,2,step)
        lo,hi=blocks[...,0,:].clone(),blocks[...,1,:].clone()
        blocks[...,0,:]=lo+hi;blocks[...,1,:]=lo-hi
    return y/16


def encode(x):
    h=hadamard(x);s=(h.abs().amax(-1)/127).half();inv=torch.where(s.float()>0,1/s.float(),0)
    q=(h*inv[...,None]).round().clamp(-127,127).to(torch.int8)
    return q,s


def bits(x):return x.contiguous().view(torch.uint16).numpy()


def inputs(batch,tokens,qh,kh,seed=17):
    g=torch.Generator().manual_seed(seed)
    q=torch.randn(batch,tokens,qh,256,generator=g).bfloat16()
    k=torch.randn(batch,tokens,kh,256,generator=g).bfloat16()
    v=torch.randn(batch,tokens,kh,256,generator=g).bfloat16()
    # Different magnitudes within each row expose accidental G64 quantization.
    k[...,0]*=8;v[...,63]*=8
    return q,k,v


def reference(q,k,v,first=0,valid=None,protect_query=False):
    # Signed integer QK is exact in FP64, followed by the defined scalar scales.
    cq=hadamard(q)
    peaks = cq.abs().topk(2, dim=-1) if protect_query else None
    qs = (peaks.values[..., 1] if protect_query else cq.abs().amax(-1))/127
    qi=(cq*torch.where(qs>0,1/qs,0)[...,None]).round().clamp(-127,127)
    ki,ks=encode(k);vi,vs=encode(v)
    out=torch.zeros_like(q)
    batch,width,qh,_=q.shape;kh=k.shape[2]
    for b in range(batch):
        count=width if valid is None else valid[b]
        if count==0:continue
        for h in range(qh):
            kvh=h//(qh//kh)
            score=(qi[b,:count,h].double()@ki[b,:,kvh].double().T).float()
            score*=qs[b,:count,h,None]*ks[b,None,:,kvh].float()
            if protect_query:
                index = peaks.indices[b, :count, h, 0]
                exact = cq[b, :count, h].gather(-1, index[:, None]).squeeze(-1)
                quantized = qi[b, :count, h].gather(-1, index[:, None]).squeeze(-1)
                residual = exact - quantized * qs[b, :count, h]
                score += residual[:, None] * ki[b, :, kvh].T[index].float() * ks[b, None, :, kvh].float()
            score*=.0625
            visible=torch.arange(k.shape[1])[None,:]<=first+torch.arange(count)[:,None]
            p=score.double().masked_fill(~visible,-torch.inf).softmax(-1)
            values=(vi[b,:,kvh].float()*vs[b,:,kvh,None].float()).half().double()
            out[b,:count,h]=hadamard((p@values).float()).bfloat16()
    return out


@pytest.mark.parametrize('qh,kh',[(16,2),(24,4)])
@pytest.mark.parametrize('tokens',[1,4,9,65,257,769])
def test_vector_codes_attention_and_page_guards(probe,qh,kh,tokens):
    q,k,v=inputs(1,tokens,qh,kh);cache=probe.Cache(qh,kh,tokens+64,1)
    actual=torch.from_numpy(cache.run(bits(q),bits(k),bits(v),0,tokens,[tokens],False)).view(torch.bfloat16)
    snap=cache.snapshot();assert snap['guards']
    for name,x in [('k',k),('v',v)]:
        codes,scales=encode(x)
        assert torch.equal(torch.from_numpy(snap[name])[:,:tokens],codes)
        assert torch.equal(torch.from_numpy(snap[name+'s']).view(torch.float16)[:,:tokens],scales)
    expected=reference(q,k,v)
    if tokens==769:
        cached=torch.from_numpy(cache.run(bits(q),bits(k),bits(v),0,tokens,[tokens],True)).view(torch.bfloat16)
        torch.testing.assert_close(cached.float(),expected.float(),rtol=.015,atol=.008)
    relative=(actual.float()-expected.float()).norm()/expected.float().norm().clamp_min(1e-12)
    assert relative<.003,relative.item()
    torch.testing.assert_close(actual.float(),expected.float(),rtol=.015,atol=.008)


@pytest.mark.parametrize('tokens',[1,4,16])
@pytest.mark.parametrize('qh,kh',[(16,2),(24,4)])
def test_masked_multi_sequence_rows_and_guards(probe,tokens,qh,kh):
    q,k,v=inputs(2,tokens,qh,kh);valid=[tokens,max(0,tokens-3)];cache=probe.Cache(qh,kh,128,2)
    actual=torch.from_numpy(cache.run(bits(q),bits(k),bits(v),0,tokens,valid,False)).view(torch.bfloat16)
    expected=reference(q,k,v,valid=valid)
    assert cache.snapshot()['guards']
    assert torch.count_nonzero(actual[1,valid[1]:])==0
    torch.testing.assert_close(actual.float(),expected.float(),rtol=.015,atol=.008)


def test_cached_continuation_matches_persistent_vector_oracle(probe):
    q,k,v=inputs(1,70,16,2);cache=probe.Cache(16,2,192,1)
    cache.run(bits(q[:,:65]),bits(k[:,:65]),bits(v[:,:65]),0,65,[65],False)
    # Append the next five rows, then exercise the separate cached entry point.
    cache.run(bits(q[:,65:]),bits(k[:,65:]),bits(v[:,65:]),65,5,[5],False)
    actual=torch.from_numpy(cache.run(bits(q[:,65:]),bits(k[:,65:]),bits(v[:,65:]),65,5,[5],True)).view(torch.bfloat16)
    expected=reference(q[:,65:],k,v,first=65)
    assert cache.snapshot()['guards']
    torch.testing.assert_close(actual.float(),expected.float(),rtol=.015,atol=.008)


@pytest.mark.parametrize('amplitude',[0.,1e-12])
@pytest.mark.parametrize('width',[9,769])
def test_zero_and_underflow_are_finite_zero_codes(probe,amplitude,width):
    q,k,v=inputs(1,width,16,2);q*=amplitude;k*=amplitude;v*=amplitude;cache=probe.Cache(16,2,width+64,1)
    result=torch.from_numpy(cache.run(bits(q),bits(k),bits(v),0,width,[width],False)).view(torch.bfloat16)
    snap=cache.snapshot();assert snap['guards'];assert torch.count_nonzero(result)==0
    for name in ['k','v','ks','vs']:assert np.count_nonzero(snap[name][:,:width])==0


@pytest.mark.parametrize('qh,kh',[(16,2),(24,4)])
def test_tiled_continuation_unaligned_prefix_and_partial_query_tile(probe,qh,kh):
    # Exercise the specialized tiled append and read-only entries with an
    # unaligned page frontier and a final query tile that is not completely live.
    first,width=67,273
    q,k,v=inputs(1,first+width,qh,kh,seed=51)
    cache=probe.Cache(qh,kh,512,1)
    cache.run(bits(q[:,:first]),bits(k[:,:first]),bits(v[:,:first]),0,first,[first],False)
    appended=torch.from_numpy(cache.run(bits(q[:,first:]),bits(k[:,first:]),bits(v[:,first:]),first,width,[width],False)).view(torch.bfloat16)
    cached=torch.from_numpy(cache.run(bits(q[:,first:]),bits(k[:,first:]),bits(v[:,first:]),first,width,[width],True)).view(torch.bfloat16)
    expected=reference(q[:,first:],k,v,first=first)
    assert cache.snapshot()['guards']
    torch.testing.assert_close(appended.float(),expected.float(),rtol=.015,atol=.008)
    torch.testing.assert_close(cached.float(),expected.float(),rtol=.015,atol=.008)
    torch.testing.assert_close(appended,cached,rtol=0,atol=0)


def test_wide_tiled_masked_query_tail_is_zero(probe):
    width,live=769,743
    q,k,v=inputs(1,width,16,2,seed=79)
    cache=probe.Cache(16,2,width+64,1)
    actual=torch.from_numpy(cache.run(bits(q),bits(k),bits(v),0,width,[live],False)).view(torch.bfloat16)
    expected=reference(q,k,v,valid=[live])
    assert cache.snapshot()['guards']
    assert torch.count_nonzero(actual[:,live:])==0
    torch.testing.assert_close(actual.float(),expected.float(),rtol=.015,atol=.008)


@pytest.mark.parametrize('qh,kh',[(16,2),(24,4)])
@pytest.mark.parametrize('sms',[80,170])
def test_split_workspace_interval_bounds_every_query_extent(probe,qh,kh,sms):
    # Target counts can decrease across tile boundaries; sizing only at the
    # largest query width must not under-allocate an earlier captured shape.
    capacity=262144
    whole=probe.workspace_bytes(qh,kh,1,1025,capacity,sms)
    individual=[probe.workspace_bytes(qh,kh,n,n,capacity,sms) for n in range(1,1026)]
    assert whole>=max(individual)
    if qh==24 and sms==170:
        earlier=probe.workspace_bytes(qh,kh,1,769,capacity,sms)
        assert earlier>individual[768]


@pytest.mark.parametrize('heads',[16,24])
@pytest.mark.parametrize('sms',[80,170])
def test_expanded_splits_are_bounded_and_amortized(probe,heads,sms):
    for width in [257,511,512,769,1024,1025]:
        previous=0
        for visible in [1,512,8192,65536,106495,106496,131072,262144]:
            capacity,target,compact,active=probe.partition(heads,width,262144,sms,visible)
            assert previous<=active<=capacity<=target
            if visible<target*8192:
                assert active<=compact
            previous=active


def test_saturated_ada_prefill_avoids_extra_split_workspace(probe):
    context = 262144
    # 496 CTAs fill 97% of four waves on 128 SMs.
    assert probe.partition(16, 3968, context, 128, context) == (1, 1, 1, 1)
    assert probe.workspace_bytes(16, 2, 1, 4096, context, 128) < 256 * 1024**2


@pytest.mark.parametrize('cached,batch,width', [(False, 2, 4), (True, 1, 15)])
def test_protected_query_preserves_peak_and_kv_codes(probe, cached, batch, width):
    q, k, v = inputs(batch, 65 + width, 16, 2)
    # Force a peak above the rest in the rotated basis at a nontrivial K tile offset.
    peak = torch.zeros(256)
    peak[137] = 16
    q = (q.float() + hadamard(peak)).bfloat16()
    cache = probe.Cache(16, 2, 192, batch)
    for first in range(0, 65, 8):
        end = min(first + 8, 65)
        cache.run(bits(q[:, first:end]), bits(k[:, first:end]), bits(v[:, first:end]),
                  first, end-first, [end-first]*batch, False)
    operands = (bits(q[:, 65:]), bits(k[:, 65:]), bits(v[:, 65:]), 65, width, [width]*batch)
    plain = cache.run(*operands, False)
    before = cache.snapshot()
    actual = cache.run(*operands, cached, True)
    after = cache.snapshot()
    assert before['guards'] and after['guards']
    for field in ('k', 'v', 'ks', 'vs'):
        np.testing.assert_array_equal(after[field], before[field])
    assert not np.array_equal(actual, plain)
    expected = reference(q[:, 65:], k, v, first=65, protect_query=True)
    torch.testing.assert_close(
        torch.from_numpy(actual).view(torch.bfloat16).float(), expected.float(), rtol=.015, atol=.008,
    )
