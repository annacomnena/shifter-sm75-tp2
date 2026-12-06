"""Native model-region agreement with the numerical library's independent plan."""
from pathlib import Path
import importlib.util
import subprocess
import sys
import sysconfig
from types import SimpleNamespace
import numpy as np
import pytest

torch=pytest.importorskip('torch')
native=pytest.importorskip('shifter._cuda')
from shifter_quant import Format,QuantizedTensor
from shifter_quant import _binding as B
from shifter_quant.cuda import Linear
from shifter.weights.adapters.native_artifact.library import encode
pytestmark=pytest.mark.skipif(not torch.cuda.is_available() or not hasattr(native,'initialize_quant_library'),reason='generic native build required')

@pytest.fixture(scope='module')
def probe(tmp_path_factory, quant_cuda_include, native_lib_dir):
    root=Path(__file__).resolve().parents[1];libs=native_lib_dir
    output=tmp_path_factory.mktemp('library-probe')/('_library_probe'+sysconfig.get_config_var('EXT_SUFFIX'))
    includes=subprocess.check_output([sys.executable,'-m','pybind11','--includes'],text=True).split()
    from torch.utils.cpp_extension import CUDA_HOME
    subprocess.run(['c++','-O2','-shared','-std=c++20','-fPIC',*includes,
        '-I'+str(root/'src'),quant_cuda_include,
        '-I'+str(Path(CUDA_HOME)/'include'),str(root/'tests/native/library_probe.cpp'),
        '-L'+str(libs),'-lshifter_native_ops','-lshifter_native_core','-L'+str(Path(CUDA_HOME)/'lib64'),'-lcudart',
        '-Wl,-rpath,'+str(libs),'-o',str(output)],check=True,capture_output=True,text=True)
    spec=importlib.util.spec_from_file_location('_library_probe',output);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

@pytest.mark.parametrize('fmt,passes',[(Format.shi(b,8,2),p) for b in (2,3,4) for p in (1,2,3)]+[(Format.sq(b,16,2,2),1) for b in range(2,7)])
@pytest.mark.parametrize('rotation',[False,True])
def test_model_region_agreement(probe,fmt,passes,rotation):
    rng=np.random.default_rng(431);n,k,t=256,512,17
    info=fmt.info
    q=rng.integers(-(1<<(fmt.base_bits-1)),1<<(fmt.base_bits-1),(n,k),dtype=np.int8)
    groups=rng.integers(-(1<<(info.group_bits-1)) if info.group_signed else 0,
                        (1<<(info.group_bits-int(bool(info.group_signed)))),(n,k//info.group_size),dtype=np.int8)
    tensor=QuantizedTensor.from_codes(q,groups,fmt,scale_out=np.full(n,.03125,np.float32),
        scale_in=np.stack([np.ones(k,np.float32),np.full(k,.75,np.float32)]),segments=[(0,128,0),(128,n,1)],
        signs=rng.choice(np.array([-1,1],np.float32),k) if rotation else None)
    tensor.metadata={'static_clipping':[.75,.875]}
    name,layout,raw=encode(tensor,passes=passes,a8_min_tokens=1,a4_min_tokens=1)
    native=probe.Probe(str(B.lib._name),name,raw,n,k,rotation,t)
    x=torch.from_numpy(rng.normal(size=(t,k)).astype(np.float32)).cuda().bfloat16()
    for phase in ((16,8,4) if fmt.shift_bits==0 else (16,8)):
        with Linear(tensor,activation=f"a{phase}",passes=passes if phase==4 else 1,clipping_factor=None if phase==4 else 1.) as reference:
            scratch=torch.empty(reference.workspace_bytes(t),dtype=torch.uint8,device='cuda')
            expected=torch.empty((t,n),dtype=torch.float32,device='cuda')
            reference.run_device(x.data_ptr(),expected.data_ptr(),t,SimpleNamespace(address=scratch.data_ptr(),nbytes=scratch.numel()),dtype='bfloat16',stream=torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            for mode in (0,1,2,3):
                actual=torch.from_numpy(native.run(x.cpu().view(torch.uint16).numpy(),phase,mode,False)).view(torch.bfloat16).float()
                e=expected if mode!=2 else torch.nn.functional.silu(expected[:,:n//2])*expected[:,n//2:]
                torch.testing.assert_close(actual,e.bfloat16().float().cpu(),rtol=.008,atol=.03125)
            a=native.run(x.cpu().view(torch.uint16).numpy(),phase,0,False)
            b=native.run(x.cpu().view(torch.uint16).numpy(),phase,0,True)
            np.testing.assert_array_equal(a,b)
