"""Exact signed-byte expansion and stable softmax reference invariants."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import sysconfig

import pytest

torch = pytest.importorskip('torch')
native = pytest.importorskip('shifter._cuda')
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def test_int8_codes_scales_and_softmax_reference_identities(
        tmp_path, quant_cuda_include, native_lib_dir):
    pytest.importorskip('pybind11')
    from torch.utils.cpp_extension import CUDA_HOME
    if CUDA_HOME is None:
        pytest.skip('CUDA compiler required')
    root = Path(__file__).resolve().parents[1]
    # `Path(native.__file__).parent` is the extension module's directory, which is
    # one level above the libraries that actually live under cuda/lib, so the probe
    # fails to link. The fixture resolves the real location and skips rather than
    # erroring when the build is absent.
    library = native_lib_dir
    major, minor = torch.cuda.get_device_capability()
    output = tmp_path / ('_int8_value_decode_probe' + sysconfig.get_config_var('EXT_SUFFIX'))
    includes = subprocess.check_output([sys.executable, '-m', 'pybind11', '--includes'], text=True).split()
    subprocess.run([str(Path(CUDA_HOME) / 'bin/nvcc'), '-O3', '-std=c++20',
        f'-arch=sm_{major}{minor}', '-shared', '-Xcompiler=-fPIC',
        '-I' + str(root / 'src'), quant_cuda_include, *includes,
        str(root / 'tests/native/int8_value_decode_probe.cu'),
        '-L' + str(library), '-lshifter_native_core',
        '-Xlinker=-rpath,' + str(library), '-o', str(output)],
        check=True, capture_output=True, text=True)
    spec = importlib.util.spec_from_file_location('_int8_value_decode_probe', output)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.mismatches() == 0
