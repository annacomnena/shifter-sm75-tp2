"""Local test bootstrap.

`shifter._cuda` is produced by the build tree rather than installed, so the
extension is attached to the package here. `quant_cuda_include` points at
the header-only packing layer that the probe sources include; it lives in
shifter-quant rather than shifter-runtime, which is why it is shared
through this fixture instead of an include path inside the component.
"""
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
for _entry in (
    _REPO / "build-sm75",
    _REPO / "components" / "shifter-runtime" / "src",
    _REPO / "components" / "shifter-quant" / "python",
):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

try:
    import _cuda  # noqa: F401
    import shifter

    shifter._cuda = _cuda
    sys.modules["shifter._cuda"] = _cuda
except ImportError:  # a build tree is not present; individual tests skip
    pass

import pytest


@pytest.fixture(scope="session")
def quant_cuda_include() -> str:
    return "-I" + str(_REPO / "components" / "shifter-quant" / "include")


# The build tree places its shared libraries under cuda/lib and its generated
# headers under cuda/generated. The probe fixture compiles with whichever
# nvcc CUDA_HOME selects, and CUDA 13 rejects an ambiguous __half construction
# in shifter-quant's convert.cuh, so the session defaults CUDA_HOME to the
# toolchain the main build used.
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-13.0")
os.environ.setdefault("SHIFTER_NATIVE_BUILD_DIR", str(_REPO / "build-sm75" / "cuda"))
