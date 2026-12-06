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


@pytest.fixture(scope="session")
def native_lib_dir():
    """Directory holding the native shared libraries, for probe link lines.

    `shifter._cuda` is an extension module at the build root, but its libraries are
    built under cuda/lib. Taking `Path(native.__file__).parent` therefore points one
    level too high and the probe fails to link -- reported as an error rather than
    a skip. The build directory is the source of truth, so derive the library
    location from it and fall back to the extension's own directory.
    """
    from pathlib import Path
    import shifter._cuda as native

    build = os.environ.get("SHIFTER_NATIVE_BUILD_DIR")
    candidates = []
    if build:
        candidates.append(Path(build) / "lib")
    candidates.append(Path(native.__file__).parent)
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("libshifter_native_core*")):
            return candidate
    pytest.skip(f"no native library directory among {[str(c) for c in candidates]}")


@pytest.fixture(scope="session")
def quant_cuda_sdk() -> str:
    """The shifter-quant include directory, for probes that build against it.

    Its consumers are the SM120a folded-preparation probes, which skip on this
    machine anyway. Without the fixture those tests error during setup rather
    than skip, which reports as a failure instead of "not applicable here".
    """
    path = _REPO / "components" / "shifter-quant" / "include"
    if not path.is_dir():
        pytest.skip(f"shifter-quant headers not present at {path}")
    return str(path)


# The build tree places its shared libraries under cuda/lib and its generated
# headers under cuda/generated. The probe fixture compiles with whichever
# nvcc CUDA_HOME selects, and CUDA 13 rejects an ambiguous __half construction
# in shifter-quant's convert.cuh, so the session defaults CUDA_HOME to the
# toolchain the main build used.
import os

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-13.0")
os.environ.setdefault("SHIFTER_NATIVE_BUILD_DIR", str(_REPO / "build-sm75" / "cuda"))
