# Support and validation

We support Linux first. CUDA is optional because our portable reference
operations and fitting work without a GPU. Use NumPy for Python and CMake
with a C++17 compiler for native builds.

| Component | Build / runtime scope |
|---|---|
| Portable core | C99 ABI, C++17 implementation; Linux shared/static |
| Python | Python 3.10+; native core bundled by source installation |
| CUDA A8 | SM75+ INT8 tensor-core path (including SM75 CUTLASS fallback) |
| CUDA A16 | BF16 SM80+; FP16 SM75 (and Turing/CUTLASS conversion paths in Shifter-SM75) |
| SHI A4 fallback | SM75+; symmetric A4 operands widened to INT8 or SM75 CUTLASS INT4 |
| SHI A4 E0M3 specialization | Qualified SM120 device and matching specialized binary |
| SQ2-G8A3S1 A4, two products | SM75+ INT8 widening, SM75 CUTLASS INT4, or qualified SM120 E0M3 specialization |

CUDA builds require toolkit 11.0 or newer. Default targets start with SM75/SM80
and SM75 PTX; additional targets are enabled when the toolkit supports them
(SM86, SM89/SM90, SM120a and SM120). The default build includes the SM120a
image before the generic SM120 image. Override `CMAKE_CUDA_ARCHITECTURES`
to select a smaller build. Toolkit 12.8 or newer enables the E0M3 module.
Set `SHIFTER_QUANT_ENABLE_E0M3=OFF` to disable it. The A4 widening path and SM75 CUTLASS paths are
available independently of the E0M3 module. The portable reference build
also supports earlier toolkits.

Standalone CUDA conformance tests were run on an RTX 5090 (CUDA 13.2) and
on RTX 2080 Ti SM75 (CUDA 13.0, `ctest` `3/3` passing)
on Linux x86-64. CUDA linear plans limit K to 65,536 and token tiles to
4,096. K must satisfy the format block geometry. E0M3 requires K divisible
by 64, and the widening path supports other valid K values.

The test suite covers fixed byte fixtures, scalar integer reconstruction,
parameterized family geometry, H512 matrix-reference comparisons, independent
A4/A8 arithmetic, E0M3/widening equivalence, malformed inputs and C/Python numerical
conformance. Native shared/static installation and sanitizer checks exercise
the C ABI.

Model loading/scheduling, calibration-based fitting and other operating
systems/backends are not part of this release's implemented API.
