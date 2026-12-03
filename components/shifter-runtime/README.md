# Shifter Engine

We use architecture recipes in Shifter Engine to run quantized language models.
Each recipe prepares model weights, numerical kernels, and sequence state. We
handle scheduling, generation policy, streaming, and cancellation in the engine.

The native CUDA recipes serve Shifter GGUF checkpoints for Qwen3.5 Dense and
Qwen3.5 MoE. The model repository supplies the canonical GGUF. Use Shifter
for inference. Stock llama.cpp cannot load these files yet.

## Supported serving

We support single-GPU desktop/workstation inference and, in **Shifter-SM75**, two-GPU NVLink/P2P Tensor Parallelism (`TP=2`) for dense Qwen3.5 (`qwen3_5`) checkpoints. Our serving recipes use BF16 and integer activation profiles. Qwen defaults to full-head rotated INT8 KV with query protection. Plain rotated INT8 and BF16 are also available. All model weights (or per-rank shards in `TP=2`) and request state must fit the target GPU memory budget.

### SM75 (Turing) and Dual-GPU `TP=2` Execution

- **SM75 port (`CMAKE_CUDA_ARCHITECTURES=75`)**: Adapts shared-memory-bound GDN chunked recurrence and causal attention paths to Turing's `64 KiB` opt-in SMEM limit, wires CUTLASS 4.2.1 SM75 Tensor Core INT4/INT8 GEMM primitives (`sm75_cutlass`), and tracks per-device `cudaFuncSetAttribute` dynamic SMEM configuration in `prepare_shared()`.
- **Weight & topology sharding (`tp_shard`)**: `shard_definition_tp` and `materialize_tp_shard` split dense Qwen3.5 parameters into two GPU shards (`RowSlice` for packed Attention/GDN/FFN input projections, `GdnConvSlice` `[4, 10240] -> [4, 5120]`, `ColSlice` including `high_bytes` and `H512`/`Balanced` scale planes for `attention/output`, `gdn/output`, `mlp/down`), uploading only each rank's shard to its GPU.
- **Halved TP=2 kernel geometries**: Attention maps `24/4` heads (`CausalD256H24Kv4`) to `12/2` heads (`CausalD256H12Kv2`); GDN maps `16/48` heads to `8/24` heads (`control`, `gdn_input`, `replay/fold` `48x24`, `pquant_a1s1_pair`, and `split_bf16_features` for MTP).
- **NVLink P2P AllReduce & concurrency**: Uses bidirectional `cudaDeviceEnablePeerAccess`, monotonic `sys` acquire/release sequence counters (`st.release.sys.global.u64` / `ld.acquire.sys.global.u64`), and ping-pong buffers (`p2p_allreduce_residual_bf16`) that replay safely inside CUDA Graphs, driven concurrently across Rank 0 and a persistent Rank 1 worker thread.

Serving models use Shifter weights or their declared BF16 tensors. The SM120a
E0M3 path uses the block-scaled FP4 instruction primitive for integer SHI
products.

## Standalone Engine installation

For the Shifter launcher, follow the [main installation guide](../../docs/install.md).
Use a separate Python environment for standalone builds because both Engine
builds use the `shifter-runtime` distribution name and the `shifter-runtime` command.

With one locally built Linux CUDA 13 wheel per component in `./wheels`, install
the local files directly on a machine with a compatible NVIDIA driver:

```bash
engine=(./wheels/shifter_runtime-*.whl)
python -m pip install ./wheels/shifter_quant-*.whl "${engine[0]}[cuda]"
```

The CUDA extra installs NVIDIA's runtime and cuBLAS packages. Default CUDA
serving runs without PyTorch or Triton.
The engine wheel finds its native libraries relative to its installed location. Use a Python environment
with a C++ runtime compatible with the wheel's build toolchain. Conda
environments may need an updated `libstdc++` runtime within the environment.

### Building from source

Python 3.10 or later is required. A CUDA source build uses a compatible CUDA
toolkit and the standalone `shifter-quant` library.
We use the same dense and MoE model recipes across GPUs in our native CUDA backend.
The portable build defaults to SM80 binary code plus forward-compatible PTX.
Everything from SM75 (Turing) upward builds: BF16 tensor cores and `cp.async`
need SM80, so SM75 uses FP16 conversion and plain vector loads instead of
`cp.async`, plus the CUTLASS INT4/INT8 schedules. Kernel selection follows
compiled capabilities, including TMA, block-scaled FP8 MMA and the optional
Blackwell E0M3 implementation; those stay off for an SM75 target.

In an environment with the build prerequisites installed:

```sh
python -m pip install scikit-build-core pybind11 ninja
python -m pip install '.[cuda,test]' --no-build-isolation \
  -Ccmake.define.SHIFTER_BUILD_CUDA=ON
```

CUDA builds also need the matching Shifter Quant CUDA source headers. CMake
looks in a sibling `shifter-quant` checkout and the build Python environment.
For a separate checkout, CMake install, or isolated build environment, pass
`-Ccmake.define.SHIFTER_QUANT_CUDA_INCLUDE_DIR=/path/to/include`.

For a deployment-specific binary, set the standard CMake architecture option,
for example `-Ccmake.define.CMAKE_CUDA_ARCHITECTURES=75` for SM75 (RTX 2080 Ti),
`-Ccmake.define.CMAKE_CUDA_ARCHITECTURES=86` for SM86, or
`-Ccmake.define.CMAKE_CUDA_ARCHITECTURES=120a` for the optimized Blackwell path.
A semicolon-separated target list builds a fat binary; shared host dispatch uses
the feature set supported by every target. This is a build setting, not a change
to the model recipe. Installed metadata records actual real/PTX targets and
selected features, and checks device compatibility before loading weights.
Use separate deployment builds to retain each target's available instructions.
Use `86` for RTX 3090 and A6000, `89` for RTX 4090, and `120a` for the
optimized RTX 50 build.

CUDA builds that include an SM8x target compile the shared signed INT4 kernels.
CMake downloads and verifies the pinned CUTLASS 4.2.1 archive on first configure.
For an offline build, pass
`-Ccmake.define.SHIFTER_NATIVE_CUTLASS_INCLUDE_DIR=/path/to/cutlass-4.2.1/include`.

For a portable Blackwell build covering SM100a, SM103a, SM110a, generic SM120,
and SM121a, build on the deployment host with the following settings.

```sh
python -m pip install '.[cuda,test]' --no-build-isolation \
  -Ccmake.define.SHIFTER_BUILD_CUDA=ON \
  '-Ccmake.define.CMAKE_CUDA_ARCHITECTURES=100a-real;103a-real;110a-real;120-real;121a-real'
```

CUDA model execution keeps MoE expert weights on the GPU. A model and its
request state must fit the device memory budget. Linux builds accept x86-64
and AArch64 hosts. The installed binary must match the host CPU architecture.
The portable target list disables patched E0M3. An explicit E0M3 prefill
request falls back to packed A8 with a warning on a compatible portable build.
Use a dedicated SM120a build for native E0M3.

The portable backend uses stream ordering when programmatic dependent launch is
unavailable, and regular asynchronous-copy BF16 MMA when TMA is unavailable.
On qualified SM8x builds, signed SHI products can use native signed INT4 MMA.
The recipe reports the prefill policy and any compatibility fallback during preparation.

The native CUDA build requires a C++20 compiler, CUDA 13.2, and CMake 3.28 or later.
A build without `SHIFTER_BUILD_CUDA=ON` supports metadata inspection and configuration
but does not provide CUDA model execution.

## GGML-style SQ GGUF

The native CUDA recipe accepts Shifter GGUF v0.1
(`shifter-ggml-0.1`) for the dense SQ and INT8 profiles and the mapped
Qwen SQ and SHI4 profiles. Use the same `shifter-runtime serve` command as
for other Shifter GGUFs. This file uses standard Qwen model and tokenizer
metadata, Shifter-owned file type IDs, and explicit per-projection scale and
Hadamard companions. It can also carry one native NextN block, which enables
MTP3 by default. The block can reuse the model embedding and LM head.

The loader reconstructs native projection views from the GGUF directory.
SQ weights stay compact. Direct CUDA preparation can assemble packed banks
from several GGUF ranges, including when reversing Qwen head layouts.
Width conversion such as restoring a sign-extended SQ4 domain uses CPU
preparation. Both routes feed the same recipe. The prepared cache remains
optional and can be rebuilt from the GGUF alone.

The v0.1 profiles cover dense and routed Qwen3.5 with optional bundled
MTP. Use a checkpoint from the [supported model list](../../README.md#requirements-and-supported-models).

## Model inspection and recipe selection

```sh
shifter-runtime inspect model.gguf
shifter-runtime recipes list --model model.gguf
shifter-runtime profiles list --model model.gguf --directory /path/to/profiles
```

Inspection reads the portable model contract and tensor descriptors without
uploading model weights. Recipe listing reports matching declarations; actual
preparation checks numerical policy, software and resource compatibility. Installed
native-component declarations are compared with driver-reported device capabilities
without importing the native binary or creating a CUDA context. Binary compatibility
is reported separately from pending model numerical/geometry/resource checks.

Bundled recipes:

- `shifter/qwen3_5/cuda`
- `shifter/qwen3_5_moe/cuda`

The `cuda` recipe type prepares native C++/CUDA execution and owns its
device buffers. Model-specific region bindings follow the recipe architecture
folders. Reusable region compositions live under `shared/`.

```text
recipes/
  types/cuda/             # batch translation, synchronization, lifecycle
  shifter/
    qwen3_5/cuda.py        # dense recipe
    qwen3_5_moe/cuda.py    # MoE recipe
regions/
  shared/cuda/          # reusable composition and MLP bindings
  shifter/
    qwen3_5/                    # attention/GDN bindings and specialized SHI MLP
    qwen3_5_moe/                # MoE composition reusing compatible Qwen regions
kernels/                        # narrow numerical operations
```

A region belongs in an architecture folder when it depends on that architecture's
state or dataflow. Shared implementations are imported and composed rather than
copied. Backend-specific files distinguish implementations of the same region.

Portable model reading belongs to this engine. The numerical `shifter-quant`
library operates on quantized tensors and device buffers independently of the
model container. The engine calls its C ABI for parameterized projections and
compiles its CUDA source headers into the existing native launch targets for
packed projections and fused kernels. Recipes select the arithmetic and
implementation and own the CUDA stream, workspace, and graph lifecycle.

## Shifter GGUF checkpoints

Shifter reads typed tensor blocks and numerical companions directly from the
GGUF directory. Mapped profiles also describe logical projections and routed
expert banks. Weight packing, channel scales, signed Hadamard transforms, and
SHI clipping factors travel with the model. CUDA derives its device layout
during preparation.

SQ2 and SHI2 keep their compact weight storage. SQ8 retains per-channel INT8
weights with signed H512 rotation. MTP uses the bundled NextN tensors.

## Serving

```sh
shifter-runtime serve -m model.gguf --context-size 8192 --parallel 1
```

A YAML profile can also select the recipe and preparation cache:

```yaml
model: /models/model.gguf
recipe: auto
prepared_cache: true
cache_dir: /models/prepared-cache
context_size: 8192
cuda_graphs: true
scheduling:
  max_sequences: 1
  prefill_chunk_size: 4096
speculative:
  method: none
```

```sh
shifter profile profile.yaml
shifter-runtime serve --profile profile.yaml
```

The HTTP server provides `/health`, `/v1/models`, `/v1/completions` and
`/v1/chat/completions`. Embedded tokenizers and chat templates are used from the
model artifact. Native preparation caches contain backend layouts, rather than
refitted numerical weights.

`-m` / `--model` selects the GGUF and `-np` / `--parallel` selects a positive
number of concurrent request slots. The positional model and `--max-sequences`
forms remain aliases. Pass `--prepared-cache` to save and reuse weights across
launches. Use `--cache-dir` to choose the location for that cache. In profile
mode, select the model, cache, scheduling, and
generation settings in YAML. CLI server flags such as `--port` still apply.

To replay the two-slot native serving smoke, use an MTP-capable Qwen GGUF and
the installed CUDA engine. The test also uses the OpenAI Python client:

```sh
SHIFTER_TEST_SERVING_MODEL=/models/model.gguf \
SHIFTER_TEST_SERVING_CACHE=/models/prepared-cache \
python -m pytest -q tests/test_serving_gpu.py
```

MTP uses the same runtime admission and acceptance interfaces. Native CUDA
preparation supports depths 1–5 and up to eight simultaneous sequences, with
batched proposals, verification and transactional commits. Ordinary decode also
shares one native forward across ready sequences. CUDA graphs and
artifact-provided optimized proposal heads are supported.
Target acceptance uses the shared Shifter sampling interface.

For profiles that need less GPU scratch, set `scheduling.max_output_rows` to the
largest number of logit rows requested in one forward. An eight-sequence MTP3
profile requires at least 32 rows. The default is 256.

Default CUDA sampling keeps logits on the GPU for greedy, unrestricted,
and filtered sampling, including top-k, top-p, min-p and repetition penalties.
Seeded streams are reproducible within a sampling implementation.

## Numerical operations

We use Quant's CUDA source SDK for the projection kernels shared across recipes.
Quant's standalone device-pointer API supports caller streams and bounded
workspace. Our reference tests check SQ/SHI arithmetic and CUDA graph replay.
Parameterized numerical operations do not imply that every model artifact or
execution profile is qualified by the bundled architecture recipes.
See [numerical library binding](docs/numerical-library-binding.md) for preparation,
phase ownership and current model-binding constraints.

## Examples

Run from this repository after installation:

```sh
python examples/generate.py /models/model.gguf --max-tokens 64
python examples/generate.py /models/model.gguf --mtp 3 --max-tokens 64
python examples/benchmark.py /models/model.gguf --lengths 1 4 8 17 128 512 2048 8192
python examples/benchmark_concurrency.py /models/model.gguf --concurrency 1 2 4 8 --mtp 3
```

The benchmark loads the model once, uses fresh sequence state for every
measurement and reports input-forward tokens/s. Generation reports output
tokens per total request second, including prefill. These timing scopes are
different and should not be compared as decode-only measurements.

The concurrency example prepares the model once and submits independent requests
through the production scheduler. It reports aggregate output tokens/s for each
complete wave, including prefill and the request drain; this differs from a
fully saturated decode-only interval. Increase `scheduling.max_sequences` in a
serving profile to admit concurrent requests, subject to available memory.

## Tests

```sh
python -m pytest tests
```

Framework and protocol tests run independently of model files. CUDA adapter tests
use a CUDA-enabled `shifter-quant` installation. Some GPU reference tests use CUDA-enabled PyTorch.
For native probes compiled from a source checkout, set `CUDA_HOME` to the matching
toolkit and `SHIFTER_NATIVE_BUILD_DIR` to the CMake build directory so the probes
can use its generated capability header. The MoE probe compiles for the actual
device capability and retains an architecture-specific target when the installed
backend uses one.

## License and attribution

Apache-2.0. The native mathematical execution and fused kernels are derived from
[NInfer](https://github.com/Neroued/ninfer). Original notices and bundled
third-party licenses are retained under `third_party/attribution`; see `NOTICE`.

## SHI projection execution

The default `shi_execution: artifact` preserves the activation profile stored in
an SHI artifact, including its static clipping factors. The optional
`shi_execution: three-product-dynamic` selects the three-product dynamic
activation approximation for SHI4 G8 dense gate/up and down projections. It is a
numerical-policy change, not an invisible kernel substitution. Prepared derived
weight-sum planes belong to the loaded model and appear in memory statistics;
they do not replace or refit stored base codes or channel scales. Tiny-token
execution retains the BF16 activation route.

The three-product specialization currently requires the Qwen3.5 Dense
5120/17408 projection geometry and SM120a. Other shapes must use a compatible
implementation; unsupported profiles are rejected during preparation.

## MoE expert schedule

Native CUDA automatically reuses packed expert weights for eligible short MoE
batches of 3–8 execution columns. To prefer the per-token expert schedule on
a deployment, set this binding in its serving profile:

```yaml
kernel_bindings:
  moe_experts: shifter/kernels/cuda/moe-expert-per-token-v1
```

Omit this binding for automatic selection. Both schedules use the same
checkpoint arithmetic.

## INT8 KV cache

The Qwen3.5 dense/MoE native CUDA recipes accept this explicit cache profile:

```yaml
kv_cache:
  dtype: int8
  rotation: qkv
```

Each complete attention-head K/V vector has one FP16 scale. Fixed normalized
Hadamard transforms prepare Q/K/V; attention restores output coordinates before
its consumer. No sub-head scale groups are used. QK uses native INT8 products
with INT32 accumulation; softmax is FP32 and PV uses FP16 inputs with FP32
accumulation. This profile changes cache/attention numerics relative to BF16 or
FP8 and must be selected explicitly. It does not change model weight codecs.
