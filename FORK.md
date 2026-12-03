# Shifter-SM75 fork

This repository is an **unofficial fork** of
[yufenghuang/shifter](https://github.com/yufenghuang/shifter). It is not
reviewed, endorsed, or distributed by the upstream project or its authors.

Upstream target support starts at compute capability `8.0` (Ampere) and has
declined Turing (`7.5`) support, so everything this fork adds for SM75 lives
here and is maintained here.

## What this fork changes

Apache-2.0 section 4(b) requires modified files to carry prominent notices, so
this file is the modification statement for the whole repository.

| Area | Change |
|---|---|
| Architecture | `cmake/cuda/Build.cmake` accepts `75` and rejects `70` and older. Defaults for upstream builds stay at `80`. |
| Kernels | SM75 CUTLASS 4.2.1 INT4/INT8 GEMM schedules (`sm75_cutlass.{h,cu}` in both components); `<sm_80` fallbacks for `cp.async`, L2 cache-policy PTX, `__reduce_max_sync`, and BF16 `__hfma2`. |
| Attention / GDN | `CausalD256H12Kv2` geometry, 64 KiB shared-memory schedules, halved GDN (`16→8`, `48→24`) and attention (`24→12`, `4→2`) head geometry for TP=2. |
| Parallelism | `tp_shard.{h,cpp}` (RowSlice / ColSlice / GdnConvSlice), `p2p_allreduce.{h,cu}` (release/acquire NVLink barrier, ping-pong FP32 accumulate, CUDA-Graph safe), `PreparedRecipe::Impl::run_split` rank-0/rank-1 worker. |
| Fixes | `prepare_shared()` now caches `cudaFuncSetAttribute` per device bitmask instead of per process (GPU 1 previously skipped the dynamic shared-memory extension); `run_split()` no longer races on `has_work`. |
| Packaging | Launcher release endpoint is overridable with `SHIFTER_RELEASES_URL`; the upstream release workflow requires `SHIFTER_RELEASE_INFRA=true` before it can run here. |
| CI | `.github/workflows/sm75.yml` adds the SM75 architecture contract and an opt-in dual-RTX 2080 Ti device job. |
| Tracking | `tools/check_upstream_tp.sh` polls upstream for the transport files its `distributed` layer references but does not yet contain; see [docs/UPSTREAM-TP.md](docs/UPSTREAM-TP.md). |

Unmodified upstream behaviour is preserved: SM80+ builds, Ampere/Ada/Blackwell
schedules, wheel layout, and the `shifter` / `shifter-runtime` entry points are
unchanged, so a fork build is a drop-in replacement for upstream on SM80+.

## Validation status

Verified on `2× RTX 2080 Ti 22GB` (SM 7.5, NVLink, CUDA 13.0, driver 580):

- `python -m pytest components/shifter-quant/tests` → 1097 passed, 5 skipped
- `python -m pytest components/shifter-runtime/tests` → host contracts pass;
  `test_serving_cli` needs `huggingface_hub` installed
- `shifter_native_recipe_contract` → `Native recipe contract passed`
- `shifter_balanced_three_projection` → passes; the tiled layout is skipped
  below SM80 by design
- TP=1 vs TP=2 parity and speedups in the `README.md` summary come from
  **synthetic dimension artifacts**, not a downloaded 27B checkpoint

Not yet measured, and required before any claim beyond architecture
validation: real Qwen3.5-27B GGUF weights, WikiText-2 perplexity, and the
BF16 KL comparison upstream asks for on precision changes.

## Not upstream-ready

These upstream contracts were intentionally reversed by this fork. Do not send
them upstream as-is.

- `components/shifter-runtime/tests/test_cuda_build_metadata.py` accepts `75`
  instead of asserting it is rejected.
- The `balanced_three_projection` native test skips the tiled comparison below
  SM80.

See **[docs/UPSTREAM-TP.md](docs/UPSTREAM-TP.md)** before proposing anything else.
Upstream already ships the shape of a TP framework (`parallel.cpp`,
`encoded_slice.h`, `distributed::Group`, `parallel_execution.cpp`) with the
transport left unwritten, and this fork's `tp_shard` / `p2p_allreduce` bypass all
of it. Proposing that design as-is would be rejected; the decision recorded
there is to keep TP=2 private until upstream lands its own transport, then
re-express the work in its abstractions.

Two items are independent fixes with no new abstraction and are worth proposing
ahead of that work, each with an issue first (`CONTRIBUTING.md`):

1. `prepare_shared()` per-device dynamic shared-memory configuration in
   `kernels/cuda/common/host/launch.h` (affects any multi-GPU setup).
2. `PreparedRecipe::Impl::run_split()` `worker_busy` race fix in
   `recipes/shifter/qwen3_5/cuda.cpp`.

The `p2p_allreduce` + `tp_shard` tensor parallelism itself is **not**
proposable yet.

## Working with upstream

This fork lives at
[annacomnena/shifter-sm75-tp2](https://github.com/annacomnena/shifter-sm75-tp2).
`sm75` is the default branch; `main` tracks upstream unchanged.

```sh
git remote add upstream https://github.com/yufenghuang/shifter.git
git fetch upstream
git checkout sm75
git rebase upstream/main        # conflicts concentrate in Build.cmake,
                               # linear/sources.cmake, qwen3_5/cuda.cpp,
                               # and the SM75 tests
```

Keep `main` tracking upstream and never commit fork-specific changes to it.
`sm75` is the only branch where SM75 behaviour lives.

## TP=2 test coverage

Two native probes cover the paths Python never reaches:

| probe | what it checks | runs in CI |
| --- | --- | --- |
| `tests/native/tp_shard_probe.cpp` | sharded weight geometry from `shard_definition_tp` | yes, every push (`shard-geometry` job) |
| `tests/native/p2p_allreduce_probe.cpp` | the P2P allreduce kernel, including CUDA Graph capture and replay | no; needs two NVLink peers, so it stays in the manual device job |

The geometry probe needs a CUDA toolkit only because its link closure reaches
`shifter_native_ops`; it never touches a device. The CI job therefore installs
CUDA 13.0 -- 12.x lacks the `cudaMemcpyBatchAsync` overload the core translation
units use -- and matches the local build toolchain.

`tools/gen_tp_shard_artifact.py` writes the artifact the geometry probe reads.
It uses `hidden=512` and `inter=1024` rather than the 27B `5120/17408`, because
the latter makes a 770 MB fixture, but keeps the same M128 panel and K512
column alignment. Both probes also pass against the real Qwen3.8-27B SHI4
checkpoint (963 weights, 64 layers, attention at layer 3); the probe discovers
the layer split by probing for role names rather than assuming layer 0.

The allreduce kernel spins until every rank arrives, so a dropped rank hangs
rather than failing. Every case therefore pairs one thread per GPU under a
caller-imposed wall-clock timeout; never run it unpinned.

## Real SHI4 weights

Downloaded cheekpoints live in `models/`, which is gitignored. A GGUF is not
directly servable: `prepare()` rewrites the packed SHI4 planes into the native
`weights.cache` layout the C++ reader expects, about 4 minutes for 23.5 GB. The
cache is a conversion product, not a decode, and is bound to the source file's
inode, device and mtime, so it cannot simply be copied to a different filesystem.

Loading a checkpoint into `/dev/shm` works (62 GB host, 22 GB cache) and skips
the disk round trip, but tmpfs does not survive a reboot.

## Local build directories

`components/shifter-runtime/build-sm75/` and
`components/shifter-quant/build-sm75/` are local build trees and are ignored.
Never commit compiled CUDA artifacts.

## Licence

Same as upstream: Apache-2.0. `LICENSE`, `components/*/NOTICE`, and
`components/shifter-runtime/third_party/attribution/` (NInfer, CUTLASS, vLLM)
are carried unchanged. This fork adds no new third-party code; CUTLASS 4.2.1 is
fetched at build time from its pinned upstream tag with a SHA256 check.
