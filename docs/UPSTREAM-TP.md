# Upstream TP alignment

Why this file exists: on 2026-12 this fork's TP=2 implementation was reviewed
against upstream for the first time with the goal of proposing it. The answer
was **do not propose it yet**. Upstream already has the shape of a TP framework
with the implementation left unwritten. This file records what was found, so
the analysis does not have to be repeated, and so that a future rebase targets
the right abstractions instead of adding another parallel design.

Decision taken: keep TP=2 private for now, wait for upstream to land its own
implementation, then re-express this fork's work in its abstractions.

## What upstream already has

All of this is unmodified upstream code, present at the commit this fork is
based on (`639bb69`).

| Layer | Where | What it provides | Used by this fork? |
|---|---|---|---|
| Range partition | `recipes/shared/native/common/parallel.cpp:7` `partition_range(total, parts, rank)` | Validates `total % parts == 0`, returns the rank's equal range | **No** — `tp_shard.cpp` divides by two inline |
| Parameter slicing | `parallel.cpp:13` `append_parameter_slice()` + `ParameterSlice` | Maps a logical matrix slice onto the parameter's Binding parts, including the ragged cross-part case, and rejects under-coverage (`covered != rows*columns`) | **No** — `tp_shard.cpp` builds its own `RowSubSlice` |
| Encoded slicing | `weights/native/encoded_slice.h` `slice_tensor()` / `EncodedCopy` | Header states it "repacks scale tiles, refines block-FP8 scales when needed, and preserves matrix divisor domains" | **No** — `tp_shard.cpp` does ~200 lines of raw `memcpy` |
| Collectives | `recipes/types/cuda/native/distributed/communication.h` `distributed::Group` | `AllReduce`, `Broadcast`, `AllGather`, `ReduceScatter`; `prepare()` for startup-only negotiation of ordered operations; `record_graph()` / `replayed()` for CUDA graph capture; `CommunicationStatistics` | **No** — this fork has its own `TpP2pState` |
| Execution wrapper | `recipes/shared/native/common/parallel_execution.cpp` `ParallelExecution::sum()` | Thin, typed wrapper over `Group::enqueue` | **No** — regions call `p2p_allreduce_residual_bf16` directly |
| Selection/binding | `parallel_weights.h` `select_weights()`, `bind_selected_weights()`, `SelectedWeights` | Builds `TensorRequest`s from `ParameterAssembly`s and binds them to `StorageId`; also covers expert partitions | **No** |

Two comments in `communication.h` state the intended contract explicitly:

```
// Startup-only preparation. Members provide matching ordered operations; peer
// exchanges prepare both directions. Temporary buffers are owned until
// communication completes.
```

```
// Borrowed by model execution and Graphs; its context outlives all operations
// and buffers.
```

So CUDA-graph safety, bidirectional peer exchange, and startup negotiation are
all slots upstream has already reserved. `TpP2pState` fills none of them.

## The upstream distributed layer is a skeleton

`SHIFTER_NATIVE_ENABLE_DISTRIBUTED` defaults to `OFF`. When enabled,
`distributed/CMakeLists.txt` references seven source files that **do not exist
in upstream**:

```
distributed/wire.cpp
distributed/transport.cpp
distributed/launch.cpp
distributed/startup.cpp
distributed/bootstrap.cpp
distributed/communication.cpp
kernels/cuda/collective/entry.cpp
```

Verified absent in `origin/main`, so this is not something this fork broke.
`Dependencies.cmake` requires NCCL when the option is on:

```cmake
find_path(NCCL_INCLUDE_DIR nccl.h REQUIRED)
find_library(NCCL_LIBRARY NAMES nccl REQUIRED)
```

Reading the whole picture: upstream committed the interfaces, the CMake graph,
the topology helpers, and `parallel_execution.cpp`, then stopped before writing
the transport. The `docs/multi-gpu-direction` merge in the base commit is the
announcement of that direction.

Consequence for this fork: the holes are the ones this fork has already filled
by hand. Filling them in upstream's shape is a much stronger proposal than
adding a competing design — but it depends on upstream's own transport choices
(NCCL vs. a custom peer path) which are not made yet.

## Why this fork's implementation cannot be proposed as-is

1. **It bypasses four upstream abstractions.** `slice_tensor`, `ParallelExecution`,
   `distributed::Group`, and `partition_range` all exist and all are unused.
   The first review question would be "why not use `slice_tensor`?" and there is
   no good answer, because upstream's version does more (scale-tile repacking,
   block-FP8 scale refinement, divisor-domain preservation).

2. **It hard-fails where upstream can succeed.** `tp_shard.cpp` requires
   `rows % 128 == 0`, `k_dst % 512 == 0`, and exact halving of
   `code_bytes_per_row` / `high_bytes_per_row`, throwing otherwise. Those are
   limitations of the hand-written `memcpy` path, not of the format.

3. **Zero tests.** `tp_shard.cpp` is 515 lines and `p2p_allreduce.cu` is 124
   lines, with no unit test anywhere in the tree.

4. **No real-checkpoint validation.** All TP=1 vs TP=2 parity and speedup
   numbers come from synthetic dimension artifacts in `/tmp`. Upstream's
   contributing guide asks for WikiText-2 KL against a BF16 reference on
   precision changes; that has not been run.

5. **NCCL vs. no-NCCL is unanswered.** This fork's barrier is hand-written PTX
   (`st.release.sys` / `ld.acquire.sys`), which is an advantage on SM75 because
   recent NCCL releases dropped `sm_75` code. But upstream's `Dependencies.cmake`
   assumes NCCL, so a non-NCCL backend is a design decision only upstream can
   make.

## What is cheap to propose now

Only the two items below are independent fixes with no new abstraction, and
those are the ones worth trying first — a rejection costs nothing and it probes
maintainer appetite for the rest.

1. `kernels/cuda/common/host/launch.h` — `prepare_shared()` caches
   `cudaFuncSetAttribute` in a process-wide static, so on a second device the
   dynamic shared-memory limit is never raised. Fix is a per-device bitmask
   (30 lines) and it matters for any multi-GPU setup, independent of TP.
2. `recipes/shifter/qwen3_5/cuda.cpp` — `PreparedRecipe::Impl::run_split()`
   clears `has_work` before the worker finishes, racing the host wait. Fixed
   here with a separate `worker_busy` flag.

Both should be filed as issues first, per `CONTRIBUTING.md`.

## Rebase target when upstream lands TP

When upstream ships the transport, the mapping from this fork's code is:

| This fork | Should become |
|---|---|
| `build_row_sliced_parent` / `build_col_sliced_parent` / `build_gdn_conv_parent` in `tp_shard.cpp` | `append_parameter_slice()` + `slice_tensor()` driven by `ParameterAssembly` |
| `RowSubSlice`, `Role`, `group_id`, `assign_row_group` grouping heuristics | `ParameterAssembly` slices + `select_weights()` |
| `TpP2pState`, `p2p_sync_kernel`, ping-pong slots | `distributed::Group::prepare()` + `enqueue(AllReduce, …, Sum)` and `record_graph()` |
| `if (tp && tp->enabled())` branches in `dense_mlp.cpp`, `text.cpp`, `mtp.cpp` | region code receiving a `ParallelExecution` and calling `sum()` / `exchange()` |
| `cudaDeviceEnablePeerAccess` in the recipe | whatever `CommunicationContext::connect()` does |
| direct `cudaMemcpyPeer`-free handshake | `PeerTransfer` + `Group::exchange()` for the both-directions prepare |

Things introduced by this fork that upstream has no equivalent for, and which
would need to stay fork-local until upstream grows a counterpart:

- SM75 no-`cp.async` fallbacks and the CUTLASS `int4b_t` / `int8_t` `Sm75`
  schedules.
- `CausalD256H12Kv2` geometry (the halved-head attention shape).

## Tracking

Re-check before starting any upstream work:

```sh
git fetch upstream
git log --oneline upstream/main -- components/shifter-runtime/src/shifter/recipes/types/cuda/native/distributed/
git ls-tree -r upstream/main --name-only | grep -E 'distributed/(wire|transport|communication)\.cpp'
```

If those files appear, upstream has started the transport and the mapping table
above becomes actionable.
