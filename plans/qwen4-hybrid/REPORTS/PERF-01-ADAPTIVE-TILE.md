# PERF-01 GPU-side Adaptive Tile Experiment

Status: **GPU microbenchmarks and eight-case GPU pytest complete.** This
experiment evaluates a GPU-side grouped-tile selector through the existing
grouped routed SwiGLU chain. Production dispatch remains unchanged.

```text
device: GPU 0, NVIDIA GeForce RTX 2080 Ti, compute capability 7.5 (SM75)
base commit: 5793ac8283a37ca7007e45b7f261d2c6cef8e3ca
source state: uncommitted worktree
formal timing: 2 warmups, 5 samples per case
```

## Scope

The selector compares BT32 and BT64 padded work from each expert's histogram.
For each expert it computes
`jobs32(e)=ceil(count(e)/32)` and `jobs64(e)=ceil(count(e)/64)`, then
`padding32=32*sum_e(jobs32(e))` and
`padding64=64*sum_e(jobs64(e))`. It chooses BT32 when
`2*padding64 >= 3*padding32`, otherwise BT64.

`plan.tile_columns=-1` enables the experiment. `plan.columns=32` reserves
worst-case job-map and scratch capacity. The scan extracts expert counts from
its initial prefix sum, selects the tile, then rebuilds the job prefix and
device maps from the selected width. The adaptive probe compares that path
with the fixed best tile for the case, using alternating fixed/adaptive
execution and the same complete grouped launch sequence.

Coverage is the synthetic all-expert affine bank, `ExpertSubsetKind::All`,
T16 spread128, and T1024 uniform256, uniform64, and hot8. Router selection,
shared expert execution, EP placement, model logits, generation, and end-to-end
latency remain outside this microbenchmark.

## Device Schedule

The canonical JSONs record the following device `GroupedInfo`, offsets, job
experts, and job columns. The probe checked the complete set of
`(expert,start)` pairs against the histogram-derived expected set.

| Case | Tile | Jobs | Active jobs | Job width | Padded slots | Fixed slots | Adaptive slots | Adaptive capacity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T16 spread128 | 32 | 128 | 128 | 1 | 4,096 | 260 | 260 | 894,464 |
| T1024 uniform256 | 32 | 256 | 256 | 32 | 8,192 | 512 | 512 | 56,989,184 |
| T1024 uniform64 | 64 | 128 | 128 | 64 | 8,192 | 384 | 512 | 56,989,184 |
| T1024 hot8 | 64 | 128 | 128 | 64 | 8,192 | 384 | 512 | 56,989,184 |

The selector result from the locked route definitions is 32, 32, 64, and 64
respectively. Adaptive job maps reserve for BT32. The table reports
reservation and peak bytes from the logged JSONs.

## Timing

Each case compares adaptive with the fixed best tile for its route. Fixed and
adaptive alternate in AB/BA order for two warmups and five samples. CUDA
events bracket each complete manual grouped launch sequence. Wall time wraps
the same sequence separately.

| Case | Fixed path | Fixed GPU median, ms | Adaptive GPU median, ms | GPU change | Fixed wall median, ms | Adaptive wall median, ms |
|---|---|---:|---:|---:|---:|---:|
| T16 spread128 | fixed BT32 | 1.481312 | 1.504928 | +1.59% | 1.497742 | 1.521843 |
| T1024 uniform256 | fixed BT32 | 4.082240 | 4.141120 | +1.44% | 4.098947 | 4.171903 |
| T1024 uniform64 | fixed BT64 | 2.943680 | 3.000672 | +1.94% | 2.964615 | 3.019348 |
| T1024 hot8 | fixed BT64 | 2.774400 | 2.831840 | +2.07% | 2.793614 | 2.849389 |

These numbers come from the canonical
`logs/*-benchmark.json` files. Adaptive is slower than the corresponding
fixed best tile in all four cases. The selector chooses the correct fixed
tile but introduces about 1.4–2.1% additional GPU time. No production tile
heuristic is enabled from this result.

## Correctness and Sanitizers

Each case passed memcheck before its formal timing run. The canonical JSONs
show finite fixed and adaptive outputs, equal checksums, `max_abs=0`, and
relative L2 zero. They validate scan histogram equality, a supported selected
tile, complete device job maps, and arena peak within capacity.

```text
========= ERROR SUMMARY: 0 errors
clean: no new Xid
```

All retained raw GPU and wall samples are used. The outlier visible in the
first T1024 auto and hot8 samples is retained, and the reported values are
medians.

The final GPU pytest ran eight cases and reported `8 passed in 32.02s`. It
exited zero with Xid 203→203, no new Xid, and no guard trip. An initial pytest
attempt exposed a stale `grouping_bytes` assertion. The test now expects
`300,304` for BT32 and `299,280` for BT64, reflecting the added four-byte
`selected_columns` field. The workspace builder totals and production query
remain `56,989,184` and `56,988,160`.

## Analyzer Implementation

The scan keeps the original count prefix until selection is complete. The
selector recovers count differences from that prefix, performs all padding
arithmetic in `int64`, and broadcasts the choice through shared memory after
a barrier. A second scan over the same shared array builds the selected job
prefix. Fixed paths always use `plan.columns`; explicit BT32/BT64 runs retain
their existing fixed product specializations.

Only the adaptive product entry accepts SM75 with SQ4 gate/up and SQ5 down.
Other compiled architectures or formats reject the experimental entry. The
adaptive product path quantizes activation once, launches guarded GU32/GU64,
quantizes down activation once after those products, launches guarded
Down32/Down64, then enters the existing reduction.

## Evidence

Canonical evidence is under `PERF-01-ADAPTIVE-TILE/logs/`. Each formal
case has its JSON and an execution log. The benchmark and memcheck logs are
raw safe-run transcripts except the T16 benchmark log, which is a reconstructed
execution summary from the tool output. The canonical JSON remains the source
for T16 timing and correctness values.

| File | SHA256 |
|---|---|
| `launch.h` | `a892d74c8b92fbde8f6cc2abcffe764352b565720a3acc4283e58b36f535629a` |
| `grouping.cu` | `fb2107217e1925bc198e29f5bee22d68558a304e93951d7565dc2af37f014d0b` |
| `workspace.h` | `8880a40845ab0994fcf04dccdc5f25da86183e298c13cdff06b882bfc18cfd72` |
| `channel_grouped.cuh` | `e9826992a0cdcbf8ccb7a09517e9b4091d4207715ed9a65414ae91df90bfc7ac` |
| `grouped_swiglu.cu` | `cc0221a1a98020b49209ef3de34a58fe579cbb3d43c00933c4bc90693962354b` |
| native probe source | `98014a0d621c211de452eb2d1eaf04a1d7ec3095cc1ce5df7e02b7d2998c90f4` |
| Python tests | `e299dd44786cddc76f5842070b851a462b5240e5b0f8a288d6c3a5ce78f931be` |
| verification native library | `ab43b223261c6673c7c70c201d5084193e65e9d76771fb89b8d4f5e7757725fa` |
| verification probe `.so` | `9344071a974b68f23f294c19342b0ed0507407f7b5305b818b227af6259a4f8c` |
| T16 benchmark JSON | `a182070a10d21da0fda35282397b069cf1145cda3b283adb1aecaef0cc3b676e` |
| T16 benchmark summary | `537f10736e0b3f135343ab7ef0724363b706108fc0bd2efbd13f82d4fffaf1dc` |
| uniform256 benchmark JSON | `9965b9d38982c6fab05aca9c0785d46277c58ddcc0942d08cbddf0670f0d02bf` |
| uniform256 benchmark log | `9960b418b78850d43126ff66e79e947a75ba41fff1390a5ae4d29df39c4ecce4` |
| uniform64 benchmark JSON | `e57410e4a08dfee5bb8f399564f2dffd2ad0be7c7999d25ed451df15c23c7e3f` |
| uniform64 benchmark log | `2c900622d63575cba0c5e32b71c2f338f2405c22ef5a076da20f98ff2ba61d68` |
| hot8 benchmark JSON | `a7e91caf45d2f7f412be7e8ffeb16f64ee13da1a4ac9fb946659f19ba2c1be6d` |
| hot8 benchmark log | `a4099fa8501b4654bd9647c40d0fc848e719930d75f1e51df84f980b25ad97dc` |

`logs/SHA256SUMS` hashes the retained evidence files. The manifest explicitly
excludes `SHA256SUMS` itself. `sha256sum -c` verifies all 24 listed JSON,
console-log, and binary-hash files with exit code zero.

Superseded exploratory JSONs and the transient build marker were removed so
no unlogged result can be mistaken for final evidence.

## Commands

Native library rebuild:

```bash
cmake --build build-sm75/cuda -j2
```

Each GPU run used `tools/safe_run.sh` with console output persisted. The
eight-case pytest reproduction command is:

```bash
tools/safe_run.sh --timeout 1800 "PERF01 adaptive eight-case pytest" \
  python3 -m pytest -q -s \
  components/shifter-runtime/tests/test_moe_dispatch_bench.py
```

The probe runner remains useful for the saved per-case JSON outputs:

```bash
python3 /tmp/adaptive_runner.py \
  --extension '/tmp/adaptive-probe/_moe_dispatch_bench*.so' \
  --tokens <16|1024> --rounds <2|5> --warmups <0|2> \
  --route-case <auto|uniform64|hot8> \
  --output <json-output>
```

Memcheck wrapped that runner with:

```bash
compute-sanitizer \
  --injection-path /usr/local/cuda-13.0/compute-sanitizer \
  --tool memcheck --force-blocking-launches=yes --error-exitcode 97
```

## Verification Limits

This experiment does not validate an end-to-end model path. The measured GPU
median is 1.44–2.07% above the matching fixed best tile, so adaptive is not
faster in these cases. No default dispatch heuristic is enabled.
