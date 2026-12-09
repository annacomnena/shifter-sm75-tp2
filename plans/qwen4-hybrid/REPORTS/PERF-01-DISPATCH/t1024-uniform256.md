# T1024 Uniform-256 BT32/BT64 Dispatch Benchmark

```text
status: measured / schedule-equivalent / memcheck clean / two-case pytest passed
device: GPU 0, NVIDIA GeForce RTX 2080 Ti, compute capability 7.5
base commit: 5793ac8283a37ca7007e45b7f261d2c6cef8e3ca
source state: uncommitted worktree; source SHA256 values below
source branch: sm75
scope: grouped MoE kernel-chain schedule comparison only
```

## Case construction

The case is T1024 with top-k 8 and a uniform route over all 256 bank
experts. Every token selects eight consecutive, distinct experts.
Assignment `i` selects expert `i % 256`, giving 8192 assignments and
exactly 32 assignments for every expert.

The comparison holds the synthetic all-expert affine bank, W4 gate/up,
W5 down, A8 policies, input-scale domain, tokens, and route fixed.
Both paths run `allocate_grouped`, group count, group scan, group index,
grouped SwiGLU, and routed reduction. Router selection and the shared expert
are excluded.

## Source and evidence identity

| Object | SHA256 |
|---|---|
| `moe_dispatch_bench.cu` | `aae59a838cfd59c483b53be03cf13f45801468bb3590987ad4bdbed3c5d072c8` |
| `test_moe_dispatch_bench.py` | `1fe7e4e90f13b16a0757bfaf2b8f0adc1a31191c21b5f40c37f614c542a6d497` |
| SM75 extension | `a67eb8c308a01d66f14140273535febb9155051b0644a36bf1194897dd8aa845` |
| formal benchmark JSON | `cc5598c2d0fa633a97e86a948c8a7ab9d9e941245e89520acb18cc010b09ce0d` |
| logged memcheck JSON | `34e15a7ef1a14548eac2e2333c386d15eba8d2edb56b5a432b692e59e120dfe9` |
| memcheck guard log | `5f3b0e10af089d585ef07a7d192bd60ba4a6bc0d027e930a7add7fe8fe6eea1f` |
| benchmark guard log | `afdb254c264bb5e3ba501cfa9ba2be9dc38712ea9301a6ef22de8437cfe7a604` |
| two-case pytest log | `f9cc8b1c8006eb43497b2131d047acad6e73cf4789e8a8d61898b623328b815b` |
| benchmark runner | `d91eecb6ed0b5f2d3e88331531bcdd7521797bd69a614cfeae2ab559287963ca` |
| memcheck runner | `3977ee6638388107b2de958061ef4ab08c9d09715604956cda19eb78effeeadb` |

Persisted files:

- `PERF-01-DISPATCH/t1024-uniform256-bt32-bt64.json`
- `PERF-01-DISPATCH/t1024-uniform256-memcheck.json`
- `PERF-01-DISPATCH/logs/t1024-memcheck.log`
- `PERF-01-DISPATCH/logs/t1024-benchmark.log`
- `PERF-01-DISPATCH/logs/two-case-pytest.log`
- `PERF-01-DISPATCH/t1024-uniform256.md`

The formal JSON was copied byte-for-byte from the logged benchmark rerun.
Its five sample arrays match `t1024-benchmark.log`. The earlier unlogged
timing run is exploratory and is not used in this report.

## Commands

Extension build:

```bash
/usr/local/cuda-13.0/bin/nvcc -O3 -std=c++20 -arch=sm_75 -shared \
  -Xcompiler=-fPIC \
  -I/home/annacomnena/shifter-sm75/build-sm75/cuda/generated \
  -I/home/annacomnena/shifter-sm75/components/shifter-runtime/src \
  -I/home/annacomnena/shifter-sm75/components/shifter-quant/include \
  -I/home/annacomnena/miniconda3/include/python3.14 \
  -I/home/annacomnena/miniconda3/lib/python3.14/site-packages/pybind11/include \
  components/shifter-runtime/tests/native/moe_dispatch_bench.cu \
  -L/home/annacomnena/shifter-sm75/build-sm75/cuda/lib \
  -lshifter_native_ops -lshifter_native_core -lshifter_native_pquant_e0 \
  -Xlinker=-rpath,/home/annacomnena/shifter-sm75/build-sm75/cuda/lib \
  -o /tmp/moe_dispatch_build/_moe_dispatch_bench.cpython-314-x86_64-linux-gnu.so
```

Memcheck:

```bash
tools/safe_run.sh --timeout 1200 \
  "T1024 uniform256 W4GU/W5Down memcheck" \
  compute-sanitizer \
  --injection-path /usr/local/cuda-13.0/compute-sanitizer \
  --tool memcheck --force-blocking-launches=yes --error-exitcode 97 \
  python3 /tmp/moe_dispatch_build/t1024_memcheck_run.py \
  2>&1 | tee \
  plans/qwen4-hybrid/REPORTS/PERF-01-DISPATCH/logs/t1024-memcheck.log
```

Formal timing:

```bash
tools/safe_run.sh --timeout 1200 \
  "T1024 uniform256 W4GU/W5Down benchmark 2 warmups 5 ABBA pairs" \
  python3 /tmp/moe_dispatch_build/t1024_benchmark_run.py \
  2>&1 | tee \
  plans/qwen4-hybrid/REPORTS/PERF-01-DISPATCH/logs/t1024-benchmark.log
```

Two-case pytest:

```bash
tools/safe_run.sh --timeout 1800 \
  "PERF-01 two-case GPU pytest" \
  python3 -m pytest -q \
  components/shifter-runtime/tests/test_moe_dispatch_bench.py \
  2>&1 | tee \
  plans/qwen4-hybrid/REPORTS/PERF-01-DISPATCH/logs/two-case-pytest.log
```

Each Python runner imports the recorded extension and calls
`benchmark(0, 1024, rounds=..., warmups=...)`.

## Guard and sanitizer record

Memcheck log:

```text
========= COMPUTE-SANITIZER
========= ERROR SUMMARY: 0 errors
exit code: 0 | xid rows: 203 -> 203 | new: 0
clean: no new Xid
```

The memcheck JSON contains the same case metadata, workspace sizes, and
checksum as the formal benchmark. Its timings are sanitizer timings and are
not performance evidence.

Formal benchmark log:

```text
exit code: 0 | xid rows: 203 -> 203 | new: 0
clean: no new Xid
```

Two-case GPU pytest log:

```text
2 passed in 25.13s
exit code: 0 | xid rows: 203 -> 203 | new: 0
clean: no new Xid
```

Final guard state:

```text
xid total: 203
xid last:  2026-12-07T11:47:07.209641+08:00
no trip set
```

## Schedule metadata and launch grid

| Metric | BT32 | BT64 |
|---|---:|---:|
| selected assignments | 8192 | 8192 |
| active experts | 256 | 256 |
| assignments per expert | 32 | 32 |
| actual metadata jobs | 256 | 256 |
| active/packed jobs | 256 | 256 |
| job width minimum | 32 | 32 |
| job width median | 32 | 32 |
| job width maximum | 32 | 32 |
| launch grid-Y | 512 | 384 |
| inactive Y slots per x index | 256 | 128 |
| padded compute slots | 8192 | 16384 |
| padding utilization | 1 | 0.5 |
| workspace capacity, bytes | 56,989,184 | 56,988,160 |
| workspace peak, bytes | 56,989,184 | 56,988,160 |

Actual jobs and widths are read from device `GroupedInfo`, `offsets`,
`job_experts`, and `job_columns`, then checked against the generated route
histogram and tile.

`channel_grouped.cuh` computes
`jobs = min(assignments, assignments / BT + 256)` and launches both gate/up
and down with that grid-Y dimension. It launches Y 512 for BT32 and Y 384
for BT64. Only the first 256 Y entries have populated job metadata. The
kernel begins with `job >= groups.info->jobs` and returns, leaving 256 and
128 inactive Y slots for each x index. The 256 actual jobs are therefore
distinct from both allocator capacity and the launched Y dimension.

For T1024 the production query is `56,988,160` bytes and equals the BT64
builder. The explicit BT32 plan needs `56,989,184` bytes, exactly 1024
above the query because it has 128 additional job-metadata slots, each
holding one `job_experts` int and one `job_columns` int (8 bytes). Each
`ManualPath` allocates scratch from its own complete plan, so the probe does
not reuse default BT64 production capacity for forced BT32.

## Timing

Timing uses two warmups and five measured AB/BA pairs. CUDA events bracket
each complete manual grouped launch sequence. Setup, upload, and host-side
verification are excluded from `gpu_ms`. Wall time includes host bookkeeping
and synchronization and is a secondary metric.

BT32 GPU samples, milliseconds:

```text
4.090528, 4.083552, 4.079776, 4.076480, 4.068832
```

BT64 GPU samples, milliseconds:

```text
5.066752, 5.052128, 5.064704, 5.055264, 6.359744
```

| Metric | BT32 | BT64 |
|---|---:|---:|
| GPU minimum, ms | 4.068832 | 5.052128 |
| GPU median, ms | 4.079776 | 5.064704 |
| Wall median, ms | 4.098617 | 5.080800 |

BT32 has a 19.446904% lower GPU median. It pads half as many compute slots,
but allocates 128 more job slots for metadata and has more inactive Y slots
per x index. The observed result does not isolate a single cause.

Both paths produced checksum `-9472798`. `max_abs` and relative L2 were zero.
This is relative BT32/BT64 schedule equivalence, with no independent
semantic oracle.

## Production boundary

Production dispatch remains unchanged. BT32 being faster in this uniform,
fully active synthetic grouped chain motivates future testing of narrow
distributions. It does not support a global production switch.

The case excludes EP placement, expert-index selection, absent experts,
router selection, the shared expert, full-model logits, `TextRun`, PPL, and
model-level latency and throughput. The 475,529,216-byte selected payload is
a lower bound for all expert planes, not observed DRAM traffic. No
full-model speedup is claimed.
