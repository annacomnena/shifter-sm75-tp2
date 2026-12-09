# T16 spread128 BT32/BT64 Dispatch Benchmark

```text
status: measured / schedule-equivalent / memcheck clean
date: 2026-12-08 01:46:43 +08:00
device: GPU 0, NVIDIA GeForce RTX 2080 Ti, compute capability 7.5
base commit: 5793ac8283a37ca7007e45b7f261d2c6cef8e3ca (uncommitted source identified by hashes below)
source branch: sm75
scope: grouped MoE kernel-chain schedule comparison only
```

## Source and artifact identity

| Object | SHA256 |
|---|---|
| `components/shifter-runtime/tests/native/moe_dispatch_bench.cu` | `09767bec74aa02297f2bc3175d0c0a680baee23f6839618251638512474900d6` |
| `components/shifter-runtime/tests/test_moe_dispatch_bench.py` | `7ca334fd0def119b71e1f5315bf12436d0e56fb0b771c7832990d9b70a422731` |
| ext4 `_moe_dispatch_bench...so` | `2655ef08d8be2a2218ca3bc272325032fd0987085da36ca1bab50f0a9337d4f8` |
| `libshifter_native_ops.so` | `b7d0a3b4b5a0b463cb08bccf74641a9bc838f49bb9f97376866ae105ef1c486c` |
| `libshifter_native_core.so` | `083803e57a4cfab13fac0fb9d6de75d1b0f34b5c6391f9ff64011d8f4ab4b180` |
| benchmark JSON | `4d913574ad38dfa2b60dfbafa61484660e29dfa5e028660b3a463aa33224e151` |
| memcheck JSON | `e2aeebaba22285cef6db3f50643d969b68afaf235beba70e3bdc1c23534d274c` |
| `benchmark_run.py` | `2cfc0b9a0eee6d6d53bc9c72b3881080efbd7b723750b5b6f9e1bb20503cf116` |
| `memcheck_run.py` | `290620190f4aeff3b98716b53712e8269340bff6841bf1ea7162855b0cb75ceb` |
| benchmark command text | `99b46830ef50853bf49fec6a8f079553cd82173c9df52e40e2aa4d5840a4df19` |
| memcheck command text | `f4c02e626ace513d7631006c7401de0ccc18ecd7ec9f66465f74f1359598e337` |

Persisted evidence:

- `PERF-01-DISPATCH/t16-spread128-bt32-bt64.json`
- `PERF-01-DISPATCH/t16-spread128-memcheck.json`
- `PERF-01-DISPATCH/t16-benchmark.md`

This case ran from the base commit plus uncommitted source content. The source
and binary hashes above identify that content even though the working tree
changed afterward. The current parameterized runner does not reinterpret or
overwrite these measurements.

## Build and execution commands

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

Result: rc 0. CPU-only import succeeded. Dynamic symbol check found exactly
`PyInit__moe_dispatch_bench`.

Memcheck:

```bash
tools/safe_run.sh --timeout 900 "T16 W4GU/W5Down memcheck" \
  compute-sanitizer \
  --injection-path /usr/local/cuda-13.0/compute-sanitizer \
  --tool memcheck --force-blocking-launches=yes --error-exitcode 97 \
  python3 /tmp/moe_dispatch_build/memcheck_run.py
```

Benchmark:

```bash
tools/safe_run.sh --timeout 900 \
  "T16 W4GU/W5Down benchmark 2 warmups 5 ABBA pairs" \
  python3 /tmp/moe_dispatch_build/benchmark_run.py
```

Both runner scripts import the compiled extension, call
`benchmark(0, rounds=..., warmups=...)`, write a sorted JSON result, and
print the same JSON. `benchmark.json` was produced by the second command and
was copied byte-for-byte into the evidence directory.

## Guard and sanitizer record

Final memcheck run:

```text
========= ERROR SUMMARY: 0 errors
exit code: 0 | xid rows: 203 -> 203 | new: 0
clean: no new Xid
```

Formal benchmark run:

```text
exit code: 0 | xid rows: 203 -> 203 | new: 0
clean: no new Xid
```

Repository GPU pytest run:

```text
1 passed in 23.69s
exit code: 0 | xid rows: 203 -> 203 | new: 0
clean: no new Xid
```

`tools/safe_run.sh --status` after execution:

```text
xid total: 203
xid last:  2026-12-07T11:47:07.209641+08:00
no trip set
```

The exact command transcripts were not persisted as files. The guard
summaries, JSON, commands, command-text hashes, and artifact hashes above are
the durable evidence. The full benchmark JSON is embedded in the two JSON
files, not duplicated in this prose report.

Three earlier memcheck attempts stopped during tool launch, before producing
a valid sanitizer run. The final attempt completed with rc 0 and zero errors,
as shown above. Sanitizer timings in `t16-spread128-memcheck.json` are not
used as performance measurements.

## Result

| Tile | GPU samples, ms | Minimum, ms | Median, ms | Wall median, ms |
|---|---|---:|---:|---:|
| BT32 | `1.491712, 1.479104, 1.478208, 1.481216, 1.482752` | 1.478208 | 1.481216 | 1.829931 |
| BT64 | `1.902560, 1.900736, 1.906272, 1.908736, 1.902880` | 1.900736 | 1.902880 | 1.917563 |

Each path completed 128 scans jobs over 128 assignments. BT32 allocates 260
job slots and pads 128 assignments to 4096 compute slots. BT64 allocates 258
job slots and pads to 8192 compute slots. Both use 894464-byte workspace
capacity and peak allocation.

Both paths produced checksum `-376981`. `max_abs` and relative L2 were both
zero. This is BT32/BT64 schedule equivalence, with no independent semantic
oracle.

## Interpretation limits

This measurement covers quantize, gate/up, SwiGLU, down, and routed reduction
for a synthetic all-expert affine bank. Router selection and the shared expert
are excluded. The selected expert set has 128 active experts, one assignment
each, and the bank has 256 allocated experts.

The run does not cover EP placement, indexed expert selection, absent experts,
full-model logits, a full `TextRun`, or model-level throughput and PPL. The
238 MB unique routed payload figure is a lower bound for 128 distinct weight
planes, not observed DRAM traffic. No full-model speedup conclusion follows
from this case.

