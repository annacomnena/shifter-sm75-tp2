# PERF-01 Grouped Dispatch

Status: **measured**. T16 and T1024 have formal timing records, clean
memcheck, and passing GPU pytest. The two paths are schedule-equivalent in
each case. This report does not claim full-model speedup.

## Evidence

- T16 audit report:
  `PERF-01-DISPATCH/t16-benchmark.md`
- T16 benchmark JSON:
  `PERF-01-DISPATCH/t16-spread128-bt32-bt64.json`
- T16 memcheck JSON:
  `PERF-01-DISPATCH/t16-spread128-memcheck.json`
- T1024 audit report:
  `PERF-01-DISPATCH/t1024-uniform256.md`
- T1024 benchmark JSON:
  `PERF-01-DISPATCH/t1024-uniform256-bt32-bt64.json`
- T1024 memcheck JSON:
  `PERF-01-DISPATCH/t1024-uniform256-memcheck.json`
- Persisted sanitizer, benchmark, and pytest transcripts:
  `PERF-01-DISPATCH/logs/`

The T16 benchmark JSON SHA256 is
`4d913574ad38dfa2b60dfbafa61484660e29dfa5e028660b3a463aa33224e151`.
The T1024 benchmark JSON SHA256 is
`cc5598c2d0fa633a97e86a948c8a7ab9d9e941245e89520acb18cc010b09ce0d`.
The first production plan selects BT32 with auto kernel tile zero. Production
dispatch is unchanged.

## T16 measurement

The case is T16, top-k 8, spread128. It selects 128 assignments across 128
distinct experts. BT32 measured a 1.481216 ms GPU median and BT64 measured
1.902880 ms. Both used two warmups and five measured AB/BA pairs. Both used
128 actual scan jobs and 260/258 allocator slots. Relative L2 was zero.

T16 launch grid-Y is 128 for both layouts because the
`min(assignments, assignments / BT + 256)` bound selects 128. Commands,
artifact hashes, guard output, and limits are in the T16 subreport.

## T1024 measurement

T1024 uses 8192 assignments, 256 active experts, and 32 assignments per
expert. Device metadata reports 256 actual scan jobs and 256 packed slots
for both tiles. Each actual job has width 32.

The kernel launch grid-Y is not the actual job count. `channel_grouped.cuh`
computes `jobs = min(assignments, assignments / BT + 256)` and launches
gate/up and down with that Y dimension. For this case the launched grid-Y is
512 for BT32 and 384 for BT64. The kernel checks
`job >= groups.info->jobs`, so each x index has 256 inactive BT32 Y slots and
128 inactive BT64 Y slots. The actual populated job metadata count is 256.

| Metric | BT32 | BT64 |
|---|---:|---:|
| actual scan jobs | 256 | 256 |
| job width | 32 | 32 |
| launched grid-Y | 512 | 384 |
| inactive Y slots per x index | 256 | 128 |
| padded compute slots | 8192 | 16384 |
| padding utilization | 1 | 0.5 |
| workspace bytes | 56,989,184 | 56,988,160 |

The five-pair GPU median is 4.079776 ms for BT32 and 5.064704 ms for BT64.
BT32 is 19.446904% lower. Wall medians are 4.098617 and 5.080800 ms.
Both paths produced checksum `-9472798`, `max_abs=0`, and relative L2 zero.

Details, hashes, commands, and limits are in the T1024 subreport.

## Verification

Persisted memcheck log
`PERF-01-DISPATCH/logs/t1024-memcheck.log`
(SHA256 `5f3b0e10af089d585ef07a7d192bd60ba4a6bc0d027e930a7add7fe8fe6eea1f`)
contains:

```text
========= ERROR SUMMARY: 0 errors
exit code: 0 | xid rows: 203 -> 203 | new: 0
clean: no new Xid
```

Persisted benchmark log
`PERF-01-DISPATCH/logs/t1024-benchmark.log`
(SHA256 `afdb254c264bb5e3ba501cfa9ba2be9dc38712ea9301a6ef22de8437cfe7a604`)
reports rc 0, Xid 203→203, and no trip. Its five sample arrays match the
formal JSON.

Persisted pytest log
`PERF-01-DISPATCH/logs/two-case-pytest.log`
(SHA256 `f9cc8b1c8006eb43497b2131d047acad6e73cf4789e8a8d61898b623328b815b`)
contains:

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

The T1024 memcheck JSON, SHA256
`34e15a7ef1a14548eac2e2333c386d15eba8d2edb56b5a432b692e59e120dfe9`,
contains the same route, job, workspace, and checksum metadata as the formal
benchmark. Sanitizer timings are not used as performance evidence.

## Decision boundary

The result supports evaluating BT32 for narrow, fully-active grouped
distributions. It does not justify changing production dispatch globally.
Production still selects BT64 at T1024 and leaves the kernel product tile
automatic.

The bank is synthetic and `ExpertSubsetKind::All`. The test covers quantize,
gate/up, SwiGLU, down, and routed reduction. It excludes EP/index/absent
experts, router selection, the shared expert, full-model logits, text
generation, PPL, and end-to-end throughput. No full-model speedup is claimed.
