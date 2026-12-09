# PERF-01 Grouped Tile Route-Distribution Sub-experiment

Status: **PARTIAL sub-experiment complete**. This report covers explicit
T1024 grouped-tile microbenchmarks for uniform64 and hot8 routes. It does not
cover shared-A8 optimization, fusion, end-to-end model latency, or the
PERF-02 communication overlap/adaptive scheduler task.

```text
device: GPU 0, NVIDIA GeForce RTX 2080 Ti, compute capability 7.5 (SM75)
base commit: 5793ac8283a37ca7007e45b7f261d2c6cef8e3ca
source state: uncommitted worktree
```

The persisted evidence directory retains the earlier working name
`PERF-02-ROUTE-DISTRIBUTIONS/`, but this content maps to PERF-01 grouped tile
evaluation. The directory name does not claim PERF-02 progress.

## Scope

Both cases use T1024, top-k 8, the same W4 gate/up, W5 down, A8 policies,
synthetic all-expert affine bank, input values, coefficient formula, and
production grouped chain. Router selection and the shared expert are
excluded. Production dispatch remains unchanged.

| Route | Rule | Active experts | Assignments/expert |
|---|---|---:|---:|
| uniform64 | `assignment % 64` | 64 | 128 |
| hot8 | `assignment % 8` | 8 | 1024 |

Both routes contain 8192 assignments. Each token has eight distinct expert
IDs. Coefficients use the same
`1 / (1 + assignment / 256 + (assignment & 3))` formula for both cases.

## Device schedule

The schedule statistics below come from device `GroupedInfo`, offsets, job
experts, and job columns, then check the route histogram.

| Metric | uniform64 BT32 | uniform64 BT64 | hot8 BT32 | hot8 BT64 |
|---|---:|---:|---:|---:|
| actual scan jobs | 256 | 128 | 256 | 128 |
| job width | 32 | 64 | 32 | 64 |
| padded compute slots | 8192 | 8192 | 8192 | 8192 |
| padding utilization | 1 | 1 | 1 | 1 |
| workspace capacity, bytes | 56,989,184 | 56,988,160 | 56,989,184 | 56,988,160 |
| workspace peak, bytes | 56,989,184 | 56,988,160 | 56,989,184 | 56,988,160 |

BT32 allocator capacity is 512 job slots and BT64 is 384. The observed
actual jobs use 256 and 128 slots respectively. Both routes have full tiles
in the measured jobs, but their contiguous expert reuse and kernel weight
access patterns differ.

## Timing

Each case used two warmups and five measured AB/BA pairs. CUDA events bracket
the complete manual grouped launch sequence. Values below are GPU medians.

| Route | BT32 GPU median, ms | BT64 GPU median, ms | BT64 change |
|---|---:|---:|---:|
| uniform64 | 3.770848 | 2.938880 | -22.06% |
| hot8 | 3.758080 | 2.787328 | -25.83% |

BT64 is faster in both of these T1024 distributions. The two tiles have equal
8192 padded slots because BT64 halves jobs and doubles job width. The
observed tile preference varies with the route. The specific causes remain
subject to profiling across expert reuse, weight cache traffic, and kernel
schedule.

The existing schedule-equivalence measurements remain distribution-dependent:
T16 spread128 favored BT32, T1024 uniform256 favored BT32, and these
uniform64/hot8 cases favored BT64. A single global tile choice is therefore
not justified by these four cases.

## Correctness and sanitizers

Both new cases have BT32 and BT64 checksum equality, `max_abs=0`, and relative
L2 zero. This verifies relative schedule equivalence, not an independent
semantic oracle.

Persisted memcheck logs contain:

```text
========= ERROR SUMMARY: 0 errors
exit code: 0 | xid rows: 203 -> 203 | new: 0
clean: no new Xid
```

Formal benchmark logs also report rc 0, Xid 203→203, and no trip. Hidden
outputs are checked finite for both paths before JSON emission.

## GPU pytest

The four-case GPU pytest:

```text
4 passed in 27.58s
exit code: 0 | xid rows: 203 -> 203 | new: 0
clean: no new Xid
```

The four cases are T16, uniform256, uniform64, and hot8. Final guard state:

```text
xid total: 203
xid last:  2026-12-07T11:47:07.209641+08:00
no trip set
```

## Commands

Each route run used the same extension and runner:

```bash
python3 /tmp/moe_dispatch_build/route_run.py \
  <uniform64|hot8> <2|5> <0|2> <output.json>
```

The complete four-case run can be reproduced without `/tmp` runner scripts.
The pytest fixture builds the extension, then each test invokes the native
benchmark and prints its complete per-case JSON:

```bash
tools/safe_run.sh --timeout 1800 "PERF01 distribution pytest" \
  python3 -m pytest -q -s \
  components/shifter-runtime/tests/test_moe_dispatch_bench.py \
  2>&1 | tee plans/qwen4-hybrid/REPORTS/PERF-02-ROUTE-DISTRIBUTIONS/logs/four-case-pytest-replay.log
```

The output records the fixture compile and all four printed JSON results.
Those results use two warmups and five measured AB/BA pairs. The persisted
formal JSON files remain the measured evidence from this run.

Memcheck runs were:

```bash
tools/safe_run.sh --timeout 1200 \
  "T1024 <route> memcheck" \
  compute-sanitizer \
  --injection-path /usr/local/cuda-13.0/compute-sanitizer \
  --tool memcheck --force-blocking-launches=yes --error-exitcode 97 \
  python3 /tmp/moe_dispatch_build/route_run.py \
  <route> 2 0 <route>-memcheck.json
```

Formal timing runs were:

```bash
tools/safe_run.sh --timeout 1200 \
  "T1024 <route> benchmark 2 warmups 5 ABBA pairs" \
  python3 /tmp/moe_dispatch_build/route_run.py \
  <route> 5 2 <route>-benchmark.json
```

All GPU commands ran through `tools/safe_run.sh`; no other GPU work ran
concurrently.

## Evidence files and hashes

| File | SHA256 |
|---|---|
| `PERF-02-ROUTE-DISTRIBUTIONS/uniform64-bt32-bt64.json` | `fc89cbdd0898b998807b24d06b85d5d59001fe7e9a6af01279ed0715d7c7c241` |
| `PERF-02-ROUTE-DISTRIBUTIONS/uniform64-memcheck.json` | `35c8edb9842b51da0fae3bacb69ac87c058164ce35bbaf8b617f7b8d2f496a69` |
| `PERF-02-ROUTE-DISTRIBUTIONS/hot8-bt32-bt64.json` | `67f4ec22c9f866c31b4f1c0ef4f84f45078c87dc72c8b984a4e86a9ad794812c` |
| `PERF-02-ROUTE-DISTRIBUTIONS/hot8-memcheck.json` | `c773944eb36f59ef7a48c1ae23008a47a585c1a3156db66165fcf1171de7178c` |
| `PERF-02-ROUTE-DISTRIBUTIONS/logs/uniform64-memcheck.log` | `0c20c7cd006f643ad1158ed988c0f25e10b6ac7784056806a24d1b7159bbd5f1` |
| `PERF-02-ROUTE-DISTRIBUTIONS/logs/uniform64-benchmark.log` | `afe1607683460818ef0936b51ab2e4dea5d1755c110012586653b2be8ab6e236` |
| `PERF-02-ROUTE-DISTRIBUTIONS/logs/hot8-memcheck.log` | `29aa703a10f290b635f85355a738d3918d3df1da760cd02cfda95b5c8e78077f` |
| `PERF-02-ROUTE-DISTRIBUTIONS/logs/hot8-benchmark.log` | `a53a73900468e8253e3818551606780f4c0195d7d549196690e7bc8592912b0a` |
| `PERF-02-ROUTE-DISTRIBUTIONS/logs/four-case-pytest.log` | `eeb01dab622a11aedaeb78f36eefc34133e0d3184c59ff4e19af6eb8db565556` |
| probe source | `b895f6f798109f9067ebbae2502e5ba8e3c4e3d8e7de663b17c4d4203ceef10e` |
| test source | `60e7b1e8c79ec64d5d1bade8b21ef58828aa3fb8b357a14e8c32a8ef3f4a3928` |
| SM75 extension | `14db22d4ba7434e19aaca471b0db713238415640a104bfdb0ca959ada9ce923d` |
| route runner | `8c92bfc628daa6dc03b269c48726b74dd0564aafcf45308ca07ecfc46176ac93` |

Existing T16 and uniform256 evidence was not overwritten.

## Verification limits and next step

Coverage is `ExpertSubsetKind::All`, a synthetic 256-expert bank, and the
grouped routed kernel chain. The run excludes EP placement, indexed or absent
experts, router selection, shared expert, full-model logits, generation, PPL,
and end-to-end latency. The route payload figures are lower bounds for
selected distinct planes, not observed DRAM traffic.

Future GPU-side histogram-driven tile selection would need to evaluate
`/tmp/moe_dispatch_build/route_run.py`'s recorded distributions without
introducing a device-to-host synchronization or extra launch in the hot path.
This round records that as a future direction only. It adds no TASKS.md
[`PERF-02`](../TASKS.md) communication-overlap or adaptive-scheduler change
and no default production heuristic.
