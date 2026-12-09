# PERF-03 / PERF-04 — Qwen4 MTP 端到端 decode 吞吐

日期：2026-12-09
设备：2 × NVIDIA GeForce RTX 2080 Ti（sm_75，TP2）
Artifact：`/dev/shm/qwen4-mtp-real-40l.shiftr`（40 层 W4/W5 + 真实 MTP，
25,149,233,408 B）
运行时：CUDA Graph，context 256，单 sequence，prefill chunk 128，
`temperature=0`，`ignore_eos=true`，两条固定 prompt；每个深度取多轮
`decode_tokens_per_second` 中位数。

所有 GPU 命令经 `tools/safe_run.sh`，每次运行结束 Xid 均为 `203 -> 203`。

> 本文件保留 PERF-03（小 M 形状分派、逐行 verify）与 PERF-04（单窗口
> M=k+1 verify）两个阶段的数据。实现与 4 层 logits 差异诊断见
> `PERF-04-MTP-WINDOW-VERIFY.md`。

## 结论（24 token，3 轮）

| 深度 | 修复前 Count/Sky | PERF-03 逐行 Count/Sky | **PERF-04 整窗 Count/Sky** | 整窗 vs 逐行 |
| ---: | ---: | ---: | ---: | ---: |
| 0（关闭） | 43.82 / 54.02 | 64.53 / 79.88 | **64.50 / 78.01** | — |
| 1 | 24.22 / 30.86 | 58.00 / 64.05 | **60.73 / 78.74** | 1.05× / 1.23× |
| 2 | 21.38 / 26.68 | 49.79 / 51.27 | **63.33 / 73.75** | 1.27× / 1.44× |
| 3 | 18.99 / 22.44 | 40.05 / 44.09 | **60.40 / 59.84** | 1.51× / 1.36× |
| 4 | 17.06 / 19.45 | 34.27 / 36.26 | **54.28 / 52.74** | 1.58× / 1.45× |
| 5 | 14.08 / 17.19 | 29.44 / 30.98 | **52.44 / 46.34** | 1.78× / 1.50× |

“修复前”为 `MTP-01` 第 13 节采集的历史数据；PERF-03 修复了小 M
GEMM/MAGMA 回退；PERF-04 把 target verify 从逐 row 串行改成一次
M=k+1 整窗。关闭 MTP 的基线也从 43.82/54.02 提升到 64.50/78.01，
原因包含 `T=1` GEMV 形状分派以及本轮之前已经进入构建的其他优化，
因此历史基线差异不能全部归因 MTP 修复。整窗后相对 MTP-off：

| 深度 | Count vs 关闭 | Sky vs 关闭 | 修复前 Count/Sky |
| ---: | ---: | ---: | ---: |
| 1 | 94.2% | 100.9% | 55% / 57% |
| 2 | 98.2% | 94.5% | 49% / 49% |
| 3 | 93.6% | 76.7% | 43% / 42% |
| 4 | 84.2% | 67.6% | 39% / 36% |
| 5 | 81.3% | 59.4% | 32% / 32% |

整窗后 `k=1`/`k=2` 基本与关闭 MTP 持平，`k=2` 是当前短贪心 prompt 的
折中深度；更深 draft 在 24-token Count 上因接受数增加仍有 52–54 tok/s，
但 Sky 随 draft 成本下降。PERF-04 中 target pass 从约 35.5–38.3 ms 降到
约 **19.5 ms**（M=3），commit 从约 0.13 ms 升到 0.9–1.4 ms，整体仍净收益。

## 24-token 明细

| 深度 | Count (tok/s) | Sky (tok/s) | 接受率 Count / Sky | 接受/轮 Count / Sky |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 64.50 | 78.01 | — | — |
| 1 | 60.73 | 78.74 | 1.000 / 0.833 | 0.917 / 0.769 |
| 2 | 63.33 | 73.75 | 0.824 / 0.600 | 1.556 / 1.091 |
| 3 | 60.40 | 59.84 | 0.560 / 0.414 | 1.556 / 1.091 |
| 4 | 54.28 | 52.74 | 0.536 / 0.316 | 1.875 / 1.091 |
| 5 | 52.44 | 46.34 | 0.441 / 0.261 | 1.875 / 1.091 |

每深度 3 轮的接受计数完全一致（例如 k=2 Count 为 `14/17`，
k=4 Count 为 `15/28`）。整窗 verify 的 logits 与普通 width-3 target
逐元素相等；与逐 token decode 的少量差异来自 BF16 reduction order /
MoE 路由翻转，详见 PERF-04。

## 64-token 复核（2 轮）

| 深度 | PERF-03 逐行 Count/Sky | **PERF-04 整窗 Count/Sky** | 整窗 vs 逐行 | 接受率 Count/Sky |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 64.99 / 61.09 | **73.18 / 77.28** | — | — |
| 1 | 63.11 / 62.86 | **67.72 / 73.47** | 1.07× / 1.20× | 0.879 / 0.750 |
| 2 | 51.21 / 49.87 | **73.97 / 74.05** | 1.44× / 1.49× | 0.692 / 0.559 |
| 3 | 39.29 / 38.97 | **64.38 / 67.77** | 1.64× / 1.74× | 0.468 / 0.400 |

64 token 时上下文更长，QSA/MoE 成本上升，Sky 的 24-token 高值回落；
整窗后 `k=2` 已与关闭 MTP 基本持平，趋势与 24-token 一致。24-token 的
贪心输出在所有深度与关闭 MTP 一致；64-token 的所有 `k>=1` 共享同一序列，
但在 Count token 53 / Sky token 32 与关闭 MTP 分叉（批量 verify 与逐 token
decode 的 BF16 平票翻转，与深度无关），见 PERF-04 边界。

## 复现

已固化到 `tools/qwen4_mtp_bench.py`（默认读取
`/dev/shm/qwen4-mtp-real-40l.shiftr`，`--depth 0` 关闭 MTP）：

```bash
PYTHONPATH=components/shifter-runtime/src:components/shifter-quant/python \
tools/safe_run.sh --timeout 14400 "Qwen4 24tok" bash -c \
  'for r in 1 2 3; do for d in 0 1 2 3 4 5; do \
     /home/annacomnena/miniconda3/bin/python3 tools/qwen4_mtp_bench.py \
       --depth $d --tokens 24; done; done'

PYTHONPATH=components/shifter-runtime/src:components/shifter-quant/python \
tools/safe_run.sh --timeout 14400 "Qwen4 64tok" bash -c \
  'for r in 1 2; do for d in 0 1 2 3; do \
     /home/annacomnena/miniconda3/bin/python3 tools/qwen4_mtp_bench.py \
       --depth $d --tokens 64; done; done'
```

## 证据

- `PERF-04-MTP/throughput-24.jsonl`：3 轮 × 6 深度 × 2 prompt（36 行），
  含 serving timings 与 speculative 计数。
- `PERF-04-MTP/throughput-64.jsonl`：2 轮 × 4 深度 × 2 prompt（16 行）。
- `PERF-03-MTP/throughput-24.jsonl`、`throughput-64.jsonl`：PERF-03
  逐行 verify 阶段的历史数据。
- `PERF-04-MTP/logs/`：safe_run 原始输出（含 Xid 前后行）、40L TP2
  target timing、4L/40L 测试日志。

## 边界

- 只覆盖 context 256、单 sequence、两条短贪心 prompt；接受率与上下文、
  温度、任务类型相关，不能外推为全部 workload 的最优 `k`。
- 未做长上下文、并发 batch 或不同采样参数的 MTP 扫描。
- 整窗 target 对齐普通 rectangular target pass；不承诺与逐 token decode
  逐元素相等（BF16 reduction order / MoE 路由）。
