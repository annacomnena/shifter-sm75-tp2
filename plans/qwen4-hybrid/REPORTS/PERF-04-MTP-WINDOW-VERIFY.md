# PERF-04 — Qwen4 MTP 单窗口 Verify：正确性与端到端吞吐

日期：2026-12-09
设备：2 × RTX 2080 Ti（sm_75，TP2）
Artifact：`/dev/shm/qwen4-mtp-real-40l.shiftr`（40 层 W4/W5 + 真实 MTP，
25,149,233,408 B）；4 层诊断用 `/tmp/qwen4-mtp-real-4l.shiftr`
运行时：CUDA Graph，context 256，单 sequence，prefill chunk 128，
`temperature=0`，`ignore_eos=true`

所有 GPU 命令均经 `tools/safe_run.sh`；下列每次运行结束时 Xid 都是
`203 -> 203`，没有新增 Xid。

## 1. 结论

1. 原逐行 `verify_batch` 已改为**一次 M = k+1 的整窗 target pass**：
   `verify_qwen4_batch` 用 `execute_rectangular` 跑 `width=depth+1`，只对
   接受前缀做 fold / PLE / QSA / history 回滚，不再逐 row 串行。
2. 整窗 target 与普通 `width=k+1` rectangular target pass **逐元素完全相等**
   （4 层与 40 层 TP2 的探针均为 `0` 差异），部分接受后的状态恢复也按
   接受前缀重放，不与未来 token 混用。
3. 4 层日志中 `0.03125–0.046875` 的 logits 差异不是跨 token 污染或越界：
   - 替换窗口中后续 token 时，row 0/1 的 logits 完全不变，只有 row 2 改变；
   - 各层残差差异在 L0/L1 为 0 或 1 ULP，L2/L3 也只有 1–2 ULP；
   - 整窗 verify 与同状态、同 token 的普通 width-3 target pass 差异为 0；
   - width-3 与逐 token decode 的差异是 BF16 reduction order / MoE 路由
     翻转，40 层会放大，最大约 0.8 logits。
4. TP2 40 层、k=2 的 target pass 从约 35.5–38.3 ms 降到约 **19.5 ms**；
   24-token 端到端 k=2 从 49.79/51.27 提升到 **63.33/73.75 tok/s**
   （相对 PERF-03 逐行 verify 为 1.27×/1.44×），已接近关闭 MTP 的
   64.50/78.01 tok/s。
5. k=4/5 在 24-token Count 上因接受数增加也能达到 52–54 tok/s，但 Sky 随深度
   下降；短贪心 prompt 的折中深度仍是 k=1–2。

## 2. 4 层整窗 logits 差异诊断

### 2.1 因果探针

同一位置、宽度 3 的窗口，只替换后面的 token：

| 起始位置 | 替换后 row0/row1 差异 | row2 差异 |
| ---: | ---: | ---: |
| 4 | 0 | 0.0078125 |
| 5 | 0 | 0.025390625 |
| 6 | 0 | 0.046875 |
| 7 | 0 | 0.0234375 |

row 0/1 对后续 token 不敏感，row 2 才变化，说明 causal mask 与 KV 位置正确，
不存在 future token 污染。

### 2.2 逐层残差（start=6，ids `[16,478,220]`）

窗口执行与逐 token 执行对比：

- token 0：L0/L1 完全相同；L2（PLE 层）`pre` 相同，mixer 最大
  `0.000244`（30/8192 不同），post 最大 `0.000976562`（2977/8192）；
  L3 pre/mixer/post 最大 `0.000976562`–`0.00195312`。
- token 1：仅 L3 mixer 最大 `0.000488281`（981/8192），post 最大
  `0.0154266`（7136/8192）。
- token 2：仅 L3 mixer/post 最大 `0.000976562`。
- 宽度 2/3/4 与宽度 1 的首 token 对比呈相同模式，差异与窗口宽度无关。

这些量级是 BF16 的 1–2 ULP，而不是状态错位。

### 2.3 一个会翻转 argmax 的个例

`prefill=[1,2,3,4]`，先接受 token `5`，整窗 token 为 `[18168,2,3]`：

| 对比 | row0 | row1 | row2 |
| --- | ---: | ---: | ---: |
| 整窗 verify vs 普通 width-3（同状态） | 0 | 0 | 0 |
| width-3 vs 逐 token decode | 0.03125 | **0.7636719** | 0.03125 |

逐层看，L0 post 只有 `0.00195312`，L3 post row1 放大到 `0.0228271`；
这是 BF16 形状差异触发 MoE 专家路由翻转，不是 verify 路径引入的串行/越界
错误。40 层同状态 fresh probe：verify vs width-3 为 `0`，width-3 vs 逐 token
为 `0.328125 / 0.8125 / 0.7519531`，进一步确认差异来自 batch 形状与 BF16
累积。

因此：
- **整窗 verify 的数值契约**是对齐普通 rectangular target pass（已逐元素
  验证）；
- **不承诺**与逐 token decode 逐元素相等；MTP 接受判定使用整窗 target
  自身的 logits，这与 PERF-03-SMALL-M 已记录的 T=1 GEMV 与 T>=2 BT4
  reduction-order 差异一致。

## 3. 实现要点

- `native/program/planning/startup.cpp`：Qwen4 MTP + indexer 不再排除
  GDN replay records；新增 4 层与 TP2 的 geometry 选择。
- `native/execution/text.{h,cpp}`：`TextExecutionView` 增加
  `qsa_records`（raw keys + rotary，`[head + 2*rot, width, layers]`）和
  `ple_records`（PLE conv history）。ReplayRecords 路径下 QSA 只把 raw key
  写入 records，主状态由窗口内的 tail/KV group 推进；PLE 用 records 代替
  临时 workspace。
- `qwen3_5/cuda.cpp`：
  - 新增 `verify_qwen4_batch`：整窗 `execute_rectangular`，positions 为
    `frontier + min(j, valid-1)`，`width=depth+1`，`verification_parallel=true`。
  - `commit_qwen4_row`：`count<valid` 时先恢复 `verification_image`，再
    `replay_fold` 接受前缀；逐 PLE 层 `ple_state_extract`；QSA 用 records 的
    接受列重新 `qsa_indexer_update_kv`；最后 `history` / conditioning scatter。
  - `abort` 恢复被取消的整窗状态；`verification_parallel` 在事务提交/空闲时清除。
  - `fold_previous` 对 `qwen4_mtp()` 关闭。
- 4 层 `Layers3Heads32` 与 TP2 `Layers30Heads16` / `Layers3Heads16`：
  `replay/launch.h`、`fold_io.cuh`、`rtx5090/fold.cu`；record 校验允许
  `qk_heads=8, value_heads=16`。
- `ple_verify_records` 在 prepare 阶段用 **config hidden_size** 立即分配
  （此前用尚未赋值的成员 `hidden` 得到 0 字节，首次 capture 时懒分配触发
  `cudaMalloc: operation not permitted when stream is capturing`）。
- `test_qwen4_mtp_cuda.py` 增加“整窗 verify vs 普通 width-3”逐元素探针；
  事务检查在 4 层用 `atol=0.1`，40 层用 `atol=2.0` 以容纳 BF16 累积，
  不再要求与逐 token decode 逐元素相等。
- 整窗路径只用于 `batch==1`；`batch>1` 仍走原有的逐 row verify/commit
  回退，未改其数值路径。

## 4. 测试

| 测试 | 结果 |
| --- | --- |
| 4L TP1 eager + TP2 graph `test_qwen4_mtp_cuda.py` | **2 passed**（29.3 s） |
| 40L TP2 graph `-k 2` | **1 passed**（49.8 s） |
| 整窗 verify vs 普通 width-3 | `np.testing.assert_array_equal` 通过（4L、40L TP2） |
| Xid | `203 -> 203`，无新增 |

4L 事务测试日志：`logs/test-4l-tp1-tp2.log`；40L：`logs/test-40l-tp2.log`。

## 5. 窗口耗时（40L TP2，k=2，M=3）

`tools/qwen4_mtp_bench.py` 之外的内部 timing（10 轮）：

| 阶段 | 整窗后 | 逐行 verify（PERF-03） |
| --- | ---: | ---: |
| draft | 4.5–5.5 ms | 约 4.4 ms |
| target | **19.5–24.9 ms** | 35.5–38.3 ms |
| commit（含 fold/PLE/QSA） | 0.9–1.4 ms | 约 0.13 ms |
| 每轮总耗时（k=2） | 约 25–31 ms | 约 41 ms |

首轮 draft 33.6 ms / target 54.4 ms 是 capture+预热，后续轮次稳定。

## 6. 端到端吞吐

24 token、每条 prompt 3 轮取中位数；同一构建、同两条 prompt：

| 深度 | PERF-03 逐行 Count/Sky | **PERF-04 整窗 Count/Sky** | 整窗 vs 逐行 | 整窗 vs MTP-off (Count/Sky) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 64.53 / 79.88 | **64.50 / 78.01** | — | — |
| 1 | 58.00 / 64.05 | **60.73 / 78.74** | 1.05× / 1.23× | 94.2% / 100.9% |
| 2 | 49.79 / 51.27 | **63.33 / 73.75** | 1.27× / 1.44× | 98.2% / 94.5% |
| 3 | 40.05 / 44.09 | **60.40 / 59.84** | 1.51× / 1.36× | 93.6% / 76.7% |
| 4 | 34.27 / 36.26 | **54.28 / 52.74** | 1.58× / 1.45× | 84.2% / 67.6% |
| 5 | 29.44 / 30.98 | **52.44 / 46.34** | 1.78× / 1.50× | 81.3% / 59.4% |

接受率 / 每轮接受 token（Count / Sky）：

| 深度 | 接受率 | 接受 token/轮 |
| ---: | ---: | ---: |
| 1 | 1.000 / 0.833 | 0.917 / 0.769 |
| 2 | 0.824 / 0.600 | 1.556 / 1.091 |
| 3 | 0.560 / 0.414 | 1.556 / 1.091 |
| 4 | 0.536 / 0.316 | 1.875 / 1.091 |
| 5 | 0.441 / 0.261 | 1.875 / 1.091 |

每深度 3 轮的接受计数完全一致（例如 k=2 Count 为 `14/17`，k=4 Count 为
`15/28`）。

64 token、2 轮中位数：

| 深度 | PERF-03 逐行 Count/Sky | **PERF-04 整窗 Count/Sky** | 整窗 vs 逐行 | 接受率 Count/Sky |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 64.99 / 61.09 | **73.18 / 77.28** | — | — |
| 1 | 63.11 / 62.86 | **67.72 / 73.47** | 1.07× / 1.20× | 0.879 / 0.750 |
| 2 | 51.21 / 49.87 | **73.97 / 74.05** | 1.44× / 1.49× | 0.692 / 0.559 |
| 3 | 39.29 / 38.97 | **64.38 / 67.77** | 1.64× / 1.74× | 0.468 / 0.400 |

24-token 的 `k=1`/`k=2` 与关闭 MTP 基本持平，64-token 的 `k=2` 甚至略高
于关闭 MTP；短 prompt 的 `k>=3` 只增加 verify 成本。该结论与 PERF-03
的“k=1 最优、k=2 折中”一致，但整窗后 k=2 的绝对吞吐已接近基线。

输出序列方面：24-token 的所有深度与关闭 MTP 逐项一致；64-token 时所有
`k>=1` 深度共享同一序列，但在 Count 的 token 53、Sky 的 token 32 与关闭
MTP 分叉。这是批量 verify 与逐 token decode 在近似平票 token 上的 BF16
差异，且与深度无关（k=1/2/3 一致），不是 commit 状态随深度漂移。

## 7. 复现

```bash
# 整窗正确性 + 事务测试
PYTHONPATH=components/shifter-runtime/src:components/shifter-quant/python \
SHIFTER_QWEN4_MTP_ARTIFACT=/tmp/qwen4-mtp-real-4l.shiftr \
tools/safe_run.sh --timeout 3600 "Qwen4 4L MTP" \
  bash -c 'pytest -q components/shifter-runtime/tests/test_qwen4_mtp_cuda.py'

PYTHONPATH=components/shifter-runtime/src:components/shifter-quant/python \
SHIFTER_QWEN4_MTP_ARTIFACT=/dev/shm/qwen4-mtp-real-40l.shiftr \
tools/safe_run.sh --timeout 7200 "Qwen4 40L MTP" \
  bash -c 'pytest -q components/shifter-runtime/tests/test_qwen4_mtp_cuda.py -k 2'

# 24 token，深度 0..5，3 轮
PYTHONPATH=components/shifter-runtime/src:components/shifter-quant/python \
tools/safe_run.sh --timeout 14400 "Qwen4 24tok" bash -c \
  'for r in 1 2 3; do for d in 0 1 2 3 4 5; do \
     /home/annacomnena/miniconda3/bin/python3 tools/qwen4_mtp_bench.py \
       --depth $d --tokens 24; done; done'

# 64 token，深度 0..3，2 轮
PYTHONPATH=components/shifter-runtime/src:components/shifter-quant/python \
tools/safe_run.sh --timeout 14400 "Qwen4 64tok" bash -c \
  'for r in 1 2; do for d in 0 1 2 3; do \
     /home/annacomnena/miniconda3/bin/python3 tools/qwen4_mtp_bench.py \
       --depth $d --tokens 64; done; done'
```

## 8. 证据

- `PERF-04-MTP/throughput-24.jsonl`：3 轮 × 6 深度 × 2 prompt，36 行，
  含 serving timings 与 speculative 计数。
- `PERF-04-MTP/throughput-64.jsonl`：2 轮 × 4 深度 × 2 prompt，16 行。
- `logs/24tok.log`、`logs/64tok.log`：safe_run 原始输出，含 Xid 前后行。
- `logs/target-window-timing.log`：40L TP2 k=2 逐轮 draft/target/commit。
- `logs/test-4l-tp1-tp2.log`、`logs/test-40l-tp2.log`：测试输出。

## 9. 边界

- 只覆盖 context 256、单 sequence、两条短贪心 prompt；接受率与上下文、
  温度、任务类型相关，不能外推。
- 整窗 target 与逐 token decode 不逐元素相等；这是 BF16 reduction order
  与 MoE 路由翻转，测试以“整窗 vs 普通 rectangular target”为精确契约，
  事务状态用 4 层 `0.1` / 40 层 `2.0` 的 logits 上界。
- 24-token 贪心输出与关闭 MTP 一致；64-token 长序列可能在近似平票 token
  处分叉（所有 `k>=1` 同一序列），属于上述 BF16 差异，不作为逐 token 精确
  契约。
- 未覆盖长上下文、并发 batch、不同采样参数；`batch>1` 仍走逐 row 回退。
  也未把 MMA 分派扩展到 prefill `T<=16/128`，未做 hot embedding / resident
  proposal 对照。
- 40 层 TP2 的 `ple_verify_records` 现为惰性分配修复前会在首次 capture
  时失败；本次已在 prepare 立即分配。
