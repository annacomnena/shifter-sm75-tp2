# PERF-06 — Qwen4 40L TP2 当前 prefill / decode 基准

日期：2026-12-09
设备：2 × RTX 2080 Ti（sm_75），TP2
Artifact：`/dev/shm/qwen4-mtp-real-40l.shiftr`（40 层 W4/W5 + 真实 MTP）
运行时：CUDA Graph，context 4096，prefill chunk 512，单 sequence，
`temperature=0`，`ignore_eos=true`

GPU 命令均经 `tools/safe_run.sh`；正式跑和 serve smoke 的 Xid 均为
`203 -> 203`，无新增 Xid。

## 结论

- Prefill 在 452–1887 prompt token 区间稳定在 **1.81–1.91 k tok/s**；
  124 token 的短 prompt 为 1.00 k tok/s（首个 chunk 的固定开销占比高）。
- Decode 128 token 预热后 5 轮中位数：**关闭 MTP 78.9 tok/s，
  MTP k=1 84.6，k=2 88.1，k=3 83.4**。k=2 是最佳点，比关闭 MTP 高约 11.7%。
- k=2 的接受 token/轮约 1.35，接受率约 68.2%。
- 服务器启动（40L TP2、context 4096、BF16 KV、MTP2、CUDA Graph）约
  **46.4 s**；权重 26.16 GiB、state 0.39 GiB、workspace 0.12 GiB。

## Prefill

同一服务预热后，每个长度跑 3 次取中位数；`MTP on/off` 对 prefill 无影响，
下表为关闭 MTP（k=2 的同长度差异在 ±3% 内）：

| prompt tokens | prefill 秒（中位） | prefill tok/s（中位） | 3 次范围 |
| ---: | ---: | ---: | ---: |
| 124 | 0.1237 | 1002.3 | 912.1–1080.2 |
| 452 | 0.2492 | 1813.9 | 1813.4–1814.9 |
| 944 | 0.4947 | 1908.0 | 1906.7–1911.1 |
| 1887 | 0.9980 | 1890.7 | 1890.2–1892.8 |

`prefill tok/s = prompt_tokens / performance.prefill_seconds`，来自 serving
timings，不含 tokenization 和首 token 等待。

### 一次 prefill 的全路径分解

同一组 prompt 长度，先按该长度预热一次，再跑 3 次取中位数。各列含义：

- `tokenization`：`prepare_request` 的 tokenizer/模板/参数解析耗时；
- `queue`：请求进入 scheduler 到开始执行；
- `prefill`：scheduler 记录的模型 prefill 执行时间；
- `full path`：`tokenization + queue + prefill`（一次 prefill 端到端）；
- `TTFT`：从 `prepare_request` 开始到第一个 token 可见（比 full path 多采样/发射）；
- `complete wall`：`complete(max_tokens=1)` 的调用墙钟，不含前面的 tokenization。

| prompt tokens | tokenization | queue | prefill | **full path** | TTFT | complete wall |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 124 | 0.92 ms | 0.39 ms | 119.9 ms | **121.2 ms** | 121.9 ms | 121.2 ms |
| 452 | 2.78 ms | 0.32 ms | 260.4 ms | **263.5 ms** | 264.3 ms | 261.8 ms |
| 944 | 5.62 ms | 0.28 ms | 514.3 ms | **520.2 ms** | 520.9 ms | 515.7 ms |
| 1887 | 10.74 ms | 0.45 ms | 1040.9 ms | **1052.1 ms** | 1054.9 ms | 1044.3 ms |

即当前 40L TP2、context 4096、chunk 512 下，**约 1.9k token 的一次
prefill 全路径约 1.05 s**；约 1k token 约 0.52 s。tokenization 在 1.9k
token 时约 10.7 ms（约全路径的 1%），queue 在单请求下不到 1 ms，主要成本
仍是模型 prefill。原始 3 轮数据在 `logs/prefill-full-path.log`。

## Decode

固定短 prompt，128 output token，预热一次 64-token 请求后连续跑 5 次取中位数：

| 配置 | decode tok/s（中位） | 5 次范围 | 接受 token/轮 |
| --- | ---: | ---: | ---: |
| MTP off | 78.90 | — | — |
| MTP k=1 | 84.60 | — | 0.92 |
| **MTP k=2** | **88.12** | — | **1.35** |
| MTP k=3 | 83.45 | — | 1.49 |

另一次把 decode 放在长 prefill 之后（GPU 已升温）的 128-token 测量：
`off 83.76 / k=2 92.31 tok/s`，趋势相同；绝对值和预热方式有关，报告采用
预热后 5 轮中位数。

## 启动命令

源码树未安装 `shifter._cuda`，用 `tools/qwen4_serve.py` 注入
`build-sm75` 的 CUDA 扩展后再调用正式 `shifter serve`：

```bash
cd /home/annacomnena/shifter-sm75
PYTHONPATH=components/shifter-runtime/src:components/shifter-quant/python \
tools/safe_run.sh "Qwen4 40L TP2 MTP2" \
  /home/annacomnena/miniconda3/bin/python3 tools/qwen4_serve.py \
  -m /dev/shm/qwen4-mtp-real-40l.shiftr \
  --served-model-name qwen4 \
  --tensor-parallel 2 --devices 0 1 \
  --context-size 4096 --prefill-chunk-size 512 \
  --speculative mtp --speculative-tokens 2 \
  --host 0.0.0.0 --port 8000
```

关闭 MTP：

```bash
... --speculative none
```

API 模型 ID 为 `qwen4`。启动完成后可检查：

```bash
curl -s http://127.0.0.1:8000/v1/models
```

若不用 `safe_run` 守卫，去掉 `tools/safe_run.sh "..."` 前缀直接运行
`python3 tools/qwen4_serve.py ...` 即可。

## 证据

- `logs/prefill-decode-medians.log`：prefill 与 k=0/2 decode。
- `logs/prefill-full-path.log`：tokenization/queue/prefill/TTFT 的 3 轮分解。
- `logs/decode-warm-k0-k2.log`、`logs/decode-warm-k1-k3.log`：预热后
  k=0/1/2/3 各 5 轮。
- `logs/serve-smoke.log`：正式 CLI 启动到 HTTP ready 的输出。

## 边界

- 只测单 sequence、context 4096、两条短贪心 prompt；并发、长上下文和不同
  采样参数会改变 decode 速率。
- Prefill 采用 512 chunk；短 prompt 的固定开销与 chunk 边界会影响首段速率。
- Decode 数值对预热和 GPU 时钟状态敏感；本报告用预热后 5 轮中位数，
  不把冷启动 `qwen4_mtp_bench.py` 的单轮值作为结论。
