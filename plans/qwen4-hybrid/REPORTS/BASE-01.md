# BASE-01 — Dense 回归冻结与每 rank 显存统计

状态：IN_PROGRESS
依赖：无
验收产物：可重跑的 TP1/TP2 baseline、每 rank memory JSON、冻结的权重 SHA

## 1. 冻结项

| 项 | 值 |
|---|---|
| 基线 commit | `9e83270` |
| GPU | 2× RTX 2080 Ti 22 GiB, SM75, NVLink, driver 580 |
| CUDA | 13.0 |
| 权重 | `models/Qwen3.8-27B-SQ8.gguf` 29975094656 B |
| KV | int8-protected（`--kv-cache-dtype int8-protected`） |
| chunk / context / slots | 8192 / 32768 / 2 |
| TP | 2, devices [0,1] |
| 测试 | `pytest components/shifter-runtime/tests -q` |

### golden md5

| 配置 | md5 |
|---|---|
| chunk=2048 SHI4 | `b3bc5dc8ca33c6d66423b6189785c992` |
| chunk=512 SHI4 | `9c5f7a77e9b6f9c9ef48cde24511f2b0` |
| 32K int8KV + A4-3P | **`e3b47efa24c3`**（所有 tile/swizzle/variant 均相同） |

### 吞吐基线（SQ8，预热后稳态）

| chunk / prompt | ms | tok/s |
|---|---|---|
| 2048 / 2048 | 665.4 | 3077.7 |
| 8192 / 8192 | 2767.0 | 2960.6 |
| 8192 / 32768 | ~13821–13910 | 2355.7–2371 |

## 2. 每 rank 显存 JSON（8192 chunk / 32K ctx / 2 slots）

见 `REPORTS/BASE-01-memory.json`。采集方式：`memory_per_rank()`（本次新增）。

### 实测（cudaMemGetInfo / nvidia-smi）

| 阶段 | GPU0 used | GPU1 used |
|---|---|---|
| baseline | ~840 | ~58 |
| after prepare | ~20920 | ~20148 |
| after bind | 同 prepare | 同 prepare |

GPU0 余量 **1071–1083 MiB**，GPU1 **1853 MiB**。
两卡报出的分配量相同，差异全部来自基线占用。

## 3. 与 27B 审计的对应

`wiki/topics/qwen27b-int8.md` §3 已记录完整分解。本任务只做冻结与可重跑，不新增优化。

## 4. TP1 对照 — 物理不可行

计划 §10 要求 BASE-01 提供"可重跑 TP1/TP2 baseline"。实测 TP1 被预算检查拒绝：

```
RuntimeError: CUDA memory budget for model weights:
  30288860160 bytes required, 22027829248 bytes available
```

30.29 GB 权重 vs 单卡 22.03 GB 可用。**27B SQ8 在 22 GiB 卡上 TP1 不可能成立**，
不是配置问题。计划 §7.1 对 Qwen4 的同类约束成立：EP2 每卡 15 Gi 参数是上限导向。

TP1 对照只能改用更小的模型（如需），或直接放弃该对照项。
**BASE-01 的 Dense 回归基准因此只有 TP2 一组，这是既有事实而非缺口。**

## 5. 结论

- Dense TP2 baseline 已冻结（见 §1/§2），权重 SHA 与 golden md5 记录在案
- TP1 对照物理不可行（见 §4）
- 显存与 `wiki/topics/qwen27b-int8.md` §3 一致，无新增偏差
