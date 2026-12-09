# Qwen4 并发性能骤降调查报告

日期：2026-12-09

调查对象：`models/Qwen4-35B-A3B-Shifter-W4W5.shiftr`

参考环境：2 × NVIDIA GeForce RTX 2080 Ti（SM75），TP2，CUDA Graphs，
context 4096，prefill chunk 512，BF16 KV，`max_sequences=8`

调查范围：普通 decode、生产 HTTP 调度、TP2 通信、MoE、小 M 投影分派和 MTP。
本次没有修改任何运行时代码。

## 调查结论

历史生产压测确实记录了严重并发断崖，但它是 PERF-03 修复前的基线。当前代码已
修复造成旧断崖的主要区块，即 SM75 上 `M>=2` 的 BF16 小批量投影退化。当前构建
尚无新的生产 HTTP C=1/2/4/8 数据，因此不能据此宣称端到端并发已经恢复。旧结果
只保留为修复前基线。

当前最值得优先验证的是输出头。Qwen4 的 `text.output_head` 是 BF16
`[248320, 2048]`。小 M 分派表中只有 `[248320, 2560]`，没有匹配
`N=248320, K=2048` 的专用条目。该输出头最终会进入通用 BF16 线性路径，
B>=2 时输出头开销随行数增长，并且 batch 路径使用单独的 CUDA Graph 缓存键。
这使输出头成为“当前生产并发是否仍有明显骤降”的首要嫌疑，但目前没有新的
端到端数据证明它是主因。

旧断崖的高置信根因已经明确。在 SM75 上，小 M BF16 GEMM 从 `M=1` 的 GEMV
切到无 split-K 的 `magma_sgemmEx_kernel` 后，HC 和 TP2 分片投影只启动极少量
CTA，造成整窗口约 10× 的 GPU 时间跳变。PERF-03 为已覆盖形状增加了小 M
SIMT/MMA 分派，并测得小 M no-head 窗口不再出现此前的约 118 ms 断崖。

## 1. 修复前基线

2026-12-08 的真实 OpenAI HTTP 压测覆盖 40 层 artifact、流式
`chat/completions`、每请求约 75 prompt token 和 64 输出 token。每档两轮：

| C | 聚合吞吐 tok/s | 相对 C=1 | 单流 tok/s | TTFT P50 ms | TPOT P50 ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 47.62 | 1.000× | 47.62 | 207.6 | 14.18 |
| 2 | 14.25 | 0.299× | 7.12 | 377.7 | 137.21 |
| 4 | 26.49 | 0.556× | 6.62 | 785.5 | 140.85 |
| 8 | 44.77 | 0.940× | 5.60 | 1352.6 | 152.29 |

数据记录于 [TASKS.md](../TASKS.md#L75-L80)。C=1→2 的聚合吞吐下降 70.1%，
TPOT 增加 9.68×。C=2→8 可随 batch 路径近线性扩大聚合产出，但单流 TPOT 始终
约为 C=1 的 9.7–10.7×，说明主要问题位于每次批量执行的 GPU 成本，HTTP 层
仍能并行调度请求。

同一时期的纯 GPU CUDA event 测量为：

| B | 整次 decode ms | 相对 B=1 | 每 token 时间 ms |
| ---: | ---: | ---: | ---: |
| 1 | 12.30 | 1.00× | 12.30 |
| 2 | 131.35 | 10.68× | 65.67 |
| 4 | 137.71 | 11.20× | 34.43 |
| 8 | 140.69 | 11.44× | 17.59 |

纯 GPU 路径已经复现约 10× 跳变，因此 HTTP 或采样开销无法解释旧断崖。
旧结果来自修复前构建，不能代表当前代码状态。

## 2. 已确认根因与已修复部分

### 2.1 SM75 小 M BF16 投影退化

SM75 没有 BF16 Tensor Core。未注册的小 M BF16 形状通过
`cublasGemmEx(..., CUBLAS_COMPUTE_32F, ...)` 执行，`M>=2` 落到
`magma_sgemmEx_kernel`。历史窗口 profile 测得该 kernel 占
119.44 ms，占整窗 95.3%。主要问题是 CTA 数量极低，算术量随 batch 增加只占
很小部分。

PERF-03 补充了 HC 和 2048 宽投影的小 M 分派：

- HC `[256,8192]`、`[8192,256]`、`[4,8192]` 与 TP2 分片
  `[4096,2048]`、`[256,2048]` 在 `T<=8` 使用按 token 批量复用权重的
  SIMT 内核。
- 文档记录修复后 no-head 窗口 `M=1/2/3/4/8` 为
  `11.11/12.00/13.40/14.95/20.29 ms`，不再出现旧版约 118 ms 的跳变。
- 同一 nsys 窗口内 `magma_sgemmEx_kernel` 从 119.44 ms 降为 0。

见 [PERF-03-SMALL-M.md](PERF-03-SMALL-M.md#L21-L33)。

### 2.2 原始窗口日志与文档数值存在口径差异

现有原始日志 `/tmp/qwen4-win-final.log` 记录了较保守的 TP2 eager no-head
窗口：

| M | no-head ms | 首列 head ms | 全部列 head ms | head 增量 ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 17.197 | 18.015 | 18.516 | 1.319 |
| 2 | 20.655 | 21.984 | 27.168 | 6.513 |
| 4 | 22.127 | 24.408 | 29.395 | 7.268 |
| 8 | 28.483 | 29.889 | 34.657 | 6.174 |

该日志没有出现小 M 的 MAGMA 断崖，但 M=1 到 M=8 的 no-head 窗口仍从 17.197
增至 28.483 ms，为 1.66×。这与
[PERF-03-SMALL-M.md](PERF-03-SMALL-M.md#L21-L30) 中
`11.11→20.29 ms` 的记录不同。在现有 `/tmp` 与报告目录中未找到能够逐项复现
`11.11/12.00/13.40/14.95/20.29` 的原始 timing 日志。

因此本报告把这些较小值标为“文档记录值”，并用原始日志做保守对照。两项数据均
支持小 M MAGMA 断崖已经消失，但两者不能混合相减，当前复测应重新建立同构建、
同 artifact 的基线。

## 3. 当前未验证的首要候选

### 3.1 BF16 输出头没有匹配 `K=2048` 的专用分派

artifact 元数据确认配置为 `hidden_size=2048`、`vocab_size=248320`。物理对象
记录确认 `text.output_head` 为 BF16 `[248320, 2048]`。输出头在
[cuda.cpp](../../../components/shifter-runtime/src/shifter/recipes/shifter/qwen3_5/cuda.cpp#L504-L507)
中通过普通 `project()` 执行。

BF16 分派表中只有 `[248320, 2560]` 条目，见
[bf16_dispatch.cpp](../../../components/shifter-runtime/src/shifter/kernels/cuda/linear/projection/bf16/bf16_dispatch.cpp#L50-L54)。
缺失 `[248320, 2048]` 后，通用条件 `(k == 2048 || n == 2048)` 会把它导回
`dense_bf16_head`，见
[bf16_dispatch.cpp](../../../components/shifter-runtime/src/shifter/kernels/cuda/linear/projection/bf16/bf16_dispatch.cpp#L115-L119)。
该输出头因此仍走通用 BF16 GEMM 或 cuBLAS dense 路径，没有使用本轮针对
2048 宽小 M 投影新增的内核。

原始日志显示输出头增量随输出行数从 M=1 的 1.319 ms 增长到 M=2..8 的
6.174–7.268 ms。该增量已足以造成多请求服务中的额外固定成本，但其对端到端
C=1→8 的比例还需要生产路径 profile。

### 3.2 batch 路径与单请求路径使用不同的 graph 入口和缓存键

Python 执行层对单 token 使用普通 `program.execute(...)`，多请求 decode 使用
`program.execute_decode_batch(...)`，见
[execution.py](../../../components/shifter-runtime/src/shifter/recipes/types/cuda/execution.py#L98-L141)。
两者进入 native 后分别使用独立 CUDA Graph cache：

- 单请求键由 slot、count、output 数和 verify 状态组成。
- batch 键由 batch、width、valid、record、fold 状态组成。

见 [cuda.cpp](../../../components/shifter-runtime/src/shifter/recipes/shifter/qwen3_5/cuda.cpp#L987-L996)
和 [cuda.cpp](../../../components/shifter-runtime/src/shifter/recipes/shifter/qwen3_5/cuda.cpp#L1128-L1136)。
因此小 M 投影分派修复只证明了 batch 内部的宽度计算不再落入旧 MAGMA 路径，
生产 C>=2 的 batch graph 性能仍待复测。

### 3.3 TP2 同步和 MoE 小 M 固定成本

TP2 的 attention 和 MoE contribution 都要执行集群内 P2P 汇合。每次
`p2p_sum_contribution_bf16()` 先启动一个单线程
`p2p_sync_kernel`，再启动数据求和 kernel，见
[p2p_allreduce.cu](../../../components/shifter-runtime/src/shifter/kernels/cuda/elementwise/p2p_allreduce.cu#L246-L298)。
多行的 copy 量增加，但 barrier 和跨设备可见性等待属于固定成本。

PERF-03 的 M=1/M=2/M=3 窗口归因记录 TP2 `p2p_sync` 为
6.42/5.03/0.64 ms，MoE 为 2.10/2.92/4.30 ms，见
[PERF-03-SMALL-M.md](PERF-03-SMALL-M.md#L143-L164)。这些数字的 M=3 P2P 低于
M=2，说明窗口的投影总和受 launch/correlation 重叠影响，单次运行结果不能代表
完整固定开销。它们仍能确认 TP2 和 MoE 是小 M 窗口的显著剩余成本。

当前缺少 B=1..8 的完整 nsys 分解，无法确定输出头、P2P、MoE 各自对新的端到端
并发下降贡献多少。

## 4. 调度与端到端延迟放大

调度器在 decode 可运行时会优先 decode，每四次竞争迭代才推进一次 prefill，
同时把自动 prefill 预算限制到 512 token，见
[scheduler.py](../../../components/shifter-runtime/src/shifter/runtime/scheduler.py#L423-L446)。
这会保护 decode 吞吐，但会让并发请求的 TTFT 排队上涨。

历史 TTFT P50 从 C=1 的 207.6 ms 增到 C=8 的 1352.6 ms，为 6.51×。这个
趋势与短 prefill chunk、竞争顺序和共享 backend 串行执行相符。它解释尾部
TTFT，不能解释旧纯 GPU decode 已经复现的约 10× TPOT 断崖。

调度器中只有 `C=1` 可以请求 token-only greedy 路径，见
[scheduler.py](../../../components/shifter-runtime/src/shifter/runtime/scheduler.py#L500-L506)。
当前 native recipe 未暴露 `execute_with_argmax` 或
`supports_token_only_greedy`，因此实际仍走普通执行和 score buffer。这条代码
不构成新的性能主因，但复测时需与采样模式一起记录，不能把不同采样路径的结果
混合比较。

## 5. MTP 并发额外风险

MTP 单序列验证已有批量入口，且历史测试中 TP2 graph 的 k=2 通过。但
Qwen4 MTP 的多序列验证会逐行调用 `verify_qwen4_row()`，见
[cuda.cpp](../../../components/shifter-runtime/src/shifter/recipes/shifter/qwen3_5/cuda.cpp#L1964-L1986)。
该路径会重复窗口与状态事务开销，普通 decode batch 的结论尚不能直接外推到
多序列 MTP。

应同时披露现有 MTP 事务失败日志。`/tmp/qwen4-mtp-debug4.out` 记录了一次四层
TP1 eager 事务在第 2 轮 `commit` 时抛出
`IndexError: tensor exceeds backing memory`。这是事务边界问题，普通
非投机并发断崖的诊断需与这条 MTP 路径分开。在其修复或复测前，MTP 并发容量
仍属未验证状态。

## 6. 优先级

| 优先级 | 项目 | 当前判断 | 置信度 |
| --- | --- | --- | --- |
| 已解决证据 | 旧 `M>=2` 小 M MAGMA 断崖 | 根因和修复合入均已确认，原始日志无 MAGMA 断崖 | 高 |
| P0 验证项 | 当前构建的真实 HTTP 并发 | 旧生产结果早于 PERF-03，当前状态未知 | 高 |
| P1 待测 | BF16 `[248320,2048]` 输出头 | 无专用分派，通用 BF16 路径；日志显示 6–7 ms 增量和随行数增长 | 中高 |
| P1 待测 | TP2 P2P 与 MoE 小 M | 有固定成本 profile 证据，缺 B>=2 完整归因 | 中 |
| P2 待测 | batch graph 生命周期 | 独立缓存键，尚无冷启动、稳态和 graph 回退分解 | 中 |
| P2 已识别 | prefill/decode 调度 | 解释 TTFT 增长；旧 GPU TPOT 断崖另有独立证据 | 中高 |
| 风险 | Qwen4 多序列 MTP | 逐行 verify 和一次 commit 失败，当前仍属未验证状态 | 中高 |

## 7. 无需改代码的复测方案

以下步骤应使用同一当前构建和同一 artifact，先记录构建时间、artifact 大小与
hash、GPU 温度和时钟。每组至少预热后再取 3–5 轮中位数。

1. 先跑 C=1/2/4/8 的新生产 HTTP 基线，保持相同 prompt、采样参数、输出长度、
   context 和 prefill chunk。记录 aggregate tok/s、逐请求 tok/s、TTFT
   P50/P95、TPOT P50/P95、吞吐增益和错误率。修复前的
   `47.62/14.25/26.49/44.77` 作为历史对照。
2. 用 native API 做 decode-only B=1/2/4/8，分别测 no-head、首列 head、
   全部列 head。判断生产路径是否仍在 C=1→2 骤降，以及输出头是否产生
   随 B 增长的成本。
3. 对 B=1/2/4/8 采 nsys/NVTX，至少分开统计 BF16 projection、MAGMA
   输出头 kernel、TP2 sync/求和、MoE route/quantize/grouped GEMM、
   attention/GDN/HC、graph launch、host 等待和 H2D/D2H。
4. 分别测 graph 冷启动和稳态。记录 B 的 graph cache 命中、
   `graph_oom_fallbacks`、首次 capture 时间与第二次执行的 event 时间。
5. 做 TP1/TP2 对照，并在 TP2 下做 B=1/2/4/8 的 p2p sync 次数和耗时统计；
   如显存允许，做 eager/graph A/B。
6. 用真实 route trace、均匀 route 和集中 route 各测 B=2/4/8，检查 MoE
   padding、每专家行数和 rank 间分配是否形成新的阶跃。
7. 只对当前已验证有限形状跑 BF16 投影对照。输出头 `[248320,2048]` 可用现有
   通用路径做计时和 correctness A/B，先确认收益，再另立修复任务。
8. 普通非投机 decode 与 MTP k=1/2 分开测。MTP 同时覆盖单序列和多序列，
   并复跑四层 commit 事务；在 commit 失败复现前，不把它计入普通并发容量。

## 8. 证据边界

- 旧 HTTP 和旧 GPU batch 数字是历史实测，本次没有重跑，不能代表当前构建。
- PERF-03 的修复证据覆盖小 M projection 和小 M no-head 窗口，覆盖 MTP target
  验证。新的生产 C>=2 HTTP batch、完整输出头成本和多序列 MTP 仍待覆盖。
- 当前沙箱看不到 `/dev/nvidia*`，`nvidia-smi` 无法完成驱动通信，因此本次无法
  追加 GPU 或 HTTP 实测。升级权限的请求曾被中断。
- artifact 元数据和物理张量形状来自当前文件；窗口与 kernel 证据来自现有
  `/tmp` profile 和报告日志。报告中的原始窗口日志与 PERF-03 文档数值存在
  未解释差异，已在上文分别标明。
- 没有修改任何运行时代码。工作区原本已有大量未提交变更，本次只新增本报告。

## 9. 最终判断

旧生产并发骤降的首要根因已经修复。当前缺失的是当前构建下的端到端验证。
重建 C=1/2/4/8 生产基线后，应优先检查
`[248320,2048]` BF16 输出头，再使用 B>=2 nsys 归因 TP2 P2P 与 MoE。若新生产
基线已恢复，则本问题的剩余范围是可解释的小 M 固定成本和 TTFT 排队。若新基线
仍出现阶跃，输出头与 batch graph 路径应有最高排查优先级。
