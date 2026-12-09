# Qwen4-35B-A3B 任务清单

基线 commit：`9e83270`（fork `annacomnena/shifter-sm75-tp2`，分支 `sm75`）
计划：`plans/qwen4-hybrid/PLAN.md`（v1.1）
状态：TODO / IN_PROGRESS / PASS / FAIL / BLOCKED

第一轮开工项（计划 §12）：**Q4-00、BASE-01、QT-01/02、MOE-01**，并行 WP-01/MTP-01 manifest，先做 PLE-01 的 CPU reference fixture。

| ID | 工作项 | 依赖 | 状态 | commit / 报告 |
|---|---|---|---|---|
| Q4-00 | 锁定 checkpoint/config/tokenizer/reference | 无 | **PASS**（config + 64,361 张量清单锁定；1 项遗留矛盾见下） | `REPORTS/Q4-00.md` |
| BASE-01 | Dense 回归冻结 + 显存统计 | 无 | **PASS** | `REPORTS/BASE-01.md` |
| WP-01 | Weight Placement manifest 与峰值规划 | BASE-01, Q4-00 | **PASS**（20 项；8 项容量与实测 ±5%；TP1 22.84 GiB 超设备） | `REPORTS/WP-01.md` |
| MTP-01 | 原生 MTP config/tensor alias/state 审计 | Q4-00 | **AUDIT PASS**（冻结 config/alias/state 契约） | `REPORTS/MTP-01.md` |
| QT-01 | Q8 Reader + CPU reference decode | BASE-01 | **PASS**（25 项差分对齐官方，抓 3 个静默 bug） | `REPORTS/QT-01.md` |
| QT-02 | Progressive W4/W5 + W8 CPU encoder/decoder | QT-01 | **PASS**（真实 codec，确定性位精确，bpw 4.2578/5.2578/8.0078） | `REPORTS/QT-02.md` |
| QT-03 | Streaming Native Artifact writer/schema | QT-02, Q4-00 | **PARTIAL → 基本完成**（artifact-resume 23 passed、CPU converter 10 passed，且全量 40L `Qwen4-35B-A3B-Shifter-W4W5.shiftr` 已完成转换与 C++/GPU 加载消费） | `REPORTS/QT-03.md` |
| QT-03 实权重验证 | 官方 E4M3 FP8 → W8/W4 原生对象 | QT-03 | **PASS（单专家）**（3 个投影与官方 FP32 解码逐元素相同，6 个原生对象读回通过） | `REPORTS/QT-03-QWEN4-FP8.md` |
| MOE-01 | 现有 SQ4/SQ5 SM75 synthetic 验证 | BASE-01 | **PASS**（21+10 位精确，736 SASS IMMA，17 配置 sanitizer 0 错，FP32 oracle 2.7e-4，零 Xid） | `REPORTS/MOE-01.md` |
| MOE-02 | W8A8 Routed + Shared A8 验证 | MOE-01 | **PARTIAL**（真实双专家 production entry 有运行证据；独立 CPU oracle、affine bank、边界契约和生产 TextRun 未验收） | `REPORTS/MOE-02-PRODUCTION.md` |
| MOE-03 | P codec tile decode + Grouped INT8 | MOE-02, QT-02 | **PASS**（14 项；A1S1+G8 共 6/6 位精确；G16 差异定性为 2^(bits-3) 真实差异） | `REPORTS/MOE-03.md` |
| EP-01 | 物理 Bank 分片 / 双 offset / owned mask | MOE-01 | **PASS**（12 项 + sanitizer 0；分片比例 0.500 实测字节，7.98 GiB/卡） | `REPORTS/EP-01.md` |
| EP-02 | Global Route + FP32 local sum + AR | EP-01, MOE-02 | **PASS**（CPU 参考 7/7、GPU 23 项含真实 NVLink 双线程握手、sanitizer 0） | `REPORTS/EP-02.md` |
| EP-03 | 专家内 TP2 对照（EP2 同源） | EP-02, MOE-03 | TODO | |
| EP-04 | 可选 trace-balanced EP / Hybrid | EP-03, Q4-04 | TODO | |
| Q4-01 | Qwen4 Recipe + loader + HC | Q4-00, QT-03 | **PASS**（28 项；HC 与官方 1.4e-7；5 变体全检出；Recipe 6 region 中 4 复用） | `REPORTS/Q4-01.md` |
| EMB-01 | Token Embedding GPU baseline + CPU Gather | Q4-01, WP-01 | **PASS**（22 项；BF16 绕开 Xid 风险；data_offsets 判 alias；7 种 chunk 逐位） | `REPORTS/EMB-01.md` |
| EMB-02 | GPU vocab TP2 LM Head + reference sampling | Q4-01, MOE-02, WP-01 | **PASS**（22 项；head 是 BF16 非 int8；vocab 无 padding；采样跨 rank 共享归一化） | `REPORTS/EMB-02.md` |
| PLE-01 | 官方 N-gram hash 与行布局 reference | Q4-00 | **PASS**（23/23 差分通过，抓 2 个静默 bug） | `REPORTS/PLE-01.md` |
| PLE-02 | CPU 一份表、RAM/mmap + 同步 Gather | PLE-01, WP-01 | **PASS**（26 项；row 与 golden 逐位同；每 position 恒定跨 11 文件；分散 125µs） | `REPORTS/PLE-02.md` |
| PLE-03 | Pinned staging、异步预取与 cache 对照 | PLE-02, Q4-02 | **PASS**（19 项；gather 125.5→38.3µs；预取 1.8×；cache 局部性 0.00/0.0017 判否） | `REPORTS/PLE-03.md` |
| Q4-02 | PLE injection & per-sequence history | Q4-01, PLE-02 | **PASS**（28 项；官方 5.4e-7；跨 chunk/逐 token 位精确 0.0；prefix 尾部九列） | `REPORTS/Q4-02.md` |
| Q4-03 | QSA Reference + H8/KV1 | Q4-00, Q4-01 | **PASS**（25 项；6 个非直觉点；20KiB=10层；H8/KV1≠indexer） | `REPORTS/Q4-03.md` |
| Q4-04 | 完整 hybrid short-context inference | EP-02, MOE-03, Q4-02, Q4-03, EMB-01/02 | **PASS（主链路）**（全量 40L W4W5 `TP=2` 短/长上下文与 HF FP32 对拍及 `graphs=True` 零漂移均通过；多语种 PPL 评测待补） | `REPORTS/Q4-04.md` |
| MEM-01 | MoE/Linear 串行 microbatch & planner | EP-02 | **PASS**（26 项；判定 planner 为新；负结论 2048 只值 2.6%；收敛点 71494；位精确 0.0） | `REPORTS/MEM-01.md` |
| MEM-02 | 弹性 KV/Indexer Pool | Q4-03 | **PASS**（29 项；判定已有 attention/缺 indexer；12 vs 15 过准入；引用计数；rollback 恢复映射） | `REPORTS/MEM-02.md` |
| INDEXER-KV | Indexer KV 布局 + D128 变换 + 组压缩 + append 接线 | MEM-02 | **PASS**：storage + dispatch 已接 / read 侧未做；★ 修正 indexer 8× 高估（25%→3.125%）| `REPORTS/INDEXER-KV.md`, `INDEXER-KV-WIRING.md` |
| QSA-CONSUMER | Indexer score + top-k 选择 | INDEXER-KV | **PASS**（33 项；★ mask 轴向修正；120/120 对拍官方；packed 前缀三条断言）| `REPORTS/QSA-CONSUMER.md` |
| QSA-CONSUMER-CUDA | Indexer score/top-k GPU kernel | QSA-CONSUMER | **PASS**（8 项 GPU；★ ReLU 位置错（先点积再 ReLU）；★ top-k 非索引单调；taken-set + 配对归约）| `REPORTS/QSA-CONSUMER-CUDA.md` |
| QSA-01a | expand_groups GPU + 稀疏 gather 等价性 | QSA-CONSUMER-CUDA | **PASS**（★ 全集==稠密 rtol=1e-12；★ 页查找已存在，稀疏只是换来源（比 BLOCKER 更乐观））| `REPORTS/QSA-01A.md` |
| QSA-01b | sparse attention kernel | QSA-01a | **BLOCKER**（寻址模型不同：连续前缀 vs 稀疏选择集；`column_base` 标量需改指针；共享内存需重算）| `REPORTS/QSA-SPARSE-ATTENTION-BLOCKER.md` |
| INDEXER-MASKED | Indexer valid-prefix 写入 | QSA-CONSUMER | **PASS**（26 项；判据 `max_count < width`；table stride 推导；keys-only 两路共享）| `REPORTS/INDEXER-MASKED.md` |
| QSA-01 | SM75 sparse attention optimized | Q4-04 | **PARTIAL（功能已通，待 32K/128K）**：`sparse_softmax_attention` 与公共 `TextRun` 真实 QSA 接线已完成，40L `2056..2059` 与 HF FP32 对拍通过；`32K/128K` 超长上下文实测与 SM75 专项优化待补 | `REPORTS/QSA-PRODUCTION.md`, `QSA-01-FIX.md` |
| INDEXER-TAIL | 主 RoPE cos/sin 同源消费 + 跨 chunk tail | INDEXER-KV | **PASS（tail 子阶段）**：CPU 24 passed；外部 GPU 5 passed + memcheck 0 errors；rotation bitwise 相等；尚未接生产 caller | `REPORTS/QSA-PRODUCTION.md` |
| PERF-01 | Grouped Tile / 共享 A8 / 融合优化 | Q4-04 | **PARTIAL**：spread128、uniform256、uniform64、hot8 的 GPU adaptive tile 微基准已完成，selector 结果为 32/32/64/64；adaptive 比对应 fixed best tile 慢 1.59%/1.44%/1.94%/2.07%，不启用默认 heuristic。八案 GPU pytest 8 passed，memcheck clean。共享 A8、融合优化和端到端性能仍未完成 | `REPORTS/PERF-01-DISPATCH.md`, `REPORTS/PERF-01-ROUTE-DISTRIBUTIONS.md`, `REPORTS/PERF-01-ADAPTIVE-TILE.md` |
| PERF-02 | 通信 overlap & adaptive scheduler | MEM-01, MEM-02, Q4-04 | TODO | |
| PERF-03 | SM75 小 M BF16 投影分派（MTP 窗口） | PERF-01, MTP-03 | **DONE（窗口 2 从 125.51 ms 降到 12.00 ms；窗口内 `magma_sgemmEx` 119.44 ms → 0；13 形状精确 oracle、QSA/indexer/HC/PLE 88 项、MTP k=2 双配置通过；`k=1` decode 24.22→58.00 tok/s、`k=2` 21.38→49.79；Xid 203→203）。后续 PERF-04 整窗 verify 再提升到 `k=2` 63.33/73.75** | `REPORTS/PERF-03-SMALL-M.md`, `REPORTS/PERF-03-MTP-THROUGHPUT.md` |
| PERF-04 | MTP 单窗口 `M=k+1` Verify 与部分接受回滚 | PERF-03, MTP-03 | **DONE（整窗 target 与普通 width=k+1 pass 逐元素相等；4L TP1/TP2 2 passed、40L TP2 1 passed；40L k=2 target 约 19.5 ms；24-token k=2 63.33/73.75 tok/s，接近关闭 MTP 的 64.50/78.01；Xid 203→203）** | `REPORTS/PERF-04-MTP-WINDOW-VERIFY.md` |
| PERF-06 | 当前 40L TP2 prefill/decode 基准 | PERF-04 | **DONE（prefill 452–1887 token 为 1.81–1.91k tok/s；decode 128 token 预热后 off/k1/k2/k3 为 78.9/84.6/88.1/83.4 tok/s；serve 启动约 46.4 s；Xid 203→203）** | `REPORTS/PERF-06-PREFILL-DECODE.md`, `tools/qwen4_serve.py` |
| QT-04 | 校准、敏感专家混合精度 | Q4-04 | TODO | |
| SERVE-01 | Continuous batching、长期稳定性 | MEM-02, Q4-04 | **DONE（基础并发与短时稳定性验收；待做 PERF-02 多路 MoE 提速）** | |

2026-12-08，SERVE-01 前置验证（40 层 W4/W5，双 SM75，TP=2，graphs=True）：

- 单流两个 5-token 输入各生成 16 token。算术、英文的 prefill 原生计时分别为 871.8、134.4 ms；随后 15 步 decode 分别为 45.42、77.61 tok/s。第一条包含首次调用开销。
- 原生 `execute_decode_batch` 使用 context=128、chunk=128、capacity=8。输入为 `i + 1 =`（i 从 1 至 batch size），逐条 prefill，每档预热一次，再测 8 步 decode。墙钟包含 logits 回传、有限值检查与 CPU argmax。1/2/4/8 路总吞吐分别为 68.34/14.44/26.87/48.71 tok/s，9 个输出 token 均与同权重单流一致的请求数分别为 1/1、1/2、1/4、3/8。所有档位 logits 有限，Xid 203 → 203。
- 双路第一条 `1 + 1 =` 的第 4 个输出由 96488 变为 10992。待固定前三个输出 `[220,17,220]` 比较同位置全词表 logits 和 top-2 差值，并交换请求顺序检查 slot 相关性。
- 生产并发示例在 `inspect_artifact` 读取 `.shiftr` 时抛出 `unsupported GGUF envelope`。服务端到端吞吐、TTFT、显存峰值仍待测。

**2026-12-08 续记：40 层单流性能、精度与会话状态**

- **单流 prefill**：TP=2、EP=2，重复英文文本，每档预热一次，取三次墙钟中位数。5/32/128/512/1024 个输入 token 分别耗时 137/151/174/305/608 ms，对应 36.5/213/734/1679/1684 tok/s。1024 分两块执行，仅返回末位置 logits；排除加载、分词和排队。
- **精度**：`1 + 1 =` 的 prefill 和固定回灌 `220` 后的 decode，相对同源 FP8 权重的 FP32 参考，余弦分别为 0.984805、0.965042，KL(ref‖native) 为 0.011403、0.007754，首选均与参考一致。两个位置覆盖量化与运行时的合计偏差。中文、英文、代码、数学的 teacher-forced PPL/KL 尚待测量。
- **重复性**：固定回灌 `[220,17,220]`，一次双路实验从第一步就出现分布差异，第三步首选由 96488 变为 10992。单请求先走批量入口再走普通入口的 80 次复测中，24 次至少一步的 logits 偏离普通入口基准；Graph 开关、两步间双卡同步、slot 0/1 各组合均出现过差异。
- **空闲会话隔离**：A 暂停后，B 单独 prefill 并连续 decode 10 步。11 个检查点上，A 每张卡的 32,366,592 字节状态映像均与快照完全一致。随后 A 自己推进一步，两卡分别有 27,702,606 和 27,754,097 字节变化。此检查覆盖状态映像，独立 attention KV 尚待核对。
- **活跃会话对照**：A 固定 slot 0，B 固定 slot 1。每次第一次 decode 前 A 的两卡状态映像均与普通单路基准逐字节一致。普通单路重复一次后，两卡分别有 13,364,449 / 13,321,027 字节不同，首差偏移均为 `335872`，最大 logit 差 0.986。单路批量入口当次与基准完全一致。双路 AB、BA 各重复两次，相对基准的差异统计均为 22,253,664 / 22,273,459 字节，首差偏移分别为 `44550` / `19030`，最大 logit 差 1.631。两种行序的完整结果尚未彼此直接比较。
- **下一步**：先用布局表映射普通单路偏移 `335872`，核对对应层更新前的输入、GDN 递归状态和短卷积历史，再查该步写回及独立 KV。首差偏移按地址排序，首个发生偏差的算子和原因仍待定位。SERVE-01 保持待验收。
- **2026-12-08 复测与修复更新**：
  - 定位并修复单流重复漂移根因：[text.cpp](../../components/shifter-runtime/src/shifter/recipes/shifter/qwen3_5/native/execution/text.cpp#L536-L540) 中 `post_mixer`（MoE routed）原硬编码使用 `TpP2pState` 槽位 `0`，与 `mixer` 阶段的槽位 `0` 冲突；在 `p2p_sum_contribution_bf16` 无读后同步的前提下引发相邻层 NVLink Write-After-Read 竞态。改为槽位 `1` 实现 `0 ↔ 1` 乒乓后重建 `_cuda`：
    - `graphs=True` 与 `graphs=False` 下普通单流各复测 10 次均实现 **0/10 漂移**（`max_diff = 0.0`），且两种 graph 模式基线完全一致；
    - `batch=2` AB/BA 在开关 graph 下均 **0/4 自漂移**、`AB == BA`；
    - CUDA 回归（`test_cuda_shared_recipe.py`、`test_native_ep2_cuda.py`、`test_qwen4_hc_ple_cuda.py`）：`37 passed, 1 skipped`（22.52s），无新增 Xid（`203 -> 203`）。
  - 剥离并定性 `batch=2` 相对 `batch=1` 的 `max_diff=1.630859` 差异：
    - `batch2(A,A)`、`batch2(A,B)`、`batch2(A,C)` 第 0 路 5 步 logits 彼此逐位相等（`max_diff=0.0`），确认无跨请求串扰；
    - 对照 FP32 参考（`tools/qwen4_stream_generate.py`），`batch=1` 与 `batch=2` 精度一致（step 1 余弦 `0.965042` vs `0.973357`，KL `0.007754` vs `0.009307`，均预测 `17`；step 2 余弦 `0.981911` vs `0.980633`，均预测 `220`；step 3 余弦 `0.977423` vs `0.980358`）；
    - 逐层与路由探针定位到 `layer 0` top-8 专家与残差 norm（`2.161476`）一致到 `1e-6`，`layer 1 mix` 一致到 `6e-5`，仅因 `layer 1` MoE 第 8 个专家权重处于临界位（`a7 = 0.0629` vs `0.0628`），在 BF16 `M=1` vs `M=2` 舍入及 `router_vector` vs `router_token_tile` 归约顺序下由 `227` 翻转为 `196`。该差异属正常临界路由舍入灵敏度，非内存/状态错误。
  - **`.shiftr` 服务化与多并发 HTTP 实测（`SERVE-01`）**：
    - 修复 [inspection.py](../../components/shifter-runtime/src/shifter/weights/inspection.py)（支持原生 `SHIFTR\x00\x01` v3 magic 与 `qwen4_moe_text`/`Qwen4MoeForCausalLM` 架构识别）、[shifter/cuda.py](../../components/shifter-runtime/src/shifter/recipes/shifter/cuda.py)（`schema=='native-v3'` 直通原生 loader、`qwen4_moe` 默认 BF16 KV 与 512 chunk、支持 TP 设备激活）、[cli.py](../../components/shifter-runtime/src/shifter/cli.py)/[configuration/__init__.py](../../components/shifter-runtime/src/shifter/configuration/__init__.py)/[launch.py](../../components/shifter-runtime/src/shifter/server/launch.py)（支持 `--tensor-parallel` 与 `--devices`）；`test_artifact_schema.py` + `test_serving_*.py` + `test_http_serving.py` 通过，且 `python3 -m shifter.cli inspect models/Qwen4-35B-A3B-Shifter-W4W5.shiftr` 成功。
    - 完整 40 层 `models/Qwen4-35B-A3B-Shifter-W4W5.shiftr` 通过真实 OpenAI HTTP Server（`shifter.cli serve`，`TP=2`、`devices=[0,1]`、`--parallel 8`、`context=4096`、`chunk=512`、`BF16 KV`、`graphs=True`）实测：
      - 服务就绪时间 `63.09 s`，启动后显存 `GPU 0: 15156 MiB`、`GPU 1: 14300 MiB`；并发压测期间峰值显存 `GPU 0: 15294 MiB`、`GPU 1: 14414 MiB`（每卡余量 ≥ 7.0 GiB），多轮并发后静息显存 `15282 / 14414 MiB`（无泄漏），安全关停 `rc=0`，无新增 Xid；
      - 流式 `chat/completions`（每请求 ~75 prompt tokens + 64 decode tokens，每档 2 轮）：`C=1` 总吞吐 **`47.62 tok/s`**（`TTFT P50 = 207.6 ms`，`TPOT P50 = 14.18 ms`）；`C=2` 总吞吐 **`14.25 tok/s`**（`7.12 tok/s/流`，`TTFT P50 = 377.7 ms`，`TPOT P50 = 137.21 ms`）；`C=4` 总吞吐 **`26.49 tok/s`**（`6.62 tok/s/流`，`TTFT P50 = 785.5 ms`，`TPOT P50 = 140.85 ms`）；`C=8` 总吞吐 **`44.77 tok/s`**（`5.60 tok/s/流`，`TTFT P50 = 1352.6 ms`，`TPOT P50 = 152.29 ms`）；
      - 纯 GPU `cuda_event` 稳态耗时测得 `B=1` 为 **`12.30 ms`**，而 `execute_decode_batch` 在 `B=2/4/8` 为 **`131.35 / 137.71 / 140.69 ms`**（`graph_oom_fallbacks=0`）：多并发从 `C=2 -> 8` 呈近线性吞吐扩展（`3.14x`）且无 OOM/崩溃，但 `tokens >= 2` 的小批量解码内核路径较 `tokens=1` 向量路径慢约 10 倍，后续可在 PERF-01/PERF-02 中针对 `M=2..8` 小批量路径专项优化。
  - **接入 QSA 后的 40 层 Prefill 稳态性能与已知瓶颈快照（2026-12-08）**：
    - 配置：`models/Qwen4-35B-A3B-Shifter-W4W5.shiftr`，双 RTX 2080 Ti，`TP=2`，`context=8192`，`chunk=512`，`BF16 KV`，`graphs=True`，关闭 trace，预热后 3 次中位数（无新增 Xid `203 -> 203`）：
      - `T=128`：`cuda_event = 174.55 ms`（`733.3 tok/s`），`wall = 176.46 ms`（`725.4 tok/s`）
      - `T=512`：`cuda_event = 312.60 ms`（`1637.9 tok/s`），`wall = 315.59 ms`（`1622.3 tok/s`）
      - `T=1024`（`2×512`）：`cuda_event = 628.13 ms`（`1630.2 tok/s`），`wall = 632.98 ms`（`1617.7 tok/s`）
      - `T=2056`（`4×512+8`）：`cuda_event = 1442.89 ms`（`1424.9 tok/s`），`wall = 1452.05 ms`（`1415.9 tok/s`）
      - `T=4096`（`8×512`）：`cuda_event = 2805.02 ms`（`1460.2 tok/s`），`wall = 2826.30 ms`（`1449.2 tok/s`）
    - **当前主要性能瓶颈记录（待后续专项优化）**：
      1. **稠密投影仍为 `BF16 + A16Only`**：[qwen4_convert.py](../../tools/quantization/qwen4_convert.py#L585-L850) 将 GDN/Attention/HC/PLE/Router/`output_head` 保留为 BF16（`591` 个 BF16 张量），而 SM75 无硬件 BF16 Tensor Core，回落至 `MAGMA BF16 GEMM`。已有 4L `nsys`（[Q4-FORWARD-TIMING.md](REPORTS/Q4-FORWARD-TIMING.md#L113)）测得 BF16 GEMM 占 70.06% GPU 时间，单层 `gdn.qkv` 微基准（[Q4-GDN-PROJECTION.md](REPORTS/Q4-GDN-PROJECTION.md#L34-L36)）`BF16=16.347 ms` vs `FP16=2.789 ms`（5.86×）/`W8A8=2.502 ms`（6.53×）。
      2. **`B=2..8` 小批量内核 10× 耗时断崖**：`B=1` 稳态 `12.30 ms`，`B=2/4/8` 跳至 `131.35 / 137.71 / 140.69 ms`（待 `nsys` 细剖），同时制约多并发 TPOT 与未来 MTP verify（`M=1+k`）。
      3. **MTP Verify 逐 token 执行**：提交时重算接受前缀，整模型加速仍待验证。
         - **2026-12-09 已解决**：改为单窗口 `M=k+1` verify，40L TP2 k=2 target
           约 19.5 ms，24-token k=2 63.33/73.75 tok/s；见
           [PERF-04-MTP-WINDOW-VERIFY.md](REPORTS/PERF-04-MTP-WINDOW-VERIFY.md)。
         - **2026-12-08 MTP Step 1 完成（导出契约与 C++ 加载/Profile）**：[qwen4_projection_layout.py](../../tools/quantization/qwen4_projection_layout.py) 与 [qwen4_convert.py](../../tools/quantization/qwen4_convert.py) 已抽取共享 layer helper 并新增 `--include-mtp`，支持导出 `Qwen4MoeMTP` 组件、`e_proj/h_proj/embedding_norm/hidden_norm`、top HC、`mtp.layers.0` QSA+indexer+HC+MoE（W4/W5/shared W8）；C++ [weights.h](../../components/shifter-runtime/src/shifter/recipes/shifter/qwen3_5/native/weights.h)、[load/mtp.cpp](../../components/shifter-runtime/src/shifter/recipes/shifter/qwen3_5/native/load/mtp.cpp)、[execution/profile.h](../../components/shifter-runtime/src/shifter/recipes/shifter/qwen3_5/native/execution/profile.h)、[execution/parameters.h](../../components/shifter-runtime/src/shifter/recipes/shifter/qwen3_5/native/execution/parameters.h) 已支持 Qwen4 MTP 权重加载与 TP2 分片。验证：`_cuda` 编译通过，[test_qwen4_converter_cpu.py](../../components/shifter-runtime/tests/test_qwen4_converter_cpu.py) 全量 `10 passed` + 新增 `test_qwen4_converter_include_mtp` `1 passed`。
| MTP-02 | 原生 MTP sharded 权重与 Draft/Verify reference | MTP-01, Q4-04, WP-01 | **已接入**（真实专家权重的原生 Draft 数值对照待验证） | `REPORTS/MTP-01.md` |
| MTP-03 | Target/Draft 事务、回滚 | MTP-02, MEM-02, Q4-02 | **40 层 TP2 Graph 对照通过**（真实 Draft 专家权重，k=2；四层也通过 TP1 eager） | `REPORTS/MTP-01.md` |
| MTP-04 | k 扫描、单卡对照、hot embedding/graph | MTP-03, SERVE-01 | **全模型 TP2 Graph k=1–5 已测**（整窗 verify 后 k=2 为基线的 94–98%，24-token Count/Sky 63.33/73.75；单卡显存不足，hot embedding 对照待测） | `REPORTS/MTP-01.md`, `REPORTS/PERF-04-MTP-WINDOW-VERIFY.md` |
| SPEC-01 | 独立 DFlash2 适配（可选） | MTP-03, SERVE-01 | TODO | |
| CACHE-01 | 可选压缩专家缓存 | SERVE-01 | TODO | |

---

## 第一轮静态勘察已核实的事实（可在后续任务直接引用）

抽查计划 §2 的 6 条源码路径，全部与文档描述一致：

| 计划声称 | 核实结果 |
|---|---|
| `R/recipes/shifter/qwen3_5/native/definition.cpp:172` 拒绝非 Dense TP2 | ✅ `throw "...TP=2 only supports Dense FFN models"` |
| `recipes/shared/native/common/moe/weights.cpp:155-185` resident bank 有全局 ID offset/mask | ✅ 且 **Gate/Up 与 Down 必须 `common plane offset`**（`e.down->data - first_down->data != offset` 即抛错） |
| `ExpertSubset` 是执行限制，不减少 bank 占用 | ✅ `struct ExpertSubset { ExpertSubsetKind kind; Tensor mask; }`，I32[E] 0/1 filter |
| `kExpertAbsentOffset` | ✅ `weight_bank.h:9` = `UINT64_MAX` |
| `regions/shared/cuda/moe/operands.cpp` 已注册 2048/512/256/8 | ✅ 同时注册 2560/512/512/10 |
| `groupwise_int/kernels/cuda/groupwise_int/` 存在 | ✅ |

### 新增发现（计划未记录，影响路线选择）

`operands.cpp:37-47` 对 **INT8 channel Routed 硬性要求 `A16Only`**：

```cpp
if (f.gate_up_type == QType::PQ_INT8_CHANNEL_BF16) {
    require(... && f.gate_up_policy == LinearPolicy::A16Only
             && f.down_policy == LinearPolicy::A16Only, "unsupported INT8 channel profile");
    return;
}
```

而 **INT4/INT5/INT6（G8/G16 低比特）组合用的是 `valid_linear_policy`**，即允许 A8/A4。

后果：**路线 S（SQ4/SQ5）在 MoE 上不加任何 policy 改动就允许低比特激活**；路线 P 的 W8A8 需要先放开 `A16Only`（MOE-02）。
计划 §6.1 写的是"建议先完成 W8A8 Routed 参考（当前 A16Only 限制）"，就引擎结构而言正确，但**从已注册路径看，SQ4/SQ5 的 A8/A4 门槛更低**，MOE-01 可以先行取证。

Shared expert 侧 `operands.cpp:58-66`：INT8 channel **已是 `valid_linear_policy`**（允许 A8），只有 I512 一种 intermediate 注册。

### 显存基线（27B Dense，供 Qwen4 对比）

8192 chunk / 32K ctx / 2 slots / TP2 / int8KV，每卡 MiB：

| 项 | MiB |
|---|---|
| resident_weights | 16895.2 |
| state（含 KV） | 1243.3 |
| workspace | 1004.1 |
| persistent | 174.1 |
| tp slots | 160.0 |
| output | 123.8 |
| 报告合计 | 19600.5 |
| nvidia-smi 实测 | 20093 |
| **每卡余量** | **1071** |

详见 `wiki/topics/qwen27b-int8.md`。

MoE workspace 参考（`groupwise_int/workspace.h`）：H2048/I512 下 55,360 B/token = 54.0625 KiB/token；
C=8192 时三项 432.50 MiB/卡。EP2 不自动减半，第一版按最坏 A=8C 分配。

## Q4-00 遗留矛盾 —— 已解决

`heads_per_ngram=8` vs 16 head 的矛盾由官方源码解决：
`self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram` = **(3-1)×8 = 16**
即 **bigram + trigram 两阶，每阶 8 个 head**。

参考实现已全部读通，见 `REPORTS/REFERENCE-IMPL.md`。
`layer_multipliers` 已在 CPU 位精确复现（`[23703573157769, 20109073645365, 8052911324071]`）。

## Q4-00 对计划的结构性修正（Q4-01 前必须吸收）

| 编号 | 内容 | 影响任务 |
|---|---|---|
| **C-01** | QSA `q_proj` 是 **8192** 行（16 heads × D256 × 2，含 sigmoid gate） | Q4-02、TP 分片、GEMM tile |
| **C-02** | HC 是 **8192 维拼接 + rank-256 瓶颈**，每层 2 套 × 4 张量 = 80 组 | Q4-01、§8.2 |
| **C-03** | PLE 是 **16 head × 独立 ~10M 词表 × 128 维**，128 shard | PLE-01/02/03 |
| **C-05** | PLE 是 **FP8**（19.11 GiB），不是 BF16（38.2 GiB） | PLE-01、CPU offload |
| **C-04** | FP8 只量化 routed experts，其余 BF16 | QT-01/02 简化 |

## 参考实现带来的重大修正（影响任务优先级）

来源：`REPORTS/REFERENCE-IMPL.md`（transformers 5.26.0 `qwen4_moe`）

| 编号 | 内容 | 影响 |
|---|---|---|
| **R-4 / D-020** | QSA 的 `indexer_budget=2048` 是 **attention 可见集合**，不是 cache 长度。**32K 单序列 KV = 660 MiB，2 slots = 1320 MiB（bf16）** | **W4/W5 仍然必需**；MEM-01/02 保持原优先级；int8 KV 必要（省一半） |
| **R-5 / D-024** | PLE 输出 **8192 维**（注入 HC 拼接），门控是"保号平方根+sigmoid" | PLE-01/02 设计需改 |
| **R-2 / D-021** | HC 是**单一 8192 残差 + 4 组归一化**，每层 2 次 HC（attn + mlp） | Q4-01 工作量比预想大（每层 4 次额外 GEMM） |
| **D-020 新增成本** | 索引器打分矩阵 `4 × T × ctx/4`，ctx=32K → `4×T×8192` | **PERF-01/02 必须计入**；短上下文是纯开销 |
| **D-022** | MoE 参考实现用合并的 `gate_up_proj`，转换需 concat `[gate; up]` | MOE-01/02 |
| **D-022** | `norm_topk_prob=True`（config 默认），8 专家概率须重新归一化 | MOE-01 必须复刻 |
| **D-023** | PLE 索引与词表 **可 100% CPU 离线复现**（splitmix64 已位精确验证） | **PLE-01 前提已完备，可以立刻开始** |

## 优先级调整建议

原 §12 的第一轮是 Q4-00 / BASE-01 / QT-01/02 / MOE-01。

**Q4-00 与 BASE-01 已 PASS**，建议以**零 GPU 风险**的顺序推进：
1. **PLE-01**（CPU reference fixture）—— 前提已完备（D-023 位精确复现）
2. **MOE-01**（SM75 MoE 路径验证）—— 需 GPU，但可用合成权重
3. **QT-01/02**（Q8 reader + CPU codec）—— 纯 CPU

## ⚠️ 曾误报的结论（供后续查证时警惕）

| 误报 | 正确 | 教训 |
|---|---|---|
| "QSA 的 KV 被封顶在 50 MiB @32K" | **660 MiB @32K 单序列 / 1320 MiB @2 slots** | 把 `budget`（可见集合）当成 `cache`（存储量）。**看到形如 `zeros(..., kv_length)` 必须先确认 `kv_length` 来自哪** |

## MOE-01 技术债清偿记录

| 债 | 原状态 | 现状态 |
|---|---|---|
| sanitizer | ❌ 记为"环境不可用" | ✅ **可用，17 个配置 memcheck 0 errors**（库在 `cuda-13.0/compute-sanitizer/`，不是 `cuda-13.0/lib/`） |
| FP32 reference | ❌ 只有 A/B 位精确 | ✅ `tools/qwen4_moe_oracle.py`，与 kernel 差 **2.7e-4**（int8 量化舍入） |
| E=256 | ❌ 只测 E=16 | ✅ **10/10 位精确** |
| 性能计时 | ❌ 未测 | ✅ 已测，得出**否定结论**：probe 只跑单 group（1.6 GiB/s 等效带宽），**不能用于吞吐预测** |

### 关键发现：`channel_a8_dot` 不是普通点积

```
threshold = 6*sqrt(energy/K)
→ 超过阈值的元素从 int8 点积中剔除，改用 FP32 精确累加（outlier）
→ 剩余量化 int8 → __dp4a → (accum*scale + sparse) * out_scale
```

不做这一步的 oracle 偏离 **7 个数量级**（2.4e7 → 2.7e-4）。

### 每 token FLOP 自洽验算（与官方"3B 激活"吻合）

| 模块 | GFLOP/token |
|---|---|
| MoE (40层) | 2.01 |
| GDN (30层) | 2.00 |
| QSA (10层) | 0.57 |
| HC (40层) | 0.68 |
| PLE (1层) | 0.04 |
| **lm_head** | **1.02** |
| 合计 | **6.33** |

`6.33/2 = 3.17B` ↔ 官方 3B ✓。**lm_head 占 1/6**，EMB-02 优化有实际价值。
| FUSE-01 | RegionBindings 加 PLE/HC 域 | FUSION-ASSESSMENT | **PASS**（8 项；★ `ple_lookup` 真名是 `ngram_embedding_lookup`；★ `hc_combine_norm` 重载使 decltype 歧义）| `REPORTS/FUSE-01.md` |
| FUSE-02 | PLE/HC 权重定义与装填 | FUSE-03 | **PASS（装填层）**（20 项；★ 表是 128 分片 vector；★ `block_inject` 用未设 WeightId 表示缺失）| `REPORTS/FUSE-02.md` |
| FUSE-02b | TextConfig 的 PLE/HC 几何解析 | FUSE-02 | **PASS（config 层）**（27 项；★ 派生访问器而非常量；★ 1-indexed 保持原样；★ 复刻官方两条拒绝规则）| `REPORTS/FUSE-02B.md` |
| FUSE-02c | artifact 定义层（safetensors 名 → WeightId）| FUSE-02b | **PASS（定义层）**（36 项；★ key/value 宽度不对称是块的本质；★ conv 是 kernel 非矩阵（否则高 2048×）；★ 1-indexed 转换全文件 1 处）| `REPORTS/FUSE-02C.md` |
| FUSE-02d 前置 | HC 的 4 流残差结构性分析 | FUSE-02c | **PASS（分析）**（★ residual 全层 [8192,T]，非"加两次计算"；★ PLE 在 4 流上加解释了 key/value 不对称；★ 7 处受影响，TP 宽度未定）| `REPORTS/FUSE-02D-ASSESSMENT.md` |
| FUSE-feature-sink | HC 模式下的 feature sink：fail closed | FUSE-02d 前置 | **PASS**（41 项；★ 三层压缩无一有依据；★ `mixed` 是块输入不是层输出；★ 两道防线，guard 在 slice 前）| `REPORTS/FUSE-FEATURE-SINK.md` |
| FUSE-02d | TextRun 接 HC/PLE（residual → 4 流）| FUSE-feature-sink | **PARTIAL**：prefix、逐层 HC/PLE 接线已存在；端到端数值对拍未完成 | `REPORTS/FUSE-02D-ASSESSMENT.md` |
| FUSE-03 | BlockParameters 的 PLE/HC 域 | FUSE-01 | **PASS**（14 项；★ `ple_layer_ids` 是 1-INDEXED；★ `key_proj` 写 4 流；★ HC 334=323+MTP 11）| `REPORTS/FUSE-03.md` |
| FUSE-04 | 端到端数值对拍 | FUSE-03 | **关键**（PPL/KL 真前置）| — |
| FUSE-finish | Qwen4 的 finish 语义（无 final_norm）| FUSE-feature-sink | **PASS（SM75 算子）**（分组 norm + BF16 final mix，1/33 token 对拍）| `REPORTS/FUSE-FINISH-SEMANTICS.md` |
| FUSE-forward-smoke | 四层真实 forward prepare/smoke/memcheck 与 fresh-state timing | FUSE-finish, QT-03 | **SMOKE PASS / NOT NUMERICAL ACCEPTANCE**：T=128/512/1024/2048 有限 logits；T=128 memcheck 0 errors；Xid 203→203。未做独立 CPU oracle/PPL/KL，层 3 为 dense attention surrogate，QSA/indexer 缺执行 | `REPORTS/Q4-FORWARD-TIMING.md` |
| FUSE-forward-perf | 四层 T=2048 NVTX/Nsight 初分解 | FUSE-forward-smoke | **PROFILE PASS / ANALYSIS PARTIAL**：measured execute 194 kernels/156.043 ms；MAGMA BF16 GEMM 109.317 ms（70.06%），grouped INT MMA 25.208 ms（16.15%）。kernel 到 launch 有 correlation，逐 NVTX GPU 投影为时间窗归属，需 CUPTI correlation 才能严格逐层 | `REPORTS/Q4-FORWARD-TIMING.md`, `REPORTS/Q4-FORWARD-TIMING/profile/` |

## 2026-12-07 主审状态同步（CPU-only）

本轮根据实际报告复核任务边界，不新增功能 PASS：

- MTP-01：只冻结 checkpoint/config/alias/state 语义。Qwen4 MTP 权重、数学和
  事务状态适配仍为 NOT IMPLEMENTED。已提交 prefix 的四路 HC residual 与主模型
  最后一层 top mixer 前的 `previous_hidden_state` 属于持久条件。MTP mixer
  `[T,8192]`、injection、top mixer `[T,2048]` 和 MoE hidden/HC 值属于
  draft-round scratch，只在本轮结果或 pending branch 需要时保留。
- QT-03：基础 writer/manifest/dry-run 契约与 CPU converter path 为
  PARTIAL / CPU pass。`artifact-resume` 23 项和 Qwen4 CPU converter 10 项通过。
  真实全模型转换、多文件恢复、C++ loader dry-run 与 GPU 消费仍未验收。
- MOE-02：真实双专家 production entry 有运行证据，但独立 oracle、affine
  bank、边界契约、P2P sanitizer 和生产 TextRun 未完成，整体为 PARTIAL。
- QSA-01：dense grouped shared-memory 修复和回归通过，不代表 QSA sparse
  attention 已实现。QSA sparse caller、官方 indexer、多 query/tail/cache
  回滚仍未完成，生产入口为 PARTIAL。
- Q4-04：真实 tokenizer、assembly、静态 memory 证据已有，但真实生成、PPL/KL
  和端到端模型输出未验收。旧 1600 MiB 为历史 cache 公式，已随 keys-only
  等口径变化过期。1320 MiB 只是特定 BF16 配置下的模型量级推导，不构成实测
  peak。
- FUSE-02d：TextRun prefix、逐层 HC/PLE 接线已存在，端到端数值尚未验收，
  保持 PARTIAL。

## 2026-12-08 四层真实 forward 状态同步

- 真实 Qwen4 四层 artifact 已通过公共 API 跑完 prepare、T=128 smoke、
  compute-sanitizer memcheck 和 T=128/512/1024/2048 fresh-state timing。每次正式
  measurement 都执行 `reserve -> execute -> release`。
- T=128/512/1024/2048 的 wall median 为 36.433/64.383/90.165/155.442 ms，
  CUDA event median 为 34.665/61.663/83.806/149.315 ms。所有测量 logits 均有
  248,077 个有限值，T=128 memcheck 为 0 errors，Xid 保持 `203 -> 203`。
- 本次修复了 PLE 三个扁平 `[H*C]` norm 参数的 `[H,C]` runtime view。真实 smoke
  与 memcheck 证明接线可运行且数值有限；本轮没有新增独立 CPU PLE oracle，
  也没有完整官方 logits 对拍，故 FUSE-04 和完整模型数值验收仍未完成。
- 四层吞吐只计算最终一个 output-head token，层 3 为 dense causal attention
  surrogate，不能乘十推导 40 层模型，也不能称完整 Qwen4 语义。
- T=2048 Nsight measurement 的实测 GPU span 为 156.043 ms。MAGMA BF16 GEMM
  占 109.317 ms，grouped INT MMA 占 25.208 ms，tiled attention MMA 占 4.272 ms，
  HC kernel 合计占 3.389 ms。CPU NVTX span 与 GPU 排队时间不同；warmup 中首次
  post-mixer 的 322.330 ms 不能作为 GPU 瓶颈。
- 下一步应针对 BF16 projection GEMM 的 SM75 tiling/shape 做定向实验，并在
  profile 构建中加入严格 CUPTI/NVTX correlation 或逐算子 GPU 标记。先保持
  四层 artifact，避免把扩展性估计外推到 40 层。

历史报告内容保留，以上状态以本轮复核报告为准。

## 2026-12-08 全模型首 token 与增量 decode

局部投影精度与性能调优暂缓，[已测分组、校正和耗时](REPORTS/Q4-GDN-PROJECTION.md)留作后续对照。当前优先验收完整生成链路。

`tools/qwen4_stream_generate.py` 直接使用本地 Qwen4 FP8 checkpoint 和 Transformers 文本模型，执行全部 40 层，按需加载路由专家及 PLE 表行，以 FP32 计算。输入 `1 + 1 =` 的五个 token 为 `[16,478,220,16,283]`。SM75 prefill 贪心选出 `220`（空格），保留官方缓存并仅输入 `220` 后选出 `17`（数字 2）。两步 logits 在 tokenizer 词表内均有限。CPU 全前缀重算也生成 `[220,17]`。GPU 命令退出 0，Xid 203 → 203。

```bash
tools/safe_run.sh --timeout 180 'Qwen4 40 layer reference cached decode' env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 tools/qwen4_stream_generate.py --device cuda:0 --prompt '1 + 1 =' --tokens 2
```

本次验证 Transformers 参考路径的短文本生成。Shifter 原生混合整数路径已有四层 forward，仍待完成全量 artifact 和 40 层 prefill/decode 对拍。短提示词也未覆盖超出 indexer 预算的长上下文选择。

### 下一里程碑：Shifter 原生 40 层生成

1. 转换完整 Qwen4 文本模型，记录 artifact、层数和量化配置；用原生 loader 完成 prepare，记录各卡内存占用。
2. 通过 `tools/safe_run.sh` 运行原生公共入口，输入 `[16,478,220,16,283]`。记录 prefill 的有限 logits 数、top-5 ID 与分数，对照参考首 token `220`。
3. 保留同一会话与缓存，以 `220` 为唯一新增输入，记录 decode 的 logits 和贪心 token，对照 `17`。若 prefill 已出现差异，分别记录自由生成结果和固定输入 `220` 的 decode 结果，以便定位首次分歧。
4. 两步生成跑通后，扩大提示词覆盖，并用超出 indexer 预算的输入验证长上下文 QSA。以完整模型的质量、显存和 prefill/decode 耗时决定何时恢复局部优化。

## 2026-12-08 原生 40 层 logits 对拍和跨预算运行

双 SM75，完整 W4W5 artifact，TP=2，graphs 开启，context=2304，chunk=512。对照 `tools/qwen4_stream_generate.py --prompt '1 + 1 =' --tokens 2 --logits-dir ...` 的 CPU FP32 缓存参考，逐步比较完整公共词表。prefill 余弦 0.984805、KL(ref‖native) 0.011403、top-1 为 220、top-5 交集 4/5。以 220 增量 decode 的余弦 0.965042、KL 0.007754，两侧 top-5 均依次为 `[17,18,16,15,19]`。

新会话使用 `[16,478,220,16,283,220,17,13]` 重复 257 次（2056 token），分五块执行 prefill，每块末位置 logits 有限。末位置生成 16，缓存 decode 后生成 478，logits 有限。safe_run 退出 0，Xid 203 → 203。此项覆盖跨预算运行；稀疏 QSA 的 group 选择、tail 和长输入参考 logits 仍待对照。

### QSA 稀疏路径验收清单

- [x] 官方选择函数：递增组分数下，2056 个 token 选择位置 8..2055，2057 个 token 额外保留尾部位置 2056。
- [x] SM75 选择内核：`test_over_budget_complete_group_indices` 串联 top-k、组展开和物理 KV 映射，两种长度均逐项匹配完整组位置 8..2055。
- [x] 已有参考、CUDA indexer、tail 和缓存生命周期测试复跑：五个测试文件共 118 passed，另跑上述新增两例 2 passed。两次 safe_run 均无新增 Xid。
- [x] 稀疏 attention 输出：`sparse_softmax_attention` CUDA 内核（`components/shifter-runtime/tests/test_qsa_sparse_attention_cuda.py`，5 passed，无新增 Xid）在 BF16 K / FP16 V 下逐项匹配 exact softmax 参考输出，涵盖 `length=2057`（含尾部 `2056`）与 `-1` 填充、被排除槽位写入 BF16 NaN `0x7FC0` 不变性及多 batch 混合长度。
- [x] 公共 TextRun：`TextRun::attention` 已接入真实 `index_qk_proj`、`PagedKeyCache`（`indexer_kv`）、`qsa_rope_tables`/`qsa_query_norm_rope`/`qsa_indexer_update_kv`/`qsa_indexer_select` 与 `sparse_softmax_attention`，并通过 `PreparedRecipe.enable_qsa_trace` / `take_qsa_trace` 在 prefill 与缓存 decode 采集 10 个 full-attention 层的实际选择（带与不带 trace 开关 logits `max_diff=0.0`，`graphs=True` 连续 3 次重复 `max_diff=0.0`）。
- [x] 完整 40 层：使用 `[16,478,220,16,283,220,17,13] * 257`（2056 token，512 分块 prefill）加 4 步缓存 decode（pos `2056..2059`，验证尾部 `[2056]`→`[2056,2057,2058]`→组提交清空）对照 HuggingFace FP32（`Qwen4MoeTextModel` eager）：5 步 10/10 层 tail 全精确匹配，top-512 group 最小 Jaccard `0.9883..0.9922`；prefill 末位（pos 2055）`cos=0.973690`、`KL(ref||nat)=0.000147`、双方 top-5 同为 `[16, 271, 220, 198, 17]`；decode_1..4（pos `2056..2059`）`cos=0.962592..0.985909`、`KL(ref||nat)=0.000031..0.000299`、各步 top-1 全一致（`478, 220, 16, 283`），`safe_run` 无新增 Xid。

## 2026-12-09 PERF-03 SM75 小 M BF16 分派

MTP 40 层窗口的 `M=2` 断崖已定位并修复，详见
[PERF-03-SMALL-M.md](REPORTS/PERF-03-SMALL-M.md)。

- 根因：SM75 无 BF16 Tensor Core，`M>=2` 落到无 split-K 的
  `magma_sgemmEx_kernel`。HC `256×8192`/`4×8192` 与 TP2 分片的
  `4096×2048`/`256×2048` 只启动 1–64 个 CTA，窗口内占用 95.3%。
- 修复：`T<=8` 的 HC 三个形状与 2048 宽投影（TP1 + TP2 分片）改用
  weight-reuse SIMT；`T<=4` 用 4-token batch，`T=5..8` 用 8-token batch；
  HC block inject 直接写 FP32；HC `T>8` 用 sliced-K MMA。其余形状 `T>8`
  保持原 cuBLAS 路径。
- 端到端（40 层、TP2 eager、prefill 16、no-head，CUDA event 中位数）：
  `M=1/2/3/4/8` 由 13.70/125.51/128.83/132.29/136.85 ms 降到
  11.11/12.00/13.40/14.95/20.29 ms。窗口内 `magma_sgemmEx_kernel`
  从 119.44 ms（95.3%）降到 0。
- 验证：13 形状 × T=1/2/7/8 的精确 BF16 oracle 52 passed；HC/PLE（含 T=129 MMA 路径）、
  QSA、indexer 共 88 passed；MTP k=2 TP1 eager + TP2 graph 2 passed。全部经
  `tools/safe_run.sh`，Xid 均为 `203 → 203`。
- MTP 端到端（40 层 TP2 graph，context 256，24 token，3 轮中位数）：`k=1`
  Count/Sky 从 24.22/30.86 提升到 58.00/64.05 tok/s，`k=2` 从 21.38/26.68
  到 49.79/51.27，`k=5` 从 14.08/17.19 到 29.44/30.98。关闭 MTP 基线
  64.53/79.88；`k=1` 基本持平，`k=2` 为基线的 64%–77%。详见
  [PERF-03-MTP-THROUGHPUT.md](REPORTS/PERF-03-MTP-THROUGHPUT.md)。
- 剩余：`T>8` 非 HC 形状仍走 cuBLAS，`prefill 16` 的 MAGMA 不在本任务范围；
  窗口剩余成本为 TP2 `p2p_sync` 与 MoE 小 M 路径。

## 2026-12-09 PERF-04 MTP 单窗口 Verify

整窗 verify 与 4 层 logits 差异诊断详见
[PERF-04-MTP-WINDOW-VERIFY.md](REPORTS/PERF-04-MTP-WINDOW-VERIFY.md)。

- 诊断：4 层窗口 `0.03125–0.046875` 差异不是跨 token 污染；替换后续 token
  时 row0/1 不变、row2 才变；逐层残差只有 1–2 ULP。整窗 verify 与普通
  width-3 target pass 逐元素相等；width-3 与逐 token decode 的差异来自
  BF16 reduction order，40 层可因 MoE 路由翻转放大到约 0.8 logits。
- 实现：`verify_qwen4_batch` 一次 `execute_rectangular` 跑 `M=depth+1`；
  部分接受时恢复 `verification_image`，按接受前缀 fold GDN、extract PLE、
  重放 QSA records、history/conditioning scatter；取消时恢复镜像。新增
  4L 与 40L TP2 的 `Layers3Heads16`/`Layers30Heads16` replay fold geometry，
  record 校验支持 `qk8/value16`；`ple_verify_records` 在 prepare 立即分配，
  避免 CUDA Graph 捕获中的 `cudaMalloc`。
- 验证：4L TP1+TP2 `2 passed`（29.25 s），40L TP2 `1 passed`（49.8 s）；
  逐元素探针通过；Xid 均为 `203 -> 203`。
- 性能：40L TP2 k=2 target 从逐行约 35.5–38.3 ms 降到约 19.5 ms；
  24-token `k=1/2/5` 为 60.73/78.74、63.33/73.75、52.44/46.34 tok/s
  （PERF-03 逐行为 58.00/64.05、49.79/51.27、29.44/30.98），关闭 MTP
  基线 64.50/78.01；64-token `k=2` 73.97/74.05，与关闭 MTP 的
  73.18/77.28 基本持平。
- MTP MoE 在 TP2 下按专家切分（EP2，每 rank 128/256），但 4L draft 的
  TP1/TP2 耗时基本相同，延迟收益接近零；切分主要用于 40L 显存，详见
  [PERF-05-MTP-MOE-SPLIT.md](REPORTS/PERF-05-MTP-MOE-SPLIT.md)。
- 边界：整窗 target 对齐普通 rectangular target pass，不承诺与逐 token
  decode 逐元素相等；未覆盖长上下文、并发 batch、不同采样参数。
