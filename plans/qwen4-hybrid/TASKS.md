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
| MTP-01 | 原生 MTP config/tensor alias/state 审计 | Q4-00 | **AUDIT PASS**（冻结 config/alias/state 契约）/ **NOT IMPLEMENTED**（Qwen4 MTP weights/math/state） | `REPORTS/MTP-01.md` |
| QT-01 | Q8 Reader + CPU reference decode | BASE-01 | **PASS**（25 项差分对齐官方，抓 3 个静默 bug） | `REPORTS/QT-01.md` |
| QT-02 | Progressive W4/W5 + W8 CPU encoder/decoder | QT-01 | **PASS**（真实 codec，确定性位精确，bpw 4.2578/5.2578/8.0078） | `REPORTS/QT-02.md` |
| QT-03 | Streaming Native Artifact writer/schema | QT-02, Q4-00 | **PARTIAL / CPU pass**（artifact-resume 23 passed；CPU converter 10 passed；真实全模型转换、多文件恢复、C++ loader dry-run、GPU 消费未验收） | `REPORTS/QT-03.md` |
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
| Q4-04 | 完整 hybrid short-context inference | EP-02, MOE-03, Q4-02, Q4-03, EMB-01/02 | **未验收 / BLOCKED**：仅有 tokenizer、assembly、静态 memory 证据；真实生成、PPL/KL 未验收；旧 1600 MiB 公式已过期 | `REPORTS/Q4-04.md` |
| MEM-01 | MoE/Linear 串行 microbatch & planner | EP-02 | **PASS**（26 项；判定 planner 为新；负结论 2048 只值 2.6%；收敛点 71494；位精确 0.0） | `REPORTS/MEM-01.md` |
| MEM-02 | 弹性 KV/Indexer Pool | Q4-03 | **PASS**（29 项；判定已有 attention/缺 indexer；12 vs 15 过准入；引用计数；rollback 恢复映射） | `REPORTS/MEM-02.md` |
| INDEXER-KV | Indexer KV 布局 + D128 变换 + 组压缩 + append 接线 | MEM-02 | **PASS**：storage + dispatch 已接 / read 侧未做；★ 修正 indexer 8× 高估（25%→3.125%）| `REPORTS/INDEXER-KV.md`, `INDEXER-KV-WIRING.md` |
| QSA-CONSUMER | Indexer score + top-k 选择 | INDEXER-KV | **PASS**（33 项；★ mask 轴向修正；120/120 对拍官方；packed 前缀三条断言）| `REPORTS/QSA-CONSUMER.md` |
| QSA-CONSUMER-CUDA | Indexer score/top-k GPU kernel | QSA-CONSUMER | **PASS**（8 项 GPU；★ ReLU 位置错（先点积再 ReLU）；★ top-k 非索引单调；taken-set + 配对归约）| `REPORTS/QSA-CONSUMER-CUDA.md` |
| QSA-01a | expand_groups GPU + 稀疏 gather 等价性 | QSA-CONSUMER-CUDA | **PASS**（★ 全集==稠密 rtol=1e-12；★ 页查找已存在，稀疏只是换来源（比 BLOCKER 更乐观））| `REPORTS/QSA-01A.md` |
| QSA-01b | sparse attention kernel | QSA-01a | **BLOCKER**（寻址模型不同：连续前缀 vs 稀疏选择集；`column_base` 标量需改指针；共享内存需重算）| `REPORTS/QSA-SPARSE-ATTENTION-BLOCKER.md` |
| INDEXER-MASKED | Indexer valid-prefix 写入 | QSA-CONSUMER | **PASS**（26 项；判据 `max_count < width`；table stride 推导；keys-only 两路共享）| `REPORTS/INDEXER-MASKED.md` |
| QSA-01 | SM75 sparse attention optimized | Q4-04 | **PARTIAL**：dense grouped shared-memory blocker 已修，1180 passed；QSA sparse caller、官方 indexer、多 query/tail/cache 回滚未完成 | `REPORTS/QSA-PRODUCTION.md`, `QSA-01-FIX.md` |
| INDEXER-TAIL | 主 RoPE cos/sin 同源消费 + 跨 chunk tail | INDEXER-KV | **PASS（tail 子阶段）**：CPU 24 passed；外部 GPU 5 passed + memcheck 0 errors；rotation bitwise 相等；尚未接生产 caller | `REPORTS/QSA-PRODUCTION.md` |
| PERF-01 | Grouped Tile / 共享 A8 / 融合优化 | Q4-04 | TODO | |
| PERF-02 | 通信 overlap & adaptive scheduler | MEM-01, MEM-02, Q4-04 | TODO | |
| QT-04 | 校准、敏感专家混合精度 | Q4-04 | TODO | |
| SERVE-01 | Continuous batching、长期稳定性 | MEM-02, Q4-04 | TODO | |
| MTP-02 | 原生 MTP sharded 权重与 Draft/Verify reference | MTP-01, Q4-04, WP-01 | TODO | |
| MTP-03 | Target/Draft 事务、回滚 | MTP-02, MEM-02, Q4-02 | TODO | |
| MTP-04 | k 扫描、单卡对照、hot embedding/graph | MTP-03, SERVE-01 | TODO | |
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

历史报告内容保留，以上状态以本轮复核报告为准。
