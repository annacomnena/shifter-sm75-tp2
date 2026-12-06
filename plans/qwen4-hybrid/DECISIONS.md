# Qwen4-35B-A3B 数值契约与格式决策

每条都标注来源等级：**[核实源码]** / **[用户实测]** / **[官方文档]** / **[设计假设]**

---

## D-001 目标模型规格（部分锁定）

来源：**[官方文档]** HuggingFace 模型卡 + config.json（经 Qiita/HF blog/dev.to 三处交叉验证，2026-12-04）

| 参数 | 值 | 状态 |
|---|---|---|
| 层数 | 40 | 已锁定（三处来源一致） |
| hidden_size | 2048 | 已锁定 |
| Routed experts | 256 | 已锁定 |
| Top-K | 8（+1 shared） | 已锁定 |
| moe_intermediate_size | 512 | 已锁定 |
| 总存储参数 | **56,823,261,843（56.8B）** | 已锁定 |
| 激活参数 | **约 1.13B 是专家；稠密骨干约 1.9B；合计约 3.0–3.8B** | 已锁定 |
| 上下文 | 1,048,576 原生 | 已锁定 |
| 许可 | Apache-2.0 | 已锁定 |

### 参数分解（精确，来自 config.json 算术）

```
per_expert = 3 * 2048 * 512        = 3,145,728
routed     = per_expert * 256 * 40 = 32.21B   (57%)
ngram      = 10,000,000 * 2048     = 20.48B   (36%)
token_emb  = 248,320 * 2048        =  0.51B   (2%)
lm_head    = 248,320 * 2048        =  0.51B   (2%)   <- untied, 不共享
shared     = per_expert * 40       =  0.13B   (<1%)
其他（attn/DeltaNet/vision/MTP/norm）≈ 3.0B   (5%)
```

**token_emb 与 lm_head 是 untied（不绑权重）**，两端各 0.51B。

---

## D-002 层类型：3:1 混合，不是全 Full Attention

来源：**[官方文档]** config.json `layer_types`

```
10 × [ 3 × (GatedDeltaNet 线性注意力 → MoE) → 1 × (Qwen Sparse Attention → MoE) ]
```

**GDN = 30 层，QSA = 10 层。** 与计划 §1.2 假设一致，但计划未记录这个 3:1 的重复结构。

影响：
- 只有 10 层的 KV 需要长上下文管理（其余 30 层是固定大小的 GDN state）
- 这解释了 1M 上下文为何可行 —— **不是靠 QSA 稀疏，而是 3/4 的层根本不用 KV cache**

---

## D-003 QSA Indexer 是 MQA（4 Query / 1 Shared Key）

来源：**[官方文档]** Qiita 对 config.json 的解读

| 项 | 值 |
|---|---|
| Query heads | 4 |
| Key heads | **1（Shared，MQA）** |
| 搜索上限 | **512 blocks** |
| 对应 tokens | **2,048** |

**修正计划 §1.2**：计划写的是 "4 heads、D128、group/compression 4"。真实的 "group/compression" 语义是 **4:1 MQA 共享**，且选择预算单位是 **blocks（512）**，不是 token。

**待 Q4-00 后续确认**：block 大小、D128 是否成立、top-k 的确定性与 tie-break。

---

## D-004 PLE 只在第 2 层注入（`ple_layer_ids: [2]`）

来源：**[官方文档]** config.json

**这是对计划 §8.3 的重要简化**：计划假设 PLE 可能多层注入，实际只有一个注入点（第 2 层，1-indexed 或 0-indexed 待确认）。

表结构：
| 项 | 值 |
|---|---|
| 条目数 | **10,000,000** |
| 维度 | **2048** |
| 参数量 | **20.48B**（= 10M × 2048，精确对上） |
| 分片方式 | **128 个 shard tensors**，位于 layer 1 的 `ple` 模块下 |
| 内容 | bigram + trigram 引用表 |
| 放置 | RAM 或 SSD 可 offload（官方模型卡明确说"不增加加速器内存负担"） |

**修正计划 §8.3.1**：计划估算的 "bigram/trigram 各 8 hash heads × D128 = 16×128" 与真实结构不同。
真实是 **单表 10M 行 × 2048 维**，行索引来自 bigram/trigram 哈希。

**待确认**：哈希函数、hash seed/multiplier、128 分片的 row 分布、scale 编码。

---

## D-005 官方 checkpoint 与第三方 GGUF

| 来源 | 大小 | 说明 |
|---|---|---|
| **Qwen/Qwen4-35B-A3B**（BF16） | **~114 GB**（113,646,523,896 B，33 shards） | 官方 |
| **Qwen/Qwen4-35B-A3B-FP8** | **~60 GB** | 官方 |
| ggml-org GGUF Q8_0 | 59.4 GB | + 0.9 GB vision projector，MTP draft 2.0 GB |
| ggml-org GGUF Q6_K | 51.0 GB | HF blog 的 llama.cpp 示例 |
| ggml-org GGUF Q4_K_M | 36.0 GB | MTP draft 1.3 GB |
| Unsloth UD-Q4_K_M | ~35 GB | 两个文件（23.7 + 11.5 GB） |
| Unsloth UD-IQ1_S | ~21 GB | 最小构建 |

**对本项目的意义**：
- 路线 S（复用 SQ4/SQ5）需要已有合法 SQ 权重 —— **官方没有发布 SQ 格式**
- 路线 P（自主转换）**必须从 BF16 / FP8 / Q8_0 出发**
- **FP8（60 GB）是最现实的起点**：比 BF16 小一半，且 Qwen3.8 的 SQ8 转换链路已验证

---

## D-006 Tokenizer 必须用 reference 实现

来源：**[官方文档]** 模型卡 Best Practices

- 需要 **`tiktoken`** + **`trust_remote_code=True`**
- 附带 `tokenizer-compat/` 的 Jinja 模板**仅用于兼容**
- **两者 token ID 会不同**：参考实现把控制 token 和普通 token 在 ID 层面区分

**对本项目的意义**：BM25/PPL 评测必须用 reference tokenizer，否则数值不可比。
27B 的 SQ8 自带 `tokenizer.json`（BPE，vocab 248044），**Qwen4 的 vocab 是 248,320，不同**。

---

## D-007 数值契约（沿用计划 §3.2，已核实的硬件事实）

来源：**[用户实测]** 本轮 SM75 实测

```text
W8: R8 = stored_int8
W4/5: R8 = integer_decode(code, group_metadata)
I32[m,n] = sum_k A8[m,k] * R8[n,k]
Y[m,n] = a_m * s_n * I32[m,n] + bias（若有）
```

已核实硬件约束：

| 项 | 实测 |
|---|---|
| FP16 f32acc | 45.15 TFLOPS |
| FP16 f16acc | 91.05 TFLOPS（2.00×，GeForce 半速限制） |
| INT8 `mma.s8.s8.s32` m8n8k16 | **133.14 TOPS = 2.95× 半速 f16** |
| INT4 峰值 | 237 TOPS（55% of 430 理论） |
| `m16n8k32` | **需 sm_80+，SM75 不可用** |

**关键**：INT4×INT8 在 SM75 不是硬件指令，W4A8 必须在 MMA 前重建 INT8。
**不得把 INT4 的 237 TOPS 当作 W4A8 的实际算力**（重建开销会吃掉大部分）。

---

## D-008 已注册的 MoE 格式与 policy（本轮静态核实）

来源：**[核实源码]** `regions/shared/cuda/moe/operands.cpp`

| 格式 | geometry | policy |
|---|---|---|
| INT8_CHANNEL（Routed） | H2048/E256/K8/I512 | **硬性 `A16Only`** |
| INT4/INT5/INT6（G8/G16 低比特，Routed） | H2048/E256/K8/I512 | `valid_linear_policy`（**允许 A8/A4**） |
| INT8_CHANNEL（Shared） | I512 | `valid_linear_policy`（**允许 A8**） |
| 其他 geometry | 2560/E512/K10 | 同上 |

**新增发现（计划未记录）**：
路线 S（SQ4/SQ5）的 Routed 低比特组合**已允许 A8/A4**，不需要先解 `A16Only`。
只有 W8A8 Routed 需要放开 `INT8_CHANNEL` 的 `A16Only`（MOE-02）。

---

## D-009 EP2 拓扑（计划 §5.1，采纳）

| 模块 | 分布 |
|---|---|
| QSA 主 Q/KV、GDN projections/state | TP2 |
| **Routed Experts** | **每卡 128 个完整专家（16.1B 参数）** |
| Router / HC / 残差 | 逻辑复制 |
| Shared Expert | 第一版 Rank 0 计算 |
| **PLE 20.48B** | **CPU RAM/mmap 一份共享** |
| Token Embedding | 待定（CPU 或 GPU，V248320×H2048 = 970 MiB bf16 / 485 MiB int8） |
| LM Head | GPU vocab TP2（每卡 0.51B/2） |

**关键约束**：两 rank 都持有完整 Hidden State，无需 token All-to-All；
只需在同层 mixer 输出和专家输出边界规约。

---

## 未锁定项（Q4-00 剩余工作）

| 项 | 阻塞原因 |
|---|---|
| 完整 config.json 原文 | HF `raw/main` 与 API 均 404；需从实际下载的 checkpoint 读取 |
| QSA block 大小、D128、top-k tie-break | 需读参考实现代码 |
| PLE 哈希函数、seed、128 分片的 row 映射 | 需读参考实现代码 |
| `ple_layer_ids` 是否 0-indexed | 需读 config.json 原文 |
| Hyper-Connections 具体公式 | 计划 §1.2 标为"待配置确认"；搜索未见公开描述，可能不存在于 Qwen4 |
| GDN head 数、normalization 细节 | 需读 config |
| Vision encoder 规格 | 本项目先不做多模态，可延后 |
| MTP 张量清单与 alias 关系 | MTP-01 |

**Hyper-Connections 存疑**：计划 §8.2 假设"四路残差流，低秩 256"。在本次搜索的多篇 Qwen4 解读（Qiita 逐 config.json 分析、dev.to 参数分解、HF blog）中**均未提及 Hyper-Connections**。这与 Qwen3-Next 系列的架构描述不符。**必须在 Q4-00 用真实 config.json 确认该项是否存在**，否则 §8.2 的工作量估算是虚的。
