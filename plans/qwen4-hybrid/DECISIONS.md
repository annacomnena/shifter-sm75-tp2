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

**Hyper-Connections 已由官方规格确认存在**（见 D-010）。此前基于第三方解读的质疑已撤回。

---

## D-010 官方完整架构规格（ModelScope 模型卡，2026-12-04）

来源：**[官方文档]** `modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8` 模型卡（官方发布，13,807 下载，60.20 GB）

这一步**补齐了计划 §1.2 所有"从配置推导"的空缺**，并**证实了 §8.2 的 Hyper-Connections 假设**。

### 层布局

```
10 × ( 3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE) )
```

40 层 = 30 GDN + 10 QSA。与 D-002 一致。

### Gated DeltaNet

| 项 | 值 |
|---|---|
| 线性注意力头数 | **V = 32, QK = 16** |
| 头维度 | **128** |

**注意：GDN 的 V heads (32) 与 QK heads (16) 不相等。** 这与 27B 的 Qwen3.5 结构可能不同，TP 分片需按 32/16 分别处理。
计划 §1.2 只写了 "GDN / QSA 层数 30 / 10"，没有 head 数 —— 现已补齐。

### Qwen Sparse Attention (QSA)

| 项 | 值 |
|---|---|
| 注意力头数 | **Q = 16, KV = 2** |
| 头维度 | **256** |
| RoPE 维度 | **64** |
| 索引器结构 | **MQA：4 Query heads + 1 shared Key head** |
| 索引器头维度 | **128** |
| 预算 | **512 blocks 或 2048 tokens** |

**修正 D-003**：QSA 主注意力是 Q16/KV2（8:1 GQA），而索引器是 4:1 MQA。两者是不同的分组比，不要混淆。
计划 §1.2 的 "Query / KV Heads 16 / 2" 指的是**主注意力**，正确。

### MoE

| 项 | 值 |
|---|---|
| 专家总数 | 256 |
| 激活 | 8 routed + 1 shared |
| 专家中间层维度 | 512 |

与计划一致。

### ★ 门控残差（Gated Residual = Hyper-Connections）

| 项 | 值 |
|---|---|
| **分支数** | **4** |
| **瓶颈秩** | **256** |

**计划 §8.2 的假设"四路残差流，低秩 256"完全正确。**
我上一轮基于 5 篇第三方解读未提及而提出的质疑**已撤回**：第三方解读确实遗漏了这项，官方规格有。

### ★ 门控残差（Gated Residual）的实际形状（实测，2026-12-06）

`hc_count=4, hc_lowrank=256` 的**语义不是 4 条独立的 2048 维残差流**，而是：

```
每个 mixer 前后各一套 HC（attn_ / mlp_），共 40×2 = 80 组，每组 4 张量：
  hc_norm.weight         (8192,)        # 4 × 2048 拼接后的归一化
  input_mix_weight_down  (256, 8192)    # 降秩到 256
  input_mix_weight_up    (8192, 256)    # 升秩回 8192
  block_inject_weight    (4, 8192)
全局 hyper_connection_mixer：hc_norm(8192,) / down(256,8192) / up(8192,256)
```

**每层多 4 次小 GEMM（2 down + 2 up），40 层共 160 次。**
这部分权重只有 0.64 GiB，但**算子数量与延迟不可忽略**。

### LM 输出与 MTP

| 项 | 值 |
|---|---|
| LM 输出 | 248,320（填充后） |
| MTP | **1 层，多步训练** |

### 上下文

1,048,576 原生。

### 权重与张量类型

ModelScope 文件信息标注：**张量类型 F32 · BF16 · I64 · F8_E4M3**。
即 **FP8 checkpoint 是 E4M3，但内含 BF16 和 F32 张量** —— 不是纯 FP8。
占 60.20 GB（官方页面标注）。

### 对计划 §7.1 容量预算的影响

按官方 head 数重算：

| 模块 | 参数 | 说明 |
|---|---|---|
| Routed experts | 32.21B | 已核实 |
| N-gram PLE | 20.48B | 已核实，仅第 2 层 |
| token_emb + lm_head | 1.02B | untied |
| shared expert | 0.13B | |
| **GDN (30 层)** | 需按 V32/QK16/D128 计算 | 计划未算 |
| **QSA (10 层)** | 需按 Q16/KV2/D256 计算 | 计划未算 |
| **门控残差 (4 分支, 秩 256)** | 需按 4 × 2048 × 256 估算 | 计划未算 |
| MTP | ~2B | 1 层 |

**门控残差的额外开销**（此前计划未计入）：每层 4 个分支 × (2048 → 256 降秩 + 256 → 2048 升秩) 权重
= 4 × (2048×256 + 256×2048) × 40 层 ≈ 4 × 1.05M × 40 = **168M 参数 ≈ 0.17B**
（若只存降秩矩阵则更小）。相对 32.21B 的 routed experts 可以忽略，但**计算路径上每层多 4 次小 GEMM**，需计入 kernel 数量与延迟。

---

## D-011 FP8 checkpoint 只量化 Routed Experts

来源：**[核实源码]** `models/Qwen4-35B-A3B-FP8/config.json` 的 `quantization_config`

```json
{"quant_method": "fp8", "weight_per_tensor": false, "act_per_tensor": false,
 "activation_scheme": "dynamic", "weight_block_size": [128, 128],
 "modules_to_not_convert": [809 条]}
```

`modules_to_not_convert` 809 条分类：

| 类别 | 条数 |
|---|---|
| hyper_connection | 250 |
| router / shared_expert_gate | 123 |
| linear_attn（in_proj_a/b/qkv/z, out_proj）与 shared_expert 等 | 392 |
| conv1d | 30 |
| mtp | 9 |
| ple（conv1d / key_proj / value_proj） | 3 |
| lm_head | 1 |
| embed_tokens | 1 |

**未被排除的只剩 `mlp.experts.*`。**
即：**FP8 只作用于 Routed Experts，其余全部 BF16/F32。**

### 对路线 P 的意义

1. Routed experts 可直接从 **128×128 block-scaled E4M3** 出发再量化
2. GDN / QSA / HC / shared / emb / head 拿到的就是 **BF16**，不受 FP8 block scale 布局影响
3. `activation_scheme: "dynamic"` → 激活是运行时动态量化，**不做离线 pretokenize**

比计划 §3.1 假设简单：不需要从混合精度 FP8 解码全部权重。

## D-012 tokenizer 与批次约束

来源：**[核实源码]** config.json

| 项 | 值 |
|---|---|
| vocab_size | **248,320** |
| bos_token_id / eos_token_id | **248,044** |
| pad_token_id | **None** |
| tokenizer 实现 | `tiktoken` + `trust_remote_code=True` |
| compat 模板 | `tokenizer-compat/`，**token ID 与参考实现不同** |

**27B 的 SQ8 vocab 是 248,044，Qwen4 是 248,320 —— 不同，PPL 不可直接对比。**
无 pad token 意味着变长批次需自行对齐（padding 逻辑不能依赖模型自带的 pad id）。

## D-013 GDN state 是 fp32（与 27B 一致）

来源：**[核实源码]** `mamba_ssm_dtype: "float32"`

我们在 27B 上做的 **f16 张量核 chunk_recurrence**（PPL 2.1671，kernel −39.3%）**其数值前提在 Qwen4 上成立**：
state 本身 f32 落地，只在每次 MMA 前转 f16。
但注意 Qwen4 的 GDN head 几何不同：**V=32 / QK=16 / D=128**（27B 的对应值需另行核对），分片与 warp 划分需重算。

## D-014 容量结论：BF16 物理不可能

来源：**[用户实测]** 按 D-010/D-011 参数算术

EP2 每卡 128 个完整 expert：

| 精度 | Routed/卡 | 其他/卡 | 合计 GiB | 22 GiB 余量 |
|---|---|---|---|---|
| BF16 | 30.00 | 1.97 | **31.97** | **−9.97（不可能）** |
| 官方 FP8 | 15.00 | 1.97 | **16.97** | +5.03（可行但紧） |
| W4 纯 code | 7.50 | 1.97 | 9.47 | +12.53 |
| **W4/W5 混合 4.58 bpw** | 8.59 | 1.97 | **10.56** | **+11.44** |

**低比特是必需条件，不是优化项。**
官方 FP8 可作为"先跑通"的中间态（余 5 GiB 够 KV/state/workspace 的最小配置），
但要支持 32K 以上上下文与多 slot，必须走到 W4/W5。

---

## D-015 实测权重清单（64,361 个张量）

来源：**[用户实测]** `tools/qwen4_inventory.py`

```
33 个 safetensors / 64,361 tensors / 60,156,564,986 B = 56.03 GiB
```

| 类别 | GiB | dtype |
|---|---|---|
| routed_experts | **30.01** | F8_E4M3 + F32 scale_inv |
| ple | **19.11** | F8_E4M3(128 shard) + BF16(7) + I64(3) |
| gdn | 1.88 | BF16 |
| lm_head | 0.95 | BF16 |
| embed_tokens | 0.95 | BF16 |
| vision | 0.83 | BF16 |
| mtp_experts | 0.75 | F8_E4M3 |
| hyper_connection | 0.64 | BF16 |
| qsa | 0.53 | BF16 |
| shared_expert | 0.23 | BF16 |
| router_gate | 0.04 | BF16 |
| mtp_other | 0.10 | BF16 |

**FP8 block scale 布局**：routed expert `gate_proj` 是 `(512,2048) F8_E4M3` + `(4,16) F32 scale_inv`，
`down_proj` 是 `(2048,512)` + `(16,4)`。即 **128×128 分块，每块一个 F32 scale**，与 `weight_block_size: [128,128]` 一致。

---

## D-016 QSA q_proj 是 8192 行（含 sigmoid 输出门）

来源：**[用户实测]** 张量 shape

```
q_proj  (8192, 2048)   ← 16 heads × D256 × 2，其中 2 = query 路 + gate 路
k_proj  ( 512, 2048)   ← 2 heads × D256
v_proj  ( 512, 2048)
o_proj  (2048, 4096)   ← 输入是 16 heads × D256 = 4096
```

对应 `output_gate_type: "sigmoid"`：Q 侧同时产出 query 与 gate，gate 做 sigmoid 后乘到 attention 输出。

**计划 §1.2 与 §5.2 都按 4096 计算，必须修正为 8192。**
TP2 分片时 q_proj 按 head 切（每卡 8 heads → 4096 行），但 **gate 路必须与 query 路同 head 同卡**，否则 sigmoid 无法配对。

---

## D-017 GDN 投影分解

来源：**[用户实测]** 张量 shape

```
in_proj_qkv (8192, 2048) = q(16×128=2048) + k(16×128=2048) + v(32×128=4096)
in_proj_z   (4096, 2048) = 32 × 128        # value 门控
out_proj    (2048, 4096) = 32 × 128        # 注意输入是 4096（V 侧）
in_proj_a/b (  32, 2048) # 每 head 一个标量
A_log, dt_bias (32,)
conv1d      (8192, 1, 4)
```

V heads 32 / QK heads 16 不对称。**out_proj 的 K 维是 4096（V 侧），不是 8192**，
与 27B 的 Qwen3.5 GDN 不同，f16 MMA 改动的 warp 划分需重算。

---

## D-018 PLE 真实结构（修正 D-004）

来源：**[用户实测]** 张量 shape + 元数据

```
ngram_heads_offsets     16 项 [0, 10000019, 20000098, 30000201, ...]
ngram_heads_vocab_sizes 16 项 [10000019, 10000079, 10000103, ...]  # 各 ≈10M，不等长
shards                  128 × (1250028, 128) F8_E4M3
总行                    1250028 × 128 = 160,003,584
验算                    160,003,584 × 128 = 20.48B  ✅
weight_scale            (1,) BF16 = 0.95703125   # 单张量全局 scale
layer_multipliers       (3,) I64
key_proj (8192,2048)  value_proj (2048,2048)  conv1d (8192,1,4)
norm_query/norm_key/norm_conv (8192,)
```

**PLE 不是"单表 10M × 2048"，而是：16 个 head，各一个独立词表（≈10M 条），每条约 128 维。**
`ple_embed_dim=2048` 是**输出维度**（经 key_proj / value_proj 映射后）。
128 个 shard 按行方向切的是"16 head × ~10M 行"的拼接表。

**矛盾已解决**（官方源码 `modeling_qwen4_moe.py:806`）：

```python
self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram   # (3-1)*8 = 16
```

**16 = 2 种 n-gram 阶数（bigram + trigram）× 每阶 8 个 head。**
`ngram_size=3`（trigram），`context_len = ngram_size-1 = 2`，即上下文长度 2 → 提供 bigram 与 trigram 两种。

详见 `REPORTS/REFERENCE-IMPL.md` §1。

**PLE 是 FP8，不是 BF16**（计划 §8.3 假设 BF16 → 实为 19.11 GiB FP8，BF16 会是 38.2 GiB）。
CPU 侧 offload 需 E4M3 解包能力。

---

## D-019 EP2 每卡容量（实测数据，最终）

来源：**[用户实测]** 清单算术

```
routed 全量 FP8 = 30.01 GiB → 128/256 = 15.00 GiB/卡
非 routed 非 PLE = 5.22 GiB → 均分 2.61 GiB/卡
```

| routed 精度 | routed/卡 | 合计 | 22 GiB 余 |
|---|---|---|---|
| BF16 | 30.01 | 32.62 | **−10.62（不可能）** |
| **FP8（官方）** | 15.00 | 17.61 | **+4.39（紧）** |
| W5 | 9.37 | 11.98 | +10.02 |
| **W4/W5 4.58 bpw** | **8.58** | **11.19** | **+10.81** |
| W4 4.0 bpw | 7.50 | 10.11 | +11.89 |
| W3.5 | 6.56 | 9.17 | +12.83 |

自洽：`16.1e9 × 1 byte = 14.99 GiB` = 实测 FP8/卡 15.00 ✅

**PLE 19.11 GiB 必须在 CPU/SSD，任何 GPU 方案都放不下。**

---

## D-020 【已撤回并更正】QSA 的 KV cache **不**被封顶，32K = 660 MiB

来源：**[核实源码]** `modeling_qwen4_moe.py:1399` `Qwen4MoeTextAttention`、`masking_utils.py:1554` `build_selection_mask`

### 我犯的错误（必须记录，作为反面教材）

先前本节写"QSA 的 KV cache 被封顶在 ~2051 token/层，32K 只需 50 MiB"，**这是错的，错 16 倍。**

错误来源：把 `indexer_budget=2048` 理解为 **cache 长度**。
实际它是 **attention 的可见集合**。

```python
# 1448 行 —— 无条件存全部历史
key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

# 1466 行 —— kv_length 是完整上下文长度，不是 2048
attention_mask = build_attention_mask_from_topk(
    self.config, topk_indices=topk_indices,
    query_states=query_states,
    kv_length=key_states.shape[-2],          # ← 完整 ctx
)

# masking_utils.py:1564 —— mask 形状是 kv_length
selected_counts = torch.zeros(*topk_indices.shape[:-1], kv_length, dtype=torch.int32, ...)
```

**`cache.update()` 累积全部 token；`budget` 只决定"这个 query 能看哪些"，不决定"存多少"。**

### 正确的容量公式

```
主 KV = 10 层(QSA) × ctx × 2 KV head × 256 dim × (K+V) × 2 B(bf16)
      = ctx × 20480 B   → 平均每 token 20 KiB

索引器压缩 KV = 10 层 × (ctx/4) × 128 dim × 1 KV head × 2 B
      = ctx × 640 B     → 每 token 0.625 KiB
```

| 上下文 | 主 KV | 索引器 | 单序列合计 | **2 slots** |
|---|---|---|---|---|
| **32K** | **640.0 MiB** | 20.0 MiB | **660.0 MiB** | **1320.0 MiB (1.29 GiB)** |
| 128K | 2560.0 MiB | 80.0 MiB | 2640.0 MiB | 5160.0 MiB |
| 1M | 20480.0 MiB | 640.0 MiB | **21120.0 MiB (20.6 GiB)** | 41280.0 MiB |

**每 token 20 KiB（bf16 KV）或 10 KiB（int8 KV）。**
**int8 KV 在此仍然有效：640 → 320 MiB，2 slots 1320 → 660 MiB。**

### 断言的自我验算

```
10 × 32768 × 2 × 256 × 2 × 2 = 10 × 32768 × 2048 = 671,088,640 B = 640.0 MiB  ✅
2 slots = 1,342,177,280 B = 1280.0 MiB (主 KV) + 40 MiB (索引器) = 1320 MiB  ✅
```

### 连带回滚

- **W4/W5 仍然是必需的**，不是"性能选择"。官方 FP8 每卡余 4.39 GiB，
  32K×2slot 吃 1.29 GiB（bf16）或 0.65 GiB（int8），加 workspace 后余量已很薄。
- **MEM-01/02 的优先级不能放松**，恢复原规划。
- 仅 D-020 的"512 组 / 2051 token"部分仍然有效：
  它描述的是 **attention 可见集合** 与 **索引器打分矩阵形状**（`4 × T × ctx/4`），
  **这部分是对的**，是性能分析（而非容量分析）的正确输入。

## D-021 Hyper-Connections 的真实语义（修正先前的"四路独立残差流"）

来源：**[核实源码]** `modeling_qwen4_moe.py:1491` `Qwen4MoeTextGatedResidual`

```python
hc_norm              = RMSNorm(8192, group_size=2048)    # 分 4 组归一化
input_mix_weight_down = Linear(8192, 256)                # hc_lowrank=256
input_mix_weight_up   = Linear(256, 8192)
block_inject_weight   = Linear(8192, 4)                  # 4 个标量

forward(hyper_input):                                    # (B,T,8192)
    normed = hc_norm(hyper_input)
    w = sigmoid(input_mix_weight_up(silu(input_mix_weight_down(normed) / 4)))
    mixed = (w.unflatten(-1,(4,2048)) * normed.unflatten(-1,(4,2048))).mean(dim=-2)   # → 2048
    inject = 2*sigmoid(block_inject_weight(normed) / 4)                               # → (B,T,4)
    return mixed, hyper_input, inject
```

每层调用两次（`attn_hyper_connection` / `mlp_hyper_connection`）：
```python
hidden, hyper_input, inj = hc(hidden)
hidden = mixer(hidden)                                   # GDN 或 QSA，输入 2048
hidden = hyper_input + (hidden.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)   # 加回 8192
```

### 修正内容

| 先前描述 | 实际 |
|---|---|
| "4 条独立残差流，各 2048" | **残差是单一 8192 张量，4 是 `hc_count` 分组** |
| "每层 4 次小 GEMM，共 160 次" | ✅ 正确（2 次 HC × 2 GEMM） |
| HC 只在 MLP 前 | **attn/mixer 前也有一次** |
| — | 另有全局 `hyper_connection_mixer`（`use_combine=False`，无 inject） |

计算量：每层 `2×(8192×256 + 256×8192) + 2×(8192×4)` ≈ 8.39M MAC
40 层 ≈ 335M MAC vs routed experts 1007M MAC → **约占 1/3**，不可忽略。

---

## D-022 MoE 参考实现的张量布局差异（转换注意）

来源：**[核实源码]** `modeling_qwen4_moe.py:668` `Qwen4MoeTextExperts`

```python
gate_up_proj = Parameter(num_experts, 2*intermediate, hidden)   # (256,1024,2048) 合并
down_proj    = Parameter(num_experts, hidden, intermediate)     # (256,2048,512)
...
gate, up = linear(x, gate_up_proj[e]).chunk(2, dim=-1)          # 前一半是 gate
```

**checkpoint 里 gate/up 是分开的**（`experts.N.gate_proj` (512,2048) / `up_proj` (512,2048)）。
→ **转换时必须按 `[gate; up]` 顺序 concat**，否则 `chunk(2)` 取错。

路由器（`norm_topk_prob=True`，config 默认值，未在 config.json 显式给出）：
```python
probs = softmax(logits.float(), -1)
top_value, top_idx = topk(probs, 8)
top_value /= top_value.sum(-1, keepdim=True)    # ← 必须复刻
```

共享专家：
```python
shared_expert = MLP(intermediate=512)
shared_expert_gate = Linear(2048, 1)
```

---

## D-023 PLE 可在 CPU 完全离线复现（无随机性）

来源：**[用户实测]** 复现验证

`layer_multipliers` 用 splitmix64 确定性生成：
```python
_MASK64=(1<<64)-1; _SPLITMIX_GAMMA=0x9E3779B97F4A7C15
_SPLITMIX_M1=0xBF58476D1CE4E5B9; _SPLITMIX_M2=0x94D049BB133111EB
_PRIME_1=10007; seed=1234 (config 默认)

def splitmix64(v):
    v=(v+_SPLITMIX_GAMMA)&_MASK64
    v=((v^(v>>30))*_SPLITMIX_M1)&_MASK64
    v=((v^(v>>27))*_SPLITMIX_M2)&_MASK64
    return (v^(v>>31))&_MASK64

half = max(1,((1<<63)-1)//max(248320,1)//2)
base = seed + _PRIME_1*ple_layer_index
mult[i] = 2*(splitmix64((base+_SPLITMIX_GAMMA*(i+1))&_MASK64) % half) + 1
```

**验证：`build(248320,3,0,1234)` 输出 `[23703573157769, 20109073645365, 8052911324071]`，
与 checkpoint 逐位一致。** ✅

词表大小：`_find_nth_prime_after(9_999_999, global_head_idx+1)` —— 纯素数搜索，确定性。
填充：`ceil(160003086/512)*512 = 160003584`。

**结论：PLE 的索引计算与词表布局可 100% 在 CPU 复现，不需要任何浮点或随机。**
这是 PLE-01 的完备前提。

---

## D-024 PLE 注入目标与门控（修正先前描述）

来源：**[核实源码]** `modeling_qwen4_moe.py:912` `Qwen4MoeTextPLELayer`

```python
key_proj   = Linear(2048, 8192)        # ple_embed_dim → hc_hidden_size
value_proj = Linear(2048, 2048)        # ple_embed_dim → hidden_size
norm_key/norm_query/norm_conv = RMSNorm(8192, group_size=2048)
conv1d     = Conv1d(8192,8192,kernel=4,groups=8192,dilation=3)   # depthwise, dilation=ngram_size
short_conv_state_len = (4-1)*3 = 9
```

前向：
```python
emb = ple_embedding(input_ids)                    # (B,T,2048)
key_normed   = norm_key(key_proj(emb))            # (B,T,4,2048)
value        = value_proj(emb)                    # (B,T,2048)
query_normed = norm_query(hidden_states)          # (B,T,4,2048)  ← 入参是 8192 维
gate = (key_normed*query_normed).sum(-1,keepdim).div(sqrt(2048))
gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()      # 保号平方根，不是纯 sigmoid
gated = sigmoid(gate) * value.unsqueeze(-2)
out = gated + short_conv(norm_conv(gated))        # 残差 + depthwise conv(silu)
```

**修正**：
- PLE **输出 8192 维**（注入 HC 的 4 路拼接），不是 2048
- 门控是 **保号平方根后再 sigmoid**，不是单纯 sigmoid
- `conv1d` 是 **depthwise、dilation=3、kernel=4、带 silu**

官方关于 PLE 显存的注释（`modeling_qwen4_moe.py:1016`）：
```
# This embedding is so big (~95 GiB) ... we must completely skip it from device_map
_no_placement_params = ["ple.ple_embedding.ngram_embedding.weight"]
```
**CPU offload 是官方设计，不是我们的妥协。**
