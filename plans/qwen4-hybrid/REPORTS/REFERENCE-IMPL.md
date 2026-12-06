# 官方参考实现解读（transformers 5.26.0 `qwen4_moe`）

来源：**[核实源码]** `.../transformers/models/qwen4_moe/modeling_qwen4_moe.py`（2779 行）
获取方式：`pip install transformers==5.26.0`（正对应 checkpoint 的 `transformers_version: 5.26.0.dev0`）

**此前报告中的 PLE / HC / QSA 三处描述，全部以此文件为准；本文纠正其中的推测。**

---

## 1. PLE —— 彻底解决 `heads_per_ngram` 矛盾

### 1.1 决定性一行

```python
# modeling_qwen4_moe.py:804-806
self.ngram_size      = config.ngram_size        # 3
self.context_len     = self.ngram_size - 1      # 2
self.heads_per_ngram = config.heads_per_ngram    # 8
self.ngram_heads     = (self.ngram_size - 1) * self.heads_per_ngram   # = 2 * 8 = 16
```

**这就解释了"config 说 8、张量说 16"的矛盾：**
16 = `(ngram_size - 1) × heads_per_ngram` = **2 种 n-gram（bigram + trigram）× 8 heads**。

不是我先前猜的"8 heads × 2 套"，而是**每种 n-gram 阶数各 8 个 head**，共 16。

### 1.2 词表构造（确定性，可离线复现）

```python
for head_idx in range(self.ngram_heads):          # 0..15
    global_head_idx = ple_layer_index * self.ngram_heads + head_idx
    size = _find_nth_prime_after(self.ngram_vocab_size_base - 1, global_head_idx + 1)
```

**每个 head 的词表大小 = 第 (global_head_idx+1) 个 ≥ 10,000,000 的质数。**
实测 `ngram_heads_vocab_sizes = [10000019, 10000079, ...]` 正是这样生成的 —— **完全可用 Python 复现，无需随机数**。

`total_vocab_size = sum(sizes) = 160,003,086`，然后：

```python
padded = ceil(160003086 / 512) * 512 = 160,003,584   # ← 与实测 128 shards × 1250028 精确一致
ngram_embedding = nn.Embedding(160003584, head_dim_per_ngram)
head_dim_per_ngram = ple_embed_dim // ngram_heads = 2048 // 16 = 128
```

**验算闭合**：`160,003,584 × 128 = 20.48B` ✅（先前算的 20.4804B）

### 1.3 n-gram 索引计算（核心算法）

```python
# 对每个 ngram 阶数 ngram ∈ {2, 3}：
start_idx = (ngram - 2) * heads_per_ngram
mixed_ids = shifted_tokens[0] * layer_multipliers[0]
for position in range(1, ngram):
    mixed_ids = XOR(mixed_ids, shifted_tokens[position] * layer_multipliers[position])
ngram_ids = mixed_ids.unsqueeze(-1) % head_vocab_sizes[start:end]
ngram_ids = ngram_ids + head_offsets[start:end]
```

即 **XOR-multiply 哈希**，多种子线性组合，再取模到各自 head 的词表。
`layer_multipliers` 由 `_build_layer_multipliers(vocab_size, ngram_size, ple_layer_index, seed)` 用 splitmix64 确定性生成 —— **实测 3 个大整数已记录，可直接硬编码**。

### 1.4 token 位移：忽略 EOS 的右移

```python
def _shift_right_ignore_eos(token_ids, shift, ...):
    # 按 EOS 切分段（且支持 packed seq_idx）
    # 段内右移 shift 位；越界位置填 EOS
```

**含义**：n-gram 上下文以 EOS 为界重置，因此 PLE 依赖**精确的 EOS 位置**。
`eos_token_id = 248044`（config 的 `text_config.eos_token_id`，非 list）。

### 1.5 分片与填充

```
真实总行数 160,003,086
分片 128，每片 ceil(160003086/128) = 1,250,028 行
填充 498 行（仅末片补零）
128 × 1,250,028 = 160,003,584
```

**填充行是零权重，读取时需注意（但它们是有效 embedding 地址，只是值全零）。**

### 1.6 PLE 的投影与注入（`Qwen4MoeTextPLELayer`）

```python
key_proj   = Linear(ple_embed_dim=2048, hc_hidden_size=8192)   # (8192, 2048) ✅实测
value_proj = Linear(ple_embed_dim=2048, hidden_size=2048)      # (2048, 2048) ✅实测
norm_key / norm_query / norm_conv = RMSNorm(8192, group_size=2048)
conv1d = Conv1d(8192, 8192, kernel=4, groups=8192, dilation=ngram_size=3)  # 深度可分离，dilation 3
```

前向：

```python
embeddings = ple_embedding(input_ids)                      # (B,T,2048)
key_normed   = norm_key(key_proj(embeddings))              # (B,T,8192) -> (B,T,4,2048)
value        = value_proj(embeddings)                       # (B,T,2048)
query_normed = norm_query(hidden_states)                    # (B,T,4,2048)
gate = (key_normed * query_normed).sum(-1,keepdim=True) / sqrt(2048)   # (B,T,4,1)
gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()      # 保号的平方根
gated_value = sigmoid(gate) * value.unsqueeze(-2)           # 广播到 4 路
out = gated_value + short_conv(norm_conv(gated_value))      # 残差 + 深度卷积
                                                             # 输出 (B,T,8192)
```

**关键点**：
- **注入目标是 hyper-connection 的 4 路拼接张量（8192），不是普通的 2048 残差**
- `gate.abs().clamp_min(1e-6).sqrt() * gate.sign()` 是"保号平方根"，不是单纯 sigmoid
- `conv1d` 是 **depthwise、dilation=3、kernel=4 带 silu 激活**，`short_conv_state_len = (4-1)*3 = 9`
- 输出直接加到 `hidden_states`（此时已是 8192 维）

### 1.7 官方关于 PLE 显存的注释（决定性）

```python
# modeling_qwen4_moe.py:1016
# This embedding is so big (~95 GiB) that on most hardware setups, we must completely skip 
# it from the `device_map` ...
_no_placement_params = ["ple.ple_embedding.ngram_embedding.weight"]
```

**官方明说 ~95 GiB（BF16），且强制从 device_map 排除。**
我们的 FP8 checkpoint 里它是 19.11 GiB。**CPU/SSD offload 是官方设计，不是我们的妥协。**

---

## 2. Hyper-Connections —— 真实语义

```python
class Qwen4MoeTextGatedResidual:
    hc_norm              = RMSNorm(8192, group_size=2048)     # 分 4 组归一化
    input_mix_weight_down = Linear(8192, 256)     # hc_lowrank
    input_mix_weight_up   = Linear(256, 8192)
    block_inject_weight   = Linear(8192, 4)       # ← 4 个标量

forward(hyper_input):        # hyper_input: (B,T,8192)
    normed = hc_norm(hyper_input)
    w = sigmoid( input_mix_weight_up( silu( input_mix_weight_down(normed) / hc_count ) ) )
    w = w.unflatten(-1,(4,2048))
    mixed = (w * normed.unflatten(-1,(4,2048))).mean(dim=-2)     # → (B,T,2048)
    inject = 2*sigmoid( block_inject_weight(normed) / hc_count ) # → (B,T,4)
    return mixed, hyper_input, inject
```

每层调用两次（mixer 前、MLP 前）：

```python
# attn_hyper_connection
hidden_states, hyper_input, injection_weights = attn_hc(hidden_states)
hidden_states = mixer(hidden_states)                       # GDN 或 QSA，输入是 2048
injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
hidden_states = hyper_input + injection.flatten(-2)         # 加回 8192
```

**真实语义（修正先前的 C-02 描述）：**

| 我先前说 | 实际 |
|---|---|
| "4 条独立残差流" | ❌ **残差是全宽 8192 的单一张量**，4 是 `hc_count` 维 |
| "每层 4 次小 GEMM" | ❌ **每层 2 次（attn_hc + mlp_hc），每次 2 个 GEMM（down+up），共 4 次 GEMM/层** |
| "block_inject 是 (4,8192) 权重" | ✅ 正确，但它是 **Linear(8192→4)**，产出 4 个标量 |

**计算量（每层）：**
```
attn_hc: down 8192→256, up 256→8192, inject 8192→4
mlp_hc:  同上
= 每层 2×(8192×256 + 256×8192) + 2×(8192×4) 
≈ 每层 8.39M MAC，40 层 = 335M MAC
```
相对 routed experts（每 token 3.1M × 8 experts × 40 = 1007M）约 **1/3**，不可忽略但也不是主要项。

**全模型共一个 `hyper_connection_mixer`**（`use_combine=False`，无 block_inject），只在模型入口做一次从 2048 → 8192 的混合。

---

## 3. QSA —— 真实机制，且改变了 KV 容量结论

### 3.1 主注意力是 q_proj 双路（C-01 证实）

```python
self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim * 2)   # 16*256*2 = 8192 ✅
query_states, gate = torch.chunk(q_proj(x).view(..., -1, head_dim*2), 2, dim=-1)
...
attn_output = attn_output * torch.sigmoid(gate)     # ← 输出门
```

### 3.2 索引器（`Qwen4MoeTextQSAIndexer`）

```python
index_qk_proj = Linear(2048, (4+1)*128)          # (640, 2048) ✅实测
q_layernorm = RMSNorm(128)   k_layernorm = RMSNorm(128)
```

前向：
```
q,k = split(index_qk_proj(x), [4*128, 1*128])
q = q_layernorm(q).view(B,T,4,128); q = rope(q, cos, sin)
k = k.view(B,T,1,128).squeeze(2)
states = cat([k, cos, sin], -1)                    # 把 cos/sin 也塞进流里一起分组
groups, tail = prepare_compression_groups(states, mask, group_size=4)
k = k_layernorm(mean(groups[:, :, :, :128], dim=2)) # 组内均值 → 压缩
k = rope(k, cos_groups[:,:,0], sin_groups[:,:,0])
scores = q @ k^T  (float32)                         # (B,4,T,G)
scores = scores.relu().sum(dim=-2) / sqrt(128)     # 4 head 求和，relu 后
return select_compression_indices(scores, mask, token_budget=2048, group_size=4)
```

**要点**：
- 压缩是 **4 个 token 一组求均值**（不是可学习压缩）
- 打分 **relu 后跨 4 个 query head 求和**（不是 softmax 加权）
- `k_layernorm` 后**再做 RoPE**（用组内第 0 个 token 的 cos/sin）

### 3.3 选择的语义（`select_compression_indices`）

```python
group_budget = budget // group_size     # 2048 // 4 = 512 组
groups = select_topk_indices(scores, group_budget)
# 每组展开成 group_size=4 个 token
indices = (groups[...,None]*4 + arange(4)).flatten(-2)   # 最多 2048 个 token
# include_tail=True：额外追加未完成的最后一组（最多 3 个 token）
tail = complete_groups*4 + arange(3)
```

**关键**：`budget` 计的是 **token**（=2048），不是 block。
展开后最多 **2048 + 3 = 2051** 个 token。

### 3.4 ★ KV 容量：**不封顶**，32K = 660 MiB（先前此节结论错误，已更正）

**我先前的错误**：把 `indexer_budget=2048` 当成 cache 长度，得出"32K 只需 50 MiB，少 20 倍"。
**实际 `budget` 是 attention 的可见集合，cache 存全部 ctx。**

决定性证据（`modeling_qwen4_moe.py:1448,1466` + `masking_utils.py:1564`）：

```python
# 1448 —— 无条件累积全部历史
key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

# 1466 —— kv_length 是完整上下文
attention_mask = build_attention_mask_from_topk(..., kv_length=key_states.shape[-2])

# masking_utils:1564 —— mask 形状就是 kv_length
selected_counts = torch.zeros(*topk_indices.shape[:-1], kv_length, ...)
```

所以 `topk_indices` 最多 2051 个 token 是**"这个 query 能看哪些"**，不是**"存多少"**。

### 正确公式

```
主 KV      = 10 层 × ctx × 2 KV head × 256 dim × (K+V) × 2 B = ctx × 20480 B
索引器 KV  = 10 层 × (ctx/4) × 128 dim × 1 KV head × 2 B     = ctx × 640 B
```

| 上下文 | 主 KV | 索引器 | 单序列 | 2 slots |
|---|---|---|---|---|
| **32K** | **640.0 MiB** | 20.0 MiB | **660.0 MiB** | **1320.0 MiB (1.29 GiB)** |
| 128K | 2560.0 MiB | 80.0 MiB | 2640.0 MiB | 5160.0 MiB |
| 1M | 20480.0 MiB | 640.0 MiB | **21120.0 MiB (20.6 GiB)** | 41280.0 MiB |

**每 token 20 KiB（bf16）/ 10 KiB（int8）。**
1M 上下文需 20.6 GiB —— 这解释了官方为何在 H100/B300 上用 `--kv-cache-dtype nvfp4`。

**int8 KV 仍然必要**：32K 2 slots 从 1320 → 660 MiB。

### 仍然有效的部分（性能分析，非容量）

`budget // group_size = 512` 组、展开 ≤2051 token ——
这是**索引器打分矩阵**的形状：`4 heads × T × (ctx/4)`。ctx=32K → `4×T×8192`。
短上下文（<8K）时索引器是纯开销。**这部分结论不变。**

## 4. MoE —— 与计划一致，但有权重布局差异

```python
class Qwen4MoeTextExperts:
    gate_up_proj = Parameter(num_experts, 2*intermediate, hidden)   # (256, 1024, 2048) 合并！
    down_proj    = Parameter(num_experts, hidden, intermediate)     # (256, 2048, 512)
```

**参考实现把 gate 和 up 合并成一个 3D 张量 `gate_up_proj`。**
但 checkpoint 里它们是**分开的** `experts.N.gate_proj` / `experts.N.up_proj`（各 (512,2048)）。
→ **转换时必须 concat**，且顺序是 `[gate; up]`（源码 `chunk(2, dim=-1)` 取前一半为 gate）。

路由器：
```python
router_probs = softmax(router_logits.float(), dim=-1)
top_value, top_idx = topk(probs, 8)
if norm_topk_prob: top_value /= top_value.sum(-1, keepdim=True)
```

⚠️ **`norm_topk_prob` 在 config.json 里不存在**（我用 grep 确认过 text_config 的键列表）。需按默认值处理 —— `configuration_qwen4_moe.py` 的默认待查。

共享专家：
```python
shared_expert = MLP(intermediate=512)
shared_expert_gate = Linear(2048, 1)
```

---

## 5. GDN —— 与计划一致

```python
num_v_heads = 32, num_k_heads = 16, head_k_dim = 128, head_v_dim = 128
key_dim = 16*128 = 2048, value_dim = 32*128 = 4096
conv_dim = key_dim*2 + value_dim = 2048*2 + 4096 = 8192   ✅ 实测 in_proj_qkv (8192,2048)
conv1d: groups=8192, kernel=4, padding=3
norm = RMSNormGated(head_v_dim=128, activation=output_gate_type="sigmoid")
out_proj = Linear(value_dim=4096, hidden=2048)            ✅ 实测 (2048,4096)
dt_bias = ones(32), A_log = log(uniform(0.01, 16)) (32)
```

**out_proj 的 K 维是 4096（V 侧）**，与 D-017 一致。

---

## 5.5 离线复现验证（全部通过）

### 5.5.1 `layer_multipliers` 位精确复现

```python
_MASK64        = (1<<64)-1
_SPLITMIX_GAMMA= 0x9E3779B97F4A7C15
_SPLITMIX_M1   = 0xBF58476D1CE4E5B9
_SPLITMIX_M2   = 0x94D049BB133111EB
_PRIME_1       = 10007

def splitmix64(v):
    v=(v+SPLITMIX_GAMMA)&MASK64
    v=((v^(v>>30))*SPLITMIX_M1)&MASK64
    v=((v^(v>>27))*SPLITMIX_M2)&MASK64
    return (v^(v>>31))&MASK64

def build(unigram_vocab, ngram_size, ple_layer_index, seed=1234):   # config.seed 默认 1234
    max_long=(1<<63)-1
    half=max(1, (max_long//max(unigram_vocab,1))//2)
    base=seed+PRIME_1*ple_layer_index
    return [2*(splitmix64((base+SPLITMIX_GAMMA*(i+1))&MASK64)%half)+1 for i in range(ngram_size)]
```

**验证：`build(248320, 3, 0, 1234)` 输出**
```
[23703573157769, 20109073645365, 8052911324071]
```
**与 checkpoint 中的 `layer_multipliers` 逐位一致。** ✅

### 5.5.2 词表大小与填充

```python
_find_nth_prime_after(9_999_999, global_head_idx+1)
```
- 16 个 head 的词表大小全部可从 `_find_nth_prime_after` 复现
- `total = 160,003,086`
- `padded = ceil(160003086/512)*512 = 160,003,584`
- `160,003,584 × (2048/16) = 20.48B` ✅

### 5.5.3 配置默认值（config.json 未显式给出）

| 字段 | 默认值 | 来源 |
|---|---|---|
| `seed` | **1234** | `configuration_qwen4_moe.py:156` |
| `norm_topk_prob` | **True** | `configuration_qwen4_moe.py:164` |

**`norm_topk_prob=True` 意味着 8 个专家的 top-k 概率会被重新归一化到和 1。**
这在 MoE 路由实现里是必须复刻的步骤，否则数值不一致。

## 6. 修正汇总

| 编号 | 先前报告 | 官方源码 | 严重度 |
|---|---|---|---|
| **R-1** | `heads_per_ngram=8` 与 16 head 矛盾 | **`(ngram_size-1)*heads_per_ngram` = 2×8 = 16**，矛盾消除 | 已解决 |
| **R-2** | HC 是"4 条独立残差流" | **残差是单一 8192 张量，4 是分组数**；每层 2 次 HC，各 2 GEMM | 中 |
| **R-3** | HC "每层 4 次小 GEMM，共 160 次" | 仍是每层 4 次 GEMM（2 HC × 2），共 160 次 | ✅ 保持 |
| **R-4** | QSA KV ≈ 32K × 16 层 ≈ 1 GiB 量级 | **先前误报"封顶 50 MiB"已撤回；正确是 32K 单序列 660 MiB / 2 slots 1320 MiB** | 已更正 |
| **R-5** | PLE 输出 2048 维 | **输出 8192 维（注入 HC 的 4 路拼接）** | 中 |
| **R-6** | `ple_layer_ids: [2]` 索引基准 | **1-indexed**（源码 `ple_layer_ids.index(layer_idx+1)`）→ 第 3 层 | 已解决 |
| **R-7** | MoE gate/up 是分开的 | 参考实现用合并的 `gate_up_proj`，**转换需 concat `[gate; up]`** | 小 |
| **R-8** | 未记录 | `norm_topk_prob` **不在 config 中**，需查默认值 | 待确认 |

## 7. 结论

**`heads_per_ngram` 矛盾彻底解决**：`(ngram_size - 1) * heads_per_ngram` = 2 × 8 = 16，
对应 **bigram（2-gram）和 trigram（3-gram）各 8 个 head**。

**先前"KV 被封顶在 50 MiB"的结论是错的，已撤回。**
`indexer_budget` 是 attention 可见集合，cache 仍存全部上下文。
**32K 单序列 660 MiB，2 slots 1320 MiB（bf16）或 660 MiB（int8）。**
**W4/W5 仍然是容量上的硬性必需。** 官方 FP8 余 4.39 GiB，扣掉 KV + workspace 后余量已薄。

**但引入新的性能问题**：索引器打分矩阵是 `4 × T × (ctx/4)`，ctx=32K 时是 `4×T×8192`。
在短上下文时这是纯开销；在长上下文时它替代了 `T×ctx` 的 attention。**这个 O(T·L/4) 项必须计入 PERF 预算。**
