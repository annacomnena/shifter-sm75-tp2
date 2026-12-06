# PLE-01 — 官方 N-gram hash 与行布局 reference

状态：**PASS**
依赖：Q4-00（已完成）
产物：
- `tools/qwen4_ngram_ref.py` —— 独立 CPU 实现（仅标准库，无 torch/transformers 依赖）
- `tools/qwen4_ngram_diff_test.py` —— 对官方实现的差分测试（23 项）
- `plans/qwen4-hybrid/ARTIFACTS/ple01_golden.json` —— 5 个 golden case，22,890 B

## 1. 目标与验收标准

计划 §10 PLE-01 要求："hash IDs、边界、table offsets、scale fixture"。

**验收标准（本报告采用）**：

| 项 | 标准 |
|---|---|
| 与官方实现一致 | transformers 5.26.0 `Qwen4MoeTextNGramEmbedding` 逐 id 相等 |
| 独立性 | 参考实现不得 import transformers/torch（CUDA kernel 要能对齐它） |
| 覆盖边界 | EOS 截断、单 token、packed 序列、跨 chunk 连续、真实 128 shard 几何 |
| 真实权重 | 用 checkpoint 里的 `layer_multipliers` / offsets / sizes 直接比对 |

## 2. 三条规则的源码溯源

全部来自 `transformers/models/qwen4_moe/modeling_qwen4_moe.py`。

### 2.1 head 数

```python
# :806
self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
```
`ngram_size=3` → `2 × 8 = 16`。**这解决了 Q4-00 的 `heads_per_ngram=8` vs 16 head 矛盾（D-018）。**

### 2.2 词表大小与偏移

```python
# :818-825
for head_idx in range(self.ngram_heads):
    global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
    size = _find_nth_prime_after(self.ngram_vocab_size_base - 1, global_head_idx + 1)
    offsets.append(total_vocab_size)
    total_vocab_size += size
```
第 n 个 ≥ 10,000,000 的质数。`total = 160,003,086`。

### 2.3 分片（★ 一个容易算错的地方）

```python
# :829-830
padded_vocab_size = math.ceil(self.total_vocab_size / ngram_vocab_divisor) * ngram_vocab_divisor
self.ngram_embedding = nn.Embedding(padded_vocab_size, head_dim_per_ngram)
```
`ceil(160003086/512)*512 = 160,003,584`。

**分片切的是 padded 表，不是原始 total。**
第一次实现用了 `ceil(total/128) = 1,250,025`，与实测的 **1,250,028** 差 3 行。
正确是 `padded / 128 = 1,250,028`，`128 × 1,250,028 = 160,003,584` ✅

### 2.4 索引 hash

```python
# :899-907
for ngram in range(2, ngram_size + 1):
    start_idx = (ngram - 2) * self.heads_per_ngram
    end_idx   = start_idx + self.heads_per_ngram
    mixed_ids = shifted_tokens[0] * self.layer_multipliers[0]
    for position in range(1, ngram):
        mixed_ids = XOR(mixed_ids, shifted_tokens[position] * self.layer_multipliers[position])
    ngram_ids = remainder(mixed_ids, head_vocab_sizes) + head_offsets
```
**XOR-multiply 哈希**，每阶 n-gram 有 8 个 head（同一 mixed 值取模到 8 个不同词表）。

### 2.5 `layer_multipliers`（splitmix64）

```python
# :764-776
def _build_layer_multipliers(unigram_vocab_size, ngram_size, ple_layer_index, seed):
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index          # _PRIME_1 = 10007
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
```

**位精确复现验证：**

```
build(248320, 3, ple_layer_index=0, seed=1234)
= [23703573157769, 20109073645365, 8052911324071]
checkpoint 实测
= [23703573157769, 20109073645365, 8052911324071]     ✅ 逐位一致
```

`seed` 默认 **1234**（`configuration_qwen4_moe.py:156`，config.json 未显式给出）。

### 2.6 token 历史与位移（★ 第二个容易错的地方）

```python
# :856-880 —— 先拼前缀
previous_context = eos × context_len           # 无 cache 时
token_history    = cat([previous_context, input_ids])
# :885-888 —— packed 序列的边界对齐
is_start = F.pad(seq_idx[:,1:] != seq_idx[:,:-1], (seq_len - seq_idx.shape[1] + 1, 0))
```

**两个关键点**（我的第一版都错了，靠差分测试抓到）：

1. **`token_history` 带 `context_len = ngram_size - 1` 的前缀。** 无 cache 时是 2 个 EOS。
   若不补前缀，第 0、1 个位置的 bigram/trigram 会错。
2. **`seq_idx` 只覆盖新 token，前缀属于第一段。** `F.pad(..., (seq_len - len(seq_idx) + 1, 0))`
   在 `seq_idx[0]` 之前插 1 个 0，再向左补 `seq_len - len(seq_idx)` 个 0 —— 即
   **"第一个新 token 前是边界，前缀全部属于开头那段"**。

### 2.7 位移语义

```python
# :890-897
position_in_segment = positions - segment_start
valid = (position_in_segment >= shift) & (source_positions >= 0)
return where(valid, shifted, eos)
```

**n-gram 上下文既被 EOS 截断，也被 packed 段边界截断。** 越界位置填 EOS。

## 3. 差分测试结果（23/23 PASS）

```
[1] layer_multipliers
  PASS  ple_layer_index=0 / 1 / 2
  PASS  real-model multipliers vs checkpoint
[2] head vocab sizes and offsets
  PASS  ngram_heads / vocab_sizes / offsets / total_rows / padded_rows / head_dim
[3] n-gram ids, plain sequence
  PASS  plain / with-eos / single-token  (3×2 项)
[4] n-gram ids under token packing
  PASS  packed two seqs  (2 项)
[6] chunked continuity vs single shot
  PASS  split at 2 / 4 / 6
[5] real 128-shard geometry
  PASS  total/padded/rows_per_shard/shards×rows= padded/pad_tail=498
  PASS  last real row → shard 127, last padded row → shard 127
=== all checks passed ===
```

### 3.1 差分测试抓到的两个真实 bug

这两个 bug 都不是靠读代码发现的，是差分测试逼出来的：

| # | bug | 表现 | 根因 |
|---|---|---|---|
| B1 | `rows_per_shard` 用 `ceil(total/128)` = 1,250,025 | 与实测 1,250,028 差 3 行 | 分片切 **padded** 表，不是 total |
| B2 | packed 序列 id 全错（pos≥2） | `1,148,...` vs 期望 `1,148,...` 但 pos2 起偏离 | 缺 `token_history` 的 `context_len` 前缀；`seq_idx` 未按 `F.pad` 语义对齐 |

**B2 的教训**：`seq_idx` 长度 = 新 token 数，而 `token_history` 长度 = 新 token 数 + 2。
直接用 `seq_idx[i] != seq_idx[i-1]` 会整体错位两格。

## 4. 真实 checkpoint 验证

用 checkpoint 里的 `layer_multipliers` / `ngram_heads_offsets` / `ngram_heads_vocab_sizes` 直接生成行号：

| 检查 | 结果 |
|---|---|
| `layer_multipliers` 与复现一致 | ✅ 逐位 |
| `vocab_sizes` 全部 16 项一致 | ✅ |
| `offsets` 全部 16 项一致 | ✅ |
| 生成的行号全部落在 `[offset, offset+size)` | ✅ 越界 0 |
| 最大 id < `padded_rows` | ✅ `158,982,637 < 160,003,584` |
| shard 可寻址 | ✅ 6 个 token × 16 head 涉及 70 个 shard，字节偏移可算 |

## 5. 对后续任务的关键结论

### 5.1 PLE-02（CPU 一份表、mmap + 同步 Gather）

**行 → 字节偏移公式已确定：**
```
shard        = row / 1,250,028
row_in_shard = row % 1,250,028
byte_offset  = row_in_shard * 128        # FP8 E4M3, head_dim=128
file         = ple_embedding.shard_{shard}.weight
```
**每条目 128 字节**，128 个 shard 文件，共 19.11 GiB。
mmap 后一次随机读 128 字节即得一条 embedding —— **无需解压、无需转置**。

### 5.2 scale 是 per-tensor 单值

```
ngram_embedding.weight_scale  shape=(1,) BF16 = 0.95703125
```
**不是 per-block、不是 per-row。** 反量化只需 `value * 0.95703125`。
这比 routed experts 的 128×128 block scale 简单得多（见 D-015）。

### 5.3 一个 token 需要 16 次随机读

每个 token 产出 16 个 id → 16 次 128 字节的随机读，合计 2048 B/token。
**这是 PLE 的 I/O 成本下界**：per token 2 KiB 随机读。
PLE-02/03 的预算要按这个算：8K chunk = 16 MiB 随机读（若全 miss）。

### 5.4 缓存友好性

16 个 head 的行号**分布在 70/128 个 shard**（6 token 样本），说明访问高度分散。
**LRU 缓存的实际命中率需要实测**（PLE-03 的 cache 对照实验正是为此设计）。

### 5.5 跨 chunk 连续性已验证

`chunked at 2/4/6 matches single shot` 全部 PASS。
即：**只需保存最后 `ngram_size-1 = 2` 个 token**，就能跨 chunk 无缝续算。
这与 Q4-02 的 "per-sequence history / cross-chunk / prefix 恢复" 直接对应。

## 6. 遗留与风险

| 项 | 状态 |
|---|---|
| `cached_context` 在真实 cache 下的行为 | 参考实现用 `cache.get_conv_state(layer_idx, state_idx=2)`，我按"最后 2 个 token"实现并已验证等价；**但 decode 路径（`update_conv_state`）未与官方差分**，属 PLE-02 范围 |
| 多序列 batch 的 `seq_idx` | 已覆盖 2 段 packed；**未覆盖 >2 段或非连续 seq_idx** |
| 哈希碰撞的实际影响 | 10M 词表 / 248K unigram，碰撞率低但**未量化**；PLE-02 可用真实权重抽查 |
| FP8 解码的数值路径 | 本报告只验证 **行号**（整数），**未涉及 E4M3 解码**；属 PLE-02 |

## 7. 结论

**PLE-01 PASS。** 索引规则从"官方源码描述"升级为"独立实现 + 23 项差分验证 + 真实权重交叉核对"。

三个此前只能假设的量现在是确定的：
1. `layer_multipliers` 位精确可复现（splitmix64, seed 1234）
2. shard 切分基于 **padded 表**（1,250,028 行/shard）
3. 跨 chunk 只需携带 **2 个 token** 的历史

差分测试抓到了 2 个真实 bug（B1 shard 除数、B2 packed 前缀对齐），**这两个 bug 都会导致静默数值错误**，是本任务最大的产出。
