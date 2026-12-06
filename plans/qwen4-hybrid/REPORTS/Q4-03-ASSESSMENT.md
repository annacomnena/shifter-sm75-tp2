# Q4-03 判定：QSA indexer 是从零实现，工作量最大的单项

状态：**判定完成，进入实现**
依赖：Q4-00 ✅、Q4-01 ✅

## 1. 判定依据：仓库内零 indexer 符号

```bash
grep -rn "indexer|topk_indices|selection_mask|index_budget" \
  components/shifter-runtime/src/
# (无输出)
```

`softmax_attention/` 有 `dense/`、`relative/`、`sliding_window/`，
**没有 indexer、没有压缩分组、没有稀疏 mask**。

**判定：真正从零，无可复用路径。**

这与 MOE-01 当初"从零实现→验证既有"的降级判定相反 —— 那次有
`groupwise_int/` 1343 行，这次是零。

## 2. QSA 是 Qwen4 第三个全新结构块

| 结构 | 状态 | 抓到的"自洽但错" |
|---|---|---|
| Hyper-Connection | Q4-01 ✅ | `(1+w)` 误为 `w`（rel_fro 1.000） |
| PLE n-gram 注入 | Q4-02 ✅ | XOR 混合误为线性拼接（一测溢出） |
| **QSA indexer** | **未做** | （预期同类风险） |

前两个的教训一致：**读代码无法验证，必须差分**。

## 3. 真实配置与几何

```
indexer_n_heads      = 4
indexer_kv_heads     = 1
indexer_head_dim     = 128
indexer_budget       = 2048       ← 注意：可见 token 预算，不是 KV 长度
indexer_compress_ratio = 4
full_attention 层     = 10 (每 4 层一次)
```

`index_qk_proj(hidden=2048) -> (4+1)*128 = 640`
`q_layernorm / k_layernorm: RMSNorm(128, eps=1e-6)` —— **非分组**

## 4. 六个非直觉点（已从源码确认）

### 4.1 分数是对**压缩组**求的，不是对 token

```python
scores = matmul(q, k.transpose)         # q: [B,4,S,128], k: [B,S/4,128]
scores = scores.relu().sum(dim=-2) / sqrt(128)
```

- `relu()` **不是 softmax** —— QSA 用 ReLU 累加打分，这是刻意的稀疏化
- `sum(dim=-2)` 是对 **4 个 index head 求和**，不是求均值
- 除以 `sqrt(index_head_dim=128)`，不是 `sqrt(head_dim=256)`

### 4.2 K 是**组内均值 + 组起点 RoPE**

```python
k = k_layernorm(keys.mean(dim=2))              # 组内 4 个 token 求均值
k = apply_rotary(k, cos_groups[:,:,0], sin_groups[:,:,0])   # 只用组内第 0 个位置
```

**"组起点 M-RoPE"** 是关键：压缩后的 K 用组内**第一个** token 的位置，
不是均值位置、不是最后一个。`cos.expand(...)` 保留跨越 decode 步的组起点。

### 4.3 Q 用 RoPE，K 的 RoPE 在压缩后施加

顺序敏感：`q` 先 RoPE 再打分；`k` 先均值 → LayerNorm → 再 RoPE。
把 k 的 RoPE 放在均值之前会得到不同数值。

### 4.4 `budget` 计 **token**，但 top-k 在**组**上选

```python
group_budget = budget // group_size     # 2048 // 4 = 512 组
groups = select_topk_indices(scores, group_budget)
```

`budget=2048` token → **512 组**。这是 D-020 更正的关键：
**`indexer_budget` 是 attention 可见集合，不是 cache 长度**。

### 4.5 tail 在预算**之外**

```python
if include_tail:
    tail = complete_groups * group_size + offsets[:-1]
    indices = cat((indices, tail[masked_fill(tail >= query_counts, -1)]))
```

**最多额外 `group_size-1 = 3` 个 token** 超出 2048 预算。
所以实际可见集合是 `2048 + 3 = 2051`，不是 2048。

### 4.6 索引是 `searchsorted(mask, ranks) - 1 + mask[0,0]`

```python
torch.searchsorted(attention_mask, indices.flatten(1), right=True, out_int32=True) - 1
+ attention_mask[0, 0]     # packed mask 的负前缀，静态 mask 为 0
```

**valid-token rank → 物理 KV index** 的转换依赖 mask 的累加计数，
负前缀是 packed 序列的容量预留。`right=True` 与 `-1` 的组合是关键。

## 5. 三个 helper 的复杂度

| helper | 行数 | 关键操作 |
|---|---|---|
| `prepare_compression_groups` | 66 | `scatter_add_` 到窗口、跨 decode 步的 tail 保留 |
| `select_compression_indices` | 58 | top-k、组→token 展开、`searchsorted` 转 KV 索引 |
| `build_attention_mask_from_topk` | ~45 | 布尔 mask 或 SDPA/Eager 的 `-inf` mask |

`scatter_add_` 的部分是**真正的难点**：它按 `slots = counts - 1 - past_groups*group_size`
把新 token 累加进组窗口，并保留 `tail` 跨步。

## 6. 工作量与风险

| 项 | 判定 |
|---|---|
| 从零实现 | **是**（无既有 kernel 可验证） |
| 参考实现（CPU） | 可做，用官方 helper 直接驱动 |
| CUDA kernel | 需新建 `qsa/indexer` 目录 |
| 最大风险 | **shared memory 65536 B 零余量**（已导致 15 个 int8 KV 测试失败） |
| 次大风险 | 组边界跨 decode 步的 tail 状态（与 PLE conv 的九列历史同类） |

## 7. 分步计划

1. **CPU reference**：驱动官方 `prepare_compression_groups` +
   `select_compression_indices` + `build_selection_mask`，产出 golden fixture
2. **几何与契约测试**：4 head / 1 kv / 128 dim / budget 2048 / ratio 4 /
   tail 3 个额外 token / 组起点 RoPE
3. **H8/KV1 确认**：QSA 主 attention 是 `H8`（8 head 一组）与 `KV1`（1 个 KV 头），
   与 indexer 的 `4 heads / 1 kv` **不是同一组数字**，不能混淆
4. **稀疏 mask 对拍**：布尔 mask 与 `-inf` mask 必须等价
5. **跨 decode 步的 tail 连续性**：与 Q4-02 同法（逐 token 位精确）

## 8. 与 D-020 的关系

D-020 已撤回"QSA KV 封顶 32K"的结论，并确认：
- `indexer_budget` 是**可见集合**不是 cache 长度
- 32K = 660 MiB（2 slots 1320 MiB）

**Q4-03 必须保持这条更正**：不要把 budget 当 cache 容量。

## 9. 结论

**Q4-03 判定：从零实现，工作量是本轮最大的单项。**

但这不改变"先做它"的排序结论：
- 它解锁 8 项（含 Q4-04 与整个 M3 收尾）
- 它是 Qwen4 最后一个未验证的新结构
- 前两个新结构（HC、PLE）都是本项目的最大 bug 来源，
  **说明这类结构必须用差分验证，而这正是 Q4-03 要做的事**
