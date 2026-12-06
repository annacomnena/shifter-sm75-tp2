# QSA-01a — expand_groups GPU + 稀疏 gather 等价性

状态：**PASS**（GPU 侧 6 项 + 等价性 7 项；全套 1265 passed）
依赖：QSA-CONSUMER-CUDA

## 1. 两个交付

### 1.1 `indexer_expand_groups_kernel`

组索引 → token rank 的纯映射。`budget` 固定宽度，不足填 `-1`。

**唯一陷阱：`-1 * 4 + offset = -4`** —— 算术看起来合理，但把缺失标记
变成 4 个真实位置，attention 会读没人选过的 key。**必须是分支而非修正**。

**不融入 top-k**：该 kernel 无归约、无顺序，没有需要 block 协商的东西，
独立 launch 一趟扫完。

### 1.2 `gather_visible` / `sparse_attention`（Python 侧等价性锚点）

`gather_visible(cache, indices)`：**稀疏 attention 唯一不同之处** ——
读 `cache[indices[r]]` 而非 `cache[column_begin + r]`。
**之后的点积、softmax、accumulate 全部不变。**

## 2. ★ 核心等价性证明（QSA-01b 的对拍锚点）

```
sparse_attention(q, cache, arange(16)) == dense_attention(q, cache)    rtol=1e-12
```

**这是"kernel 重写安全"的全部理由**：寻址变化是唯一差异，
所以稀疏路径的任何偏差**必然在 gather 而不在后续算术**。

**负对照**（防止测试无意义）：
```
sparse_attention(q, cache, [0,3,7,-1]) != dense    ✓ 子集必须不同
```

## 3. padding 不能吸权重

```
sparse(q, cache, [0,1,-1,-1]) == sparse(q, cache, [0,1])    rtol=1e-12
```

**实现要点**：padding 的 logits 必须是 `-inf` 而非 0。
若是 0，`exp(0-max)` 非零 → **padding 会分走权重**，结果"合理但错"。

## 4. 现有 attention 的改造面（精确到行，供 QSA-01b）

`grouped_mma.cuh`：

| 行 | 现状 | 稀疏需改为 |
|---|---|---|
| `:100-102` | `valid_tokens = valid_columns[batch] - column_begin` | 选择集长度 |
| `:105` | `column_base = column_begin`（标量，一次 table 索引复用）| 无 |
| `:166` | 写路径 `position = pos[token]` （**已是间接层**）| 不变 |
| `:328-355` | `issue_kv_tile(tile_k0, record_offset)`：`key = tile_k0 + key_l` | `key = selection[tile_k0 + key_l]` |
| `:371` | `record_offset = block_table[first_tile >> kPageShift]` **每 tile 一次** | **每行一次** |
| `:575-577` | `next_k0 = k0 + Bc`；仅跨页时刷新 | 每行刷新 |

**关键确认**：页查找**已经是 `block_table[position >> kPageShift]` 形式**
（`:166`、`:371`），所以间接层**已存在** —— 只是现有代码喂的是连续的
`tile_k0 + key_l`。稀疏化是**换输入的来源**，不是重写寻址。

**这是比 BLOCKER 报告更乐观的结论**：不需要重建寻址模型，
只需把 `key` 的来源从算术换成查表。共享内存几何不变
（`kArenaBytes = 4*KeyTile*256` 仍是约束，KeyTile 不变）。

## 5. 结果

| 项 | 值 |
|---|---|
| `test_indexer_cuda.py` | **19 passed**（GPU probe，含 expand 6 项）|
| `test_qsa_consumer.py` | **40 passed**（含等价性 7 项）|
| 全套 | **1265 passed, 26 skipped, 0 failed** |
| 等价性 | 全集 `rtol=1e-12`；负对照通过 |
| 真实宽度 | 2051 行的 gather 已验证 |
| 新增 Xid | **0** |

## 6. 遗留（QSA-01b 的输入）

| 项 | 说明 |
|---|---|
| **每行页查找的性能** | 2051 次 vs 1 次，未实测。**可能吃掉 15.9× 的收益** |
| `kPageShift` 粒度 | 若一页 16 token，2051 个稀疏位置 → 最多 2051 次跨页，而非 129 次 |
| tail 拼接 | 预算内 selected ++ tail 两段来源不同，宽度 2051 |
| 共享内存 | KeyTile 不变则 `kArenaBytes` 不变，但 `Bc` 的语义变了 |
| 端到端数值 | 仍需融合 kernel（BLOCKED）|
