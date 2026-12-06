# QSA Indexer 消费侧 — score + top-k

状态：**PASS**（33 项测试，全套 1236 passed）
依赖：INDEXER-KV-WIRING

## 1. ★ 最重要的修正：mask 的轴向

我一开始把 mask 当作**按 query 索引的向量** —— 错。

```
真实语义：mask 沿 token 轴，长度 = token 数 + 1（一个 prefix 元素）
          query 对应 mask 的最后 Q+1 个元素
```

`select_compression_indices` 的第一步就是：
```python
counts = attention_mask[:, -(scores.shape[-2] + 1):]   # Q+1，不是整个向量
```

**把整个向量当 query 会让"7 个 token"看起来像"7 个 query"，每个选择都错位。**

docstring 例子验算：
```
mask = [0,0,1,2,2,3,4,5]   长度 8 = 7 token + prefix
counts = mask[-2:] = [4,5]   1 个 query
query_counts = [5]
complete_groups = 5//2 = 2   → 2 个完整组 [AB, CD]
candidates = arange(4) < 2   → 只前 2 组可选
scores = [-1,5,3,-2] mask 后 = [-1, 5, -inf, -inf] → 选组 1
展开 = [4,5] + tail [6] = [4,5,6]   ← 官方输出
```

**我的实现现在 `[4,5,6]` 精确复现。**

## 2. 六项非直觉语义全部落实

| # | 语义 | 断言方式 |
|---|---|---|
| 1 | `relu(q@k^T).sum(heads)/sqrt(128)` | sum≠mean（差 4 倍）；`scores.sum() != 1`（非 softmax）|
| 2 | 只有完整组是候选 | `complete_groups` + `candidate_groups` |
| 3 | `budget//group_size` | 2048→512 |
| 4 | tail 在预算外 → 2051 | `visible_tokens() == 2051` |
| 5 | rank→KV 靠 searchsorted | 与官方公式逐项相等 |
| 6 | 不完整组是 tail 不是候选 | `tail_ranks` 三条断言 |

## 3. ★ 我又错了两次：packed 前缀的行为

**第一版**：断言"packed 前缀让所有索引偏移前缀长度" —— 错。
**第二版**：断言"packed 与 plain 结果相同" —— 也错。

**真实行为：取决于 rank 是否落在洞内。**

```
plain  = [0,3,6,9,12]
packed = [-3,0,3,6,9,12]     ← 前缀 -3 是预留容量

rank 3 -> plain [1],  packed [-1]     ← 落在洞内，无效
rank 6 -> packed [0]                  ← 越过前缀，有效
```

前缀是**容量预留**，rank 在 `[0, |prefix|)` 内的选择会得到负索引（缺失标记）。

已写成三条独立断言，不再用"偏移量"这种单一说法。

## 4. 对拍结果

| 形状 | 轮数 | 结果 |
|---|---|---|
| gs=2,budget=2 | 30 | 全等 |
| gs=2,budget=4 | 30 | 全等 |
| gs=4,budget=4 | 30 | 全等 |
| gs=4,budget=8 | 30 | 全等 |

**120/120 随机 score 向量与官方逐项相等。**

另有 docstring 例子 + tail 关闭路径 + packed 场景。

## 5. 关键实现细节

**`query_counts` 的 zeroing**：
```python
counts = mask[-(queries+1):]
np.where(np.diff(counts) == 0, 0, counts[1:])
```
**pad 位置（增量为 0）必须计 0**，否则继承前一计数、看起来能看到它看不到的 token。

**`sequence_starts` 的 cummax**：
```python
np.maximum.accumulate(np.where(increments > 1, counts - 1, 0))
```
**去 cummax 会让每个 query 只看自己的跳变**，边界之后的 query 回落 0 从而读到前一个文档的组。
测试用"无 cummax 的结果不同"作为反向对照。

**tail 最多 `group_size-1` 个**：组的第 0 槽已经是它的完整前驱，包含它会重复一个 attention 已可见的位置。

## 6. 结果

| 项 | 值 |
|---|---|
| `test_qsa_consumer.py` | **33 passed** |
| 全套 runtime | **1236 passed, 26 skipped, 0 failed** |
| 与官方对拍 | **120/120 + 3 特例** |
| 新增 Xid | **0** |

## 7. 遗留

| 项 | 说明 |
|---|---|
| **无 CUDA kernel** | 本轮是 CPU reference；GPU 侧 top-k/searchsorted 未实现 |
| **与 indexer cache 未串联** | 现在 score 用的是独立生成的 keys，未从 cache 读 |
| **`score` 的 dtype** | 官方 `.float()` 升精度后求和；我全程 float64 |
| **多次查询批处理** | `select` 只处理末 query；向量化未做 |
| **真实 2048 budget** | 只用小 budget 对拍（2048 会需要 512 组）|
| **packed 多文档** | 只验证单跳变；多文档长序列未测 |
