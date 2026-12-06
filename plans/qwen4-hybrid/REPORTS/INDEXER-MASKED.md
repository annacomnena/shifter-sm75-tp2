# Indexer masked 路径

状态：**PASS**（26 项 indexer 测试，全套 1239 passed）
依赖：INDEXER-KV-WIRING

## 1. 判定：kernel 已支持 masked，缺的只是 launch 层的 metadata

`write_indexer_kernel` 的签名是 **模板化的 `Metadata`**，且已经：
```cpp
const int tokens_available = metadata.valid_tokens(width);
const int keys_available   = (tokens_available + kIndexerCompress - 1) / kIndexerCompress;
```

**所以 masked 不是新 kernel，是换一个 metadata。** 我上一轮"显式拒绝 masked"
是过保守：kernel 本来就按 `valid_tokens` 推 key 数，缺的只是传 `BatchMetadata<true>`。

## 2. `counts` 就是 valid_columns

`kv_cache_append_prefix` 的签名：
```cpp
(k, v, positions, counts, table_rows, envelope, cache, execution)
```

| 参数 | 语义 |
|---|---|
| `counts` | **per-batch 有效 token 计数** ← 这就是 valid_columns |
| `table_rows` | 行选择器（哪个序列用哪一行页表）|
| `envelope.max_count` | 最大有效计数 |

**判定 masked 的判据**：
```cpp
if (envelope.min_count < envelope.max_count ||
    envelope.max_count < k.ne[2])
    → masked 路径
```

`max_count < width` 意味着有些位置是 padding —— 正是必须走 masked 的情形。

## 3. table stride 是推导的，不是假设的

```cpp
offsets.ne[0] / keys.ne[3]
```

**不是 `offsets.ne[0]`。** 页表有 `batch × stride` 个 record，stride 由 batch 数推出。
若假设 stride == row 数，多序列 packed batch 会全部读第 0 行（只在单序列时正确）。

并加校验：
```cpp
if (offsets.ne[0] % keys.ne[3] != 0) throw ... "not a multiple of the batch"
```

## 4. 两条路径都保持 keys-only

`indexer cache takes keys only` 的检查在分支**之前**，所以 masked 与 direct 都受约束。
测试用「截取 indexer 分支片段」的方式确认它在 `head_dim == 256` 判断之前。

## 5. 结果

| 项 | 值 |
|---|---|
| `test_indexer_kv.py` | **26 passed**（新增 3 项 masked 断言）|
| 全套 runtime | **1239 passed, 26 skipped, 0 failed** |
| 编译 | 通过 |
| 新增 Xid | **0** |

## 6. 遗留

| 项 | 说明 |
|---|---|
| **masked 路径无 GPU 数值验证** | 只有编译 + 源码契约断言 |
| `table_rows` 的 packed 语义 | 未测多序列各用不同表 |
| **read 侧未接** | score + top-k 已有 CPU reference，GPU kernel 未做 |
| cyclic cache 的 indexer | capacity 仍限 `{2048,4096}` |
