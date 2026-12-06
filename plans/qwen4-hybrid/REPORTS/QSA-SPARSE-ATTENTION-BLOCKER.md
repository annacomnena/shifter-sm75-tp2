# QSA 稀疏 attention —— 与现有 attention 的结构性差距

状态：**BLOCKER 量化**（不实现，只测量）
依赖：QSA-CONSUMER-CUDA、INDEXER-KV-WIRING

## 1. 判定：现有 attention 服务不了稀疏选择集

`grouped_mma.cuh:98-102`：

```cpp
int valid_tokens = tile_tokens;
if constexpr (Masked) {
    const int remaining = valid_columns[batch] - column_begin;
    valid_tokens        = remaining <= 0 ? 0 : min(remaining, tile_tokens);
}
std::int64_t column_base = column_begin;
```

**"可见" = 从 0 开始的一段连续前缀。** `column_begin` 单调推进，
`column_base` 直接用 `column_begin`，**==一次 table 索引复用**。

QSA 需要的是：
```
visible[t] = expand(selected_groups)[0..2047] ++ tail     ← 稀疏、非单调
```

**这不是"放宽校验"能解决的** —— 是**寻址模型不同**：

| | 现有 | QSA |
|---|---|---|
| 位置来源 | `column_begin + i` | `selection[r]` |
| 页查找 | 一次（`table[batch, page]` 复用）| **每个 r 一次** |
| 顺序 | 单调 | 按分数排序，双向 |
| 迭代 | `for c in 0..valid` | `for r in 0..2051` |

## 2. 稀疏的收益与代价

32K 上下文：

```
连续: 扫描 32768 个 key —— 全读
QSA : 扫描 2051 个 key —— 6.3%
```

**收益 15.9× 的 key 读取量。**

**代价**：每个 r 需一次 `position → page` 查表。连续路径把 N 次查表
压成 1 次（页内偏移算），稀疏路径不能。2051 次查表 vs 1 次。

**净收益是否为正取决于**：查表延迟 vs 读 key 的带宽。按现有 KV 几何
（每 key 2560 B、INT8），读 2051 key ≈ 5.3 MiB，查表 ≈ 2051 × 4 B = 8 KiB
但**延迟主导**（每页一次间接访存）。

**未实测 —— 这是 QSA-01 本体要做的事。**

## 3. 三个必须先解决的问题

| 问题 | 现状 |
|---|---|
| **稀疏寻址的 attention kernel** | 不存在。`grouped_mma` 的 `column_base` 是标量，需改为 `selection` 指针 |
| **`selection` 的形状** | 现在 `indexer_topk_kernel` 输出 group 索引（2048 个组），attention 需 token 索引（2048×4 + tail = 8195）。中间的 `expand_groups` GPU 侧**未做** |
| **tail 的合并** | `tail_ranks` 在预算外，attention 的可见集是 `预算内 selected ++ tail`，两段来源不同 |

## 4. 已具条件（本任务前四项已清）

| 环节 | 状态 |
|---|---|
| 写 indexer cache | ✅ `write_indexer_kernel`（组均值、D128 变换、无 V）|
| masked 路径 | ✅ `BatchMetadata<true>` + `counts` |
| score | ✅ `indexer_score_kernel`（先点积再 ReLU）|
| top-k | ✅ `indexer_topk_kernel`（taken-set + 配对归约）|
| ranks → KV | ✅ `indexer_ranks_to_kv_kernel` |
| **expand_groups GPU** | ❌ 缺 |
| **sparse attention** | ❌ 缺 |

## 5. 为什么现在停在这里

拆分后：

```
QSA-01a  expand_groups GPU        —— 小，纯映射，无算法风险
QSA-01b  sparse attention kernel  —— 大，需改寻址模型 + 共享内存重算
QSA-01c  端到端数值验证            —— 需融合 kernel 才能跑（仍 BLOCKED）
```

**QSA-01b 是真正的工作量**：`grouped_mma.cuh` 的 `column_base` 是标量，
改成 `selection[r]` 后，每个 tile 的页查找从"一次"变成"每行一次"，
**共享内存布局要重算**（现有 QSA-01 修复已证明 `kArenaBytes = 4*KeyTile*256`
是硬约束）。

**先做 QSA-01a**，它无算法风险且是 b 的前置。

## 6. 实测数据

| 项 | 值 |
|---|---|
| 32K 连续 key 数 | 32768 |
| QSA 可见 key 数 | 2051（2048 预算 + 3 tail）|
| 比例 | **6.3%**（15.9× 少读）|
| 每 key 字节 | 2560 B |
| QSA 读入量 | 5.3 MiB |
| 查表次数 | 2051（vs 连续的 1）|
| indexer cache 32K/2slots | 40 MiB（已实测）|
| attention cache 32K/2slots | 1280 MiB（已实测）|
| 新增 Xid | **0** |
