# MEM-02 — 弹性 KV/Indexer Pool

状态：**PASS**
依赖：Q4-03 ✅
验收（计划 §606）：**多请求准入、release/prefix/rollback**

## 1. 判定：已有 attention cache，缺 indexer，pool 为新

**先判定后实现**（纪律要求）：

### 1.1 attention KV —— **已有且覆盖 Qwen4**

```cpp
kv_cache_append.cpp:200
const bool full_geometry = k.ne[0] == kFullHeadDim && (k.ne[1] == 2 || k.ne[1] == 4);
```

`kFullHeadDim = 256`，`ne[1] ∈ {2,4}` → **Qwen4 的 2 heads × 256 dim 走 full 路径**，
而不是 8 heads × 128 的 paged 路径。

### 1.2 indexer KV —— **完全不被支持**

两处硬编码都拒它：

| 验证器 | 要求 | indexer (1 head, 128) |
|---|---|---|
| `validate_paged_cache:124` | `num_kv_heads == kKVHeads(8)` | **✗** |
| `validate_cyclic_cache:143` | `num_kv_heads == kKVHeads(8)` 且 `capacity ∈ {2048, 4096}` | **✗** |

**`kv_cache/` 目录下 `grep indexer` 零命中** —— 没有任何 indexer 通道。

### 1.3 结论

**"已有 attention、缺 indexer、pool 为新"** —— 不是从零，也不是"已有但缺验证"。

## 2. ★ 25% 过准入（核心数字）

```
attention = 2 heads × 256 dim × 2(K,V) × 2 B × 10 层 = 20480 B/token
indexer   = 1 head  × 128 dim × 2(K,V) × 2 B × 10 层 =  5120 B/token
                                                 合计 25600 B/token
```

**indexer 恰是 attention 的 25.00%**。

19 GiB pool、32K、2 slots：

| 计费方式 | 可准入请求数 |
|---|---|
| **双 cache 计入（正确）** | **12** |
| 只算 attention（错） | **15** |
| 比值 | **1.25** |

**多准入 3 个请求，全部会在分配时失败** —— 失败点在分配而非准入，正是该防的。

## 3. 容量自洽（与 Q4-04 交叉验证）

| 项 | MEM-02 | Q4-04 | 一致 |
|---|---|---|---|
| attention 32K | 640 MiB | 640 MiB | ✓ |
| indexer 32K | 160 MiB | 160 MiB | ✓ |
| 合计 32K | 800 MiB | 800 MiB | ✓ |
| 合计 32K × 2 slots | **1600 MiB** | **1600 MiB** | ✓ |

**两轮独立计算得同一结果**，且 Q4-04 报告的 1600 MiB 与此处逐字节吻合。

## 4. 四项验收

### 4.1 多请求准入

- 双 cache 计费 → 19 GiB / 32K / 2slots = **12**
- 拒绝项带 `shortfall` 字段（差多少字节）
- **reserve 先减**：`usable = capacity - reserve`，reserve 超过容量则拒绝
- 混合 context 长度：长请求被拒后短请求仍可入

### 4.2 release

- **20 轮 churn** 后 `free_pages == 16`，**零泄漏**
- 未知请求 release → 报错
- 同 id 二次准入 → 报错

### 4.3 prefix sharing（引用计数）

```
请求 1: pages [0,1]
请求 2: pages [0,2]  share=[0]  → page0 refs = 2
release(1) → recycled 1，page0 refs = 1  ← 幸存者仍持有
release(2) → recycled 2，全空
```

- 共享无人持有的 page → 报错
- 共享越界 page → 报错
- **全量共享不新增页**：`held_pages` 保持 2

**这是最关键的一项**：普通 free 会把幸存请求的 key 清成"合理但错"的 attention，**不崩溃**。

### 4.4 rollback

`snapshot()` 存 **`refs` + `owner` + `high_water` + 请求→页映射** 四件，不是只存计数。

测试：
```
快照 → 准入请求2 → 释放2 → 释放1 → 恢复到全空
restore → 请求1 的页仍是 [0,1]，held=2，free=6
```
再准入请求3 → **`[2,3]`**（与快照后新准入拿到的页完全相同）。

**只恢复计数会留下已释放的页仍标记占用**，下次分配取到邻居仍在读的页 —— 静默损坏。

## 5. 守恒检查

`check_conservation()` 两条：
- `refs > 0` 必须 `owner >= 0`
- `refs == 0` 必须 `owner < 0`

在**混合负载**（准入 + 共享 + 快照/恢复 + 释放交错）后仍守恒。

## 6. 结论

**MEM-02 PASS**，四项验收全过：

| 验收项 | 证据 |
|---|---|
| 多请求准入 | 12 正确 vs 15 过准入（25% = indexer 份额）|
| release | 20 轮 churn 零泄漏 |
| prefix | 引用计数，幸存者保留共享页 |
| rollback | 恢复完整映射，新分配取到相同页 |

**判定结论**：attention 已有，indexer 缺，pool 为新。

## 7. 遗留

| 项 | 说明 |
|---|---|
| **indexer cache 的 CUDA 实现** | 需新 kernel；`kKVHeads=8` 两处硬编码都必须放宽或加分支 |
| cyclic cache capacity 注册表 | 硬编码 `{2048, 4096}`，长上下文需扩展 |
| pool 未接真实 allocator | 本轮是页级模型，未接 `paged_kv_storage` |
| multi-rank 的 pool 划分 | 未做（TP2 两卡各自的 pool 是否独立）|
| eviction 策略 | 未做（只做准入/释放，无 LRU）|
| MTP 层的 KV | 未建模 |
