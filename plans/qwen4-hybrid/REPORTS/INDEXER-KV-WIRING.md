# Indexer KV 接线 — append dispatch 接入

状态：**PASS**（23 项测试，1203 全套通过）
依赖：INDEXER-KV（storage 层）

## 1. 判定：`launch_paged_write` 结构上服务不了 indexer

不是"忘了接线"，是**三条结构性理由**：

| 理由 | 证据 |
|---|---|
| 实例名全带 256 | `Copy96`/`Copy128`/`WarpRows256`/`Page8x256`/`BatchRows256` |
| `geometry_dispatch` 只接受 2 或 4 heads | `if (heads == 4) D256Geometry<4> else D256Geometry<2>` |
| `arguments()` 同时绑 K 和 V | 结构体有 `values`/`value_scales` |

indexer 是 **128 宽、1 head、无 V** —— 三条都不满足。

**所以不是放宽校验，而是加第二个入口。**

## 2. 新增 `indexer_write.cuh`

```cpp
launch_indexer_write(const Tensor& keys, const Tensor& positions,
                     PagedKVLayerView cache, bool masked, cudaStream_t stream)
```

| 契约 | 理由 |
|---|---|
| 无 `values` 参数 | indexer 没有 V |
| 独立符号 `launch_indexer_write` | 与 `launch_paged_write` 并列而非重载 |
| `masked` 路径**拒绝**而非静默 | 无 `valid_columns` 就写 key 会把 padding 当 token |
| grid = `1 + (width-1)/32` | 由 token 宽度推 key 数，而非假设 `ceil(width/4)` |

**grid 那条是关键**：kernel 内部从 `valid_tokens` 推 `keys_available`，
launch 若假设 `ceil(width/4)` 会忽略 masked 前缀下"有效 token 少于宽度"的情形。

## 3. append 两处校验放宽

```cpp
bool is_indexer_geometry(int kv_heads, int head_dim) {
    return kv_heads == kIndexerHeads(1) && head_dim == kIndexerHeadDim(128);
}
```

| 校验器 | 改动 |
|---|---|
| `validate_paged_cache` | head 检查加 `!indexer &&`；**indexer 有 V plane 直接报错** |
| `validate_cyclic_cache` | 同上，capacity 仍限 `{2048,4096}` |

**"有 V plane 直接报错"是有意设计**：若调用方把 attention cache 当 indexer 传进来，
静默忽略 V plane 会让后续 attention 读到未写的值。

## 4. dispatch 路由

```cpp
if (cache.num_kv_heads == kIndexerKVHeads && cache.head_dim == kIndexerHeadDim) {
    if (v.data || cache.v_pages.data())
        throw ... "indexer cache takes keys only";
    kv::launch_indexer_write(k, positions, single, false, stream);
    return;
}
```

**放在 `head_dim == 256` 判断之前** —— 否则 indexer 永远走不到。

## 5. ★ 一个只有数括号能发现的 bug

编译报错：
```
namespace "shifter_native::ops::detail::kv::shifter_native::ops::detail::kv"
has no member "PagedWriteInstance"
```

**这个报错看起来像 namespace 拼写错误，实际是 `indexer.cuh` 少了一个闭合括号。**

```
indexer.cuh:  '{' 8 个,  '}' 7 个
```

namespace 未闭合 → 把 `dispatch.cu` 的后续内容全部吞进 `detail::kv` →
于是 `kv::PagedWriteInstance` 解析成 `detail::kv::shifter_native::...`。

**为什么读 namespace 声明找不到**：开的那行完全正确（`namespace shifter_native::ops::detail::kv {`），
缺的是**末尾的闭合**。

已写成断言：
```python
assert source.count("{") == source.count("}")
```

## 6. 顺带纠正一个 `.h` / `.cuh` 问题

`indexer_write.h` 包含 device code（`indexer.cuh` 里有 `__shfl_xor_sync` 等），
被 host 编译单元包含会炸。改为 **`.cuh`** —— 与 MOE-03 记录的同一条教训
（`pcodec_probe` 是 `.cpp` 而非 `.cu`，因为 `channel_int.cuh` 是 device code）。

## 7. 结果

| 项 | 值 |
|---|---|
| `test_indexer_kv.py` | **23 passed**（新增 5 项接线断言）|
| 全套 runtime | **1203 passed, 26 skipped, 0 failed** |
| 编译 | 通过 |
| 新增 Xid | **0** |

## 8. 遗留

| 项 | 说明 |
|---|---|
| **masked 路径未实现** | 现为显式拒绝；需传 `valid_columns` 才算完整 |
| **read / attention 消费侧未接** | score + top-k 未做 |
| **真实 GPU 数值验证** | 未做（本轮只有编译 + 源码契约断言）|
| 组均值求和顺序 | 单线程逐 component，未与官方 `mean(dim=2)` 逐位对拍 |
| RoPE 应用时机 | kernel 存未旋转 key；与官方等价性未验证 |
| cyclic cache 的 indexer | capacity 仍限 `{2048,4096}`，长上下文不可用 |
