# Indexer KV Cache — 布局、D128 变换、组压缩

状态：**PASS**（存储层已建立 + 39 项测试）
依赖：MEM-02（判定 indexer 无通道）

## 1. ★ 修正一处 8 倍错误（波及 MEM-02 与 Q4-04）

从模型 forward（`modeling_qwen4_moe.py:1322-1388`）读出的两个事实：

```
① 只有 K，没有 V
   k = k.reshape(B,S,1,128).squeeze(2)     ← 没有对应 v
② 一个 key 对应 group_size=4 个 token
   k = k_layernorm(keys.mean(dim=2))      ← 组内均值才是存储内容
   k = cache.update_compressed_states(k, ...)
```

**我此前按 "1 head × 128 × 2(K,V) × 2 B × 10 层 = 5120 B/token" 计算 —— 高估 8 倍：**
```
2（多算 V）× 4（按 token 而非按 key）= 8
```

| 量 | 错误值 | 真实值 |
|---|---|---|
| 每 key | — | **2560 B** |
| 每 token | 5120 B | **640 B** |
| 占 attention 比 | 25% | **3.125%** |
| 32K / 2 slots indexer | 320 MiB | **40 MiB** |
| 32K / 2 slots 合计 | 1600 MiB | **1320 MiB** |

## 2. ★ D-020 是正确的，我的"更正"是错的

**Q4-04 报告曾写："此前记录 1320 MiB 未计 indexer，真实 1600 MiB"。**

递算：
```
attention 单层 32768 × 2kv × 256d × 2(K,V) × 2B = 64 MiB
        10 层                                  = 640 MiB
indexer  单层 (32768/4=8192) keys × 1h × 128d × 1(K) × 2B = 2 MiB
        10 层                                  =  20 MiB
单 slot 合计                                    = 660 MiB
2 slots                                         = 1320 MiB   ← D-020 记录值
```

**D-020 的 660 / 1320 精确正确。我把它"更正"成 1600 才是错的。**

已加 `check_against_d020()` 作为**自洽闸门**：
```python
total = state_per_token()["total"] * context * slots
if total != 1320 * MIB: raise PoolError(...)
```
未来任何改动破坏几何都会**立即失败**，而不是静默改变预算。

## 3. 布局层不需要新机制

`QuantizedRowLayout<CodeExtent, ScaleExtent, ...>` 已完全模板化 —— D 只是参数。
新增：
```cpp
inline constexpr int kIndexerHeadDim  = 128;
inline constexpr int kIndexerKVHeads  = 1;
inline constexpr int kIndexerCompress = 4;
using IndexerLayout = QuantizedRowLayout<kIndexerHeadDim, 1>;
```

**单 plane**（`1` 是 ScaleExtent），与 attention 的 `<256, 1>` 结构相同但宽度与语义不同。

## 4. ★ D128 变换不能从 D256 截取

**实测证实：**
```
H128 == H256[:128,:128]?  False
最大差                    0.0259
```

且归一化常数不同：
```
D256: 0x1p-4    = 1/16       = sqrt(1/256)
D128: sqrt(1/128) = 0.0883883 ≠ 幂次
      float32 精确值 = 0x1.6a09e6p-4
```

**若误用 `0x1p-4`，每个 key 被缩放 sqrt(2) = 1.4142 倍。**

注意 `0x1p-3.5f` **不是合法的 C 十六进制浮点字面量**（指数须为十进制整数），
编译器报 `extra text after expected end of number`。必须写成 `0x1.6a09e6p-4f`。

### 4.1 分解已验证

kernel 的分解是 **32 点（跨 lane）× 4 点（跨 register）** 张量积。
测试重现该分解并与 dense `H128 @ x` 比较：
```
np.allclose(got, expected, atol=1e-6)   ✓
```
**精确相等，证明 register 轴是 H4 而非截断的 H8。**

## 5. kernel 契约

```cpp
__global__ void write_indexer_kernel(
    const __nv_bfloat16* keys, const std::int32_t* positions, Metadata metadata,
    std::int8_t* cache_k, __half* scale_k, std::int32_t width)
```

| 契约 | 理由 |
|---|---|
| **无 `cache_v`/`scale_v` 参数** | indexer 没有 value 张量；签名即证据 |
| 组均值**在变换之前** | 模型是 mean → norm → RoPE |
| `key = blockIdx*8 + warp`，`first_token = key * 4` | 一 warp 一 key，不是一 token |
| `keys_available = ceil(tokens/4)` | 不完整组仍产出 1 个 key |
| 独立符号名 `write_indexer_kernel` | 与 `write_i8_vector_kernel` 区分 |

**为什么先均值再变换**：线性变换与均值**可交换**，所以单看这一步看不出差别。
**但 RMSNorm 不可交换** —— 测试用该性质证明顺序可观测：
```
mean→norm→H128   vs   H128→norm→mean
最大差 > 1e-3   ✓（若相等，测试就没区分两种顺序）
```

## 6. 存储层已建立，append 仍未接

| 层 | 状态 |
|---|---|
| `IndexerLayout` | **已建立** |
| `normalized_hadamard_d128_inplace` | **已建立** |
| `write_indexer_kernel` | **已建立** |
| `kv_cache/append` 的 dispatch | **未接**（两处 `num_kv_heads != kKVHeads(8)` 仍在）|

测试 `test_the_indexer_channel_now_exists_but_only_as_storage` 精确断言这个分界：
- layout 与 kernel **存在**
- append 的两处 head 校验**仍存在**（`count >= 2`）

## 7. 结果

| 项 | 值 |
|---|---|
| 新增测试 | **19**（`test_indexer_kv.py`）+ 更新 20 项 |
| 全套 runtime | **1198+ passed, 26 skipped** |
| 新增 Xid | **0** |
| 编译 | 通过 |

## 8. 遗留

| 项 | 说明 |
|---|---|
| **append dispatch 未接** | 两处 `kKVHeads=8` 需为 indexer 加分支 |
| **read/attention 未接** | indexer 的消费侧（score + top-k）未做 |
| 组均值的 GPU 求和顺序 | 现为单线程逐 component，未与官方 `mean(dim=2)` 逐位对拍 |
| RoPE 在何时应用 | kernel 存**未旋转**的 key，注释说由调用方旋转；**未验证**这与官方 `apply_rotary(k, cos_g[:,:,0])` 等价 |
| `compress_ratio` 非 4 的情况 | 硬编码 4，未参数化 |
| 真实 GPU 数值验证 | 未做（本轮只有 CPU 分解验证 + 编译）|
