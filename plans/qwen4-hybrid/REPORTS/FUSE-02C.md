# FUSE-02c — artifact 定义层（safetensors 名 → WeightId）

状态：**PASS（定义层）**（36 项测试，全套 1309 passed）
依赖：FUSE-02b

## 1. 本任务范围

补齐缺口链的第三层：

```
config.json text_config        ✅ FUSE-02b
   ↓
BlockWeights（safetensors 名）  ✅ 本任务
   ↓
BlockParameters                ✅ FUSE-02/03
   ↓
TextRun 层循环                  ❌ 唯一剩余
```

## 2. ★ `key_proj` 与 `value_proj` 的宽度不对称是块的本质

```cpp
out.key_proj   = b.parameter(p + "ple/key_proj",   {streams, ple.embed_dim}, ...);
out.value_proj = b.parameter(p + "ple/value_proj", {hidden,  ple.embed_dim}, ...);
```

`streams = hc_count * hidden = 8192`，`hidden = 2048`。

**这就是 PLE 能让 HC 直接消费的原因** —— 它自己写出四条流。
若两者都按 `hidden` 绑：宽度少四分之三，且 `norm_key` 的 `group_size`
无处对齐。

## 3. conv 是 kernel 不是矩阵

```cpp
out.conv_kernel = b.direct(p + "ple/conv1d", {streams, 1, ple.conv_kernel});
```

`groups == channels` → **无跨流混**。所以权重是 `[8192, 1, 4]`
而非 `[8192, 8192]`。**若按矩阵绑，参数量高 2048 倍**
（8192×8192 vs 8192×4）。

## 4. ★ 表按分片逐个绑，分片数来自格式不是 config

```cpp
inline constexpr std::uint32_t kPleEmbeddingShards = 128;
for (shard < shard_count) embedding_shards.push_back(b.parameter(... "shard_" + shard));
```

**为何是常量而非 config 字段**：分片数是**格式属性**。不同切分的
checkpoint 需要**不同的 reader**，不是一个数字。测试断言
`kPleEmbeddingShards == 128` 且等于 checkpoint 实测的 128。

## 5. ★ 注入张量的第四个成员按存在性绑，不按形状

```cpp
if (injection) out.block_inject = b.direct(p + "hyper_connection/block_inject_weight", ...);
```

**为何按存在性**：顶端 mixer 的三张量与层内的**形状完全相同**，
按形状区分不了。若无条件绑第四个 → 加载时**报"缺张量"**，
而这个错误名读起来像数据损坏，不像"这里本来就没有"。

层内两个 mixer 都传 `true`（测试逐一断言），顶端的一次从不经本函数。

## 6. ★ 唯一的 1-indexed 转换点

```cpp
if (id - 1 == layer_index) { out.ple = ...; break; }
```

测试断言 `block.count("- 1 ==") == 1` —— **全文件中只有一处**。

**这是 FUSE-02b"保持 1-indexed 原样"的直接兑现**：约定在 config 层
原样保留，只在**索引层数组的这一个比较**处转换。两处转换就允许漂移。

## 7. MTP 传自己的索引 0，不是文本索引

```cpp
out.layer = bind_block(b, config, "mtp/layers/0/", MixerKind::FullAttention, 0);
```

**若传文本索引**：指向文本栈的层号，会绑到**错误的表区间**。
MTP 是独立的一层，它的 PLE 选择是它自己的。

## 8. 结果

| 项 | 值 |
|---|---|
| `test_ple_hc_parameters.py` | **36 passed**（原 27 + 新增 9）|
| 全套 | **1309 passed, 26 skipped, 0 failed** |
| 编译 | `shifter_native_ops` 通过 |
| 分片数 | 128，与 checkpoint 实测一致 |
| 1-indexed 转换点 | **全文件 1 处**（断言）|
| 新增 Xid | **0** |

## 9. 唯一剩余：`TextRun` 层循环

参数已可装填、config 已可解析、定义已绑定。
**缺的是 `text.cpp` 里对 `w.ple` / `w.*_hyper_connection` 的调用。**

| 待接点 | 位置 |
|---|---|
| PLE 调用（layer 1）| `TextRun::prefix()` 或 `mixer()` 之前 |
| HC attn（每层）| `TextRun::mixer()` 前 + 后各一次 |
| HC mlp（每层）| `TextRun::post_mixer()` 前 + 后各一次 |
| `hc_mix` 绑定 | `RegionBindings` 只绑 3 个 entry，`hc_mix` 未绑 |

**这一步需要 workspace 规划**（HC 有 8192 宽的中间缓冲区），
比前三步大。且**无黄金参照可对拍**（Q4-02 的 PLE golden 是 CPU 参考，
不是 fused 路径的输出）。
