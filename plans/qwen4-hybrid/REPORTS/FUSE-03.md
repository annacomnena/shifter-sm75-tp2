# FUSE-03 — BlockParameters 的 PLE / HC 域

状态：**PASS**（14 项测试，全套 1287 passed）
依赖：FUSE-01

## 1. ★ 自洽验算第三次抓到"我的口径错"（三处）

报数字前反向验算，三处看似矛盾**全部是我的错**，checkpoint 自洽：

| 看似矛盾 | 真相 |
|---|---|
| `ple_layer_ids=[2]` vs checkpoint `layers.1` | **config 是 1-INDEXED**（`configuration:262` 明写 `[1, num_hidden_layers]`）→ `[2]` = `layers.1` ✓ |
| HC 张量 334 vs 40×2×4+3=323 | **334 = 文本 323 + MTP 11**（MTP 自带 mixer 3 + 1 层 8）|
| attn/mlp 各 164 vs 160 | **我的正则贪婪**：顶端 `hyper_connection_mixer` 被误算进层内 |

**第 ① 条尤其危险**：若把 `[2]` 当零基索引，PLE 会装在**错误的层**上，
而**所有形状检查都会通过**（两层张量名相同）。只有读 `configuration` 的
`one-indexed` 注释才能发现。

## 2. 关键形状（全部由 checkpoint 确认）

`hc_hidden_size = hidden_size(2048) × hc_count(4) = 8192`

### PLE（仅 layer 1）

| 字段 | 形状 | 说明 |
|---|---|---|
| `key_proj` | `[8192, 2048]` | **写 4 流，不是 1 流** |
| `value_proj` | `[2048, 2048]` | 只写 1 流 |
| `norm_key/query/conv` | `[8192]` ×3 | `group_size=2048` 分 4 组 |
| `conv1d` | `[8192, 1, 4]` | **depthwise**（`groups=8192`），`dilation=ngram_size=3` |

**★ `key_proj` 输出是 `hc_hidden` 而非 `hidden`**：这就是 PLE 能让
HC 直接消费、无需额外展开的原因。若按 `hidden` 建模 →
宽度只四分之一、少三组 norm。

### HC（40 层 × attn/mlp = 80 套，另加顶端 1 套）

| 字段 | 形状 |
|---|---|
| `hc_norm` | `[8192]`（`group_size=2048`）|
| `input_mix_weight_down` | `[256, 8192]` |
| `input_mix_weight_up` | `[8192, 256]` |
| `block_inject_weight` | `[4, 8192]` |

**★ 是 rank-256 瓶颈而非稠密 8192 混**。

**★ 顶端 mixer 无 `block_inject`** —— 没有 block 可注入。故 C++ 里
`block_inject` 是**可缺省的 Tensor**（空表示不存在）。

## 3. n-gram 几何（与 PLE-01 一致）

```
ngram_heads = (ngram_size-1) * heads_per_ngram = (3-1)*8 = 16
ple_embed_dim / 16 = 2048/16 = 128 = HEAD_DIM ✓
conv 状态长 = (kernel-1) * dilation = (4-1)*3 = 9 ✓
```

**三条独立验算全部对齐 PLE-01 的 `NGRAM_HEADS=16 / HEAD_DIM=128 / history=9`。**

## 4. C++ 侧：`std::optional`

```cpp
std::optional<PleParameters> ple;
std::optional<HyperConnectionParameters> attn_hyper_connection;
std::optional<HyperConnectionParameters> mlp_hyper_connection;
```

**为何 optional 而非指针**：Qwen3.5 两者皆无；`optional` 未 engage 时
**零额外分配**，且访问即检查。若默认 engage，Qwen3.5 会用
**未加载的表**跑 lookup —— 与 FUSE-01 的 null 同一类风险。

**原有 4 个域保持非 optional**，测试逐一断言 → Qwen3.5 零影响。

## 5. 格式边界（读 checkpoint 而非历史假设）

```
modules_to_convert:      ple_embedding.ngram_embedding   ← 表要量化
modules_to_not_convert:  ple.key_proj / ple.conv1d       ← 线性层是 BF16
```

**PLE 块跨在这条边界两边**。若按"PLE 整体"记格式，
会把 `key_proj`（4.2M 参数）错当量化。

## 6. 结果

| 项 | 值 |
|---|---|
| `test_ple_hc_parameters.py` | **14 passed** |
| 全套 | **1287 passed, 26 skipped, 0 failed** |
| 编译 | `shifter_native_ops` 通过 |
| HC 参数 | 4,235,264/套 × 80 = 338,821,120 = **0.63 GiB** ✓ 与 Q4-01 一致 |
| 新增 Xid | **0** |

## 7. 遗留

| 项 | 说明 |
|---|---|
| **`TextRun` 未调用** | 域已就位，层循环未接（FUSE-02）|
| **Qwen4 planning/加载** | `safetensors` → `PleParameters` 的 loader 未写 |
| `Nf4EmbeddingShard` | 表是 NF4 分片（128 shards），未与 `PleCpuTable` 接 |
| `layer_multipliers` | 形状待从 checkpoint 读（PLE 已知 3 元组）|
| MTP 的 11 个 HC 张量 | 与 Q4-01 遗留同一项，未建模 |
| `hc_mix` | bindings 绑 3 个 entry，`hc_mix` 未绑（4 流混还没接）|
