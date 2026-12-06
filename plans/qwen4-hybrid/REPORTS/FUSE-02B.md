# FUSE-02b — TextConfig 的 PLE / HC 几何解析

状态：**PASS（config 层）**（27 项测试，全套 1300 passed）
依赖：FUSE-02

## 1. 缺口链又深了一层

FUSE-02 报告说"artifact 定义层未改"。查下去发现**还没到那一层**：

```
config.json 的 text_config        ← 本任务加（config.h/config.cpp）
   ↓
BlockWeights（safetensors 名）     ← 仍未改
   ↓
BlockParameters                    ← FUSE-02/03 已有
   ↓
TextRun 层循环                     ← 仍未接
```

**`TextConfig` 原本连 `ple_layer_ids` / `hc_count` 都不认识**
（`grep` 在 config.h 零命中）。所以 PLE/HC 的**宽度、头数、状态长**
根本没有来源。

## 2. 三个派生访问器（而非存储常量）

```cpp
ngram_heads()  = (ngram_size - 1) * heads_per_ngram      // 16
head_dim()     = embed_dim / ngram_heads()                // 128
state_length() = (conv_kernel - 1) * ngram_size           // 9
```

**全部从解析字段推导**，不存常量。三条与 PLE-01 的
`NGRAM_HEADS=16 / HEAD_DIM=128 / history=9` 精确一致 —— 这是
**第三次独立验算**（前两次：FUSE-03 的 key_proj、HC 参数量）。

**若存常量**：checkpoint 改 `ngram_size` 就静默错，且错的宽度会
一路传到 conv 状态长度。

## 3. ★ 1-indexed 在解析层**保持原样**

```cpp
// 不转换，只校验
if (id < 1 || id > out.num_hidden_layers) throw ...;
if (out.layer_types.at(id - 1) != MixerKind::LinearAttention) throw ...;
```

**为何不在解析时转成零基**：
若转，`ple_layer_ids=[2]` → `layer_ids=[1]`，然后**两处都可能是零基**，
而 checkpoint 的张量名在 `layers.1` —— **两种解释都"看起来对"**。
保持 1-indexed 让**唯一一次转换**发生在索引层数组的那一行，
且那行有 `- 1` 可见。

## 4. 与 checkpoint 校验器对齐

官方 `configuration_qwen4_moe.py:258-271` 两条拒绝规则，我方复刻：

| 官方 | 我方 |
|---|---|
| `ids in [1, num_hidden_layers]` | 同 |
| `only supported on linear_attention layers` | 同 |

**为何复刻而非信任输入**：Qwen4 官方只发 FP8，config 由官方维护；
但我们的 loader 也服务**用户改过的 config**。静默接受非法 id
会把 PLE 装到 full_attention 层 —— 那里没有 `ple` 张量，加载时才报错，
**且报错点是"缺张量"而非"配置非法"**。

## 5. 两个 optional 以 `contains` 为闸

```cpp
if (value.contains("ple_layer_ids")) { ... }
if (value.contains("hc_count"))       { ... }
```

**Qwen3.5 的 config 没有这两个键** → 两个 optional 保持空。
若默认解析零宽：`head_dim() = 0 / 0` → **除零**。

## 6. 结果

| 项 | 值 |
|---|---|
| `test_ple_hc_parameters.py` | **27 passed**（原 20 + 新增 7）|
| 全套 | **1300 passed, 26 skipped, 0 failed** |
| 编译 | `shifter_native_ops` 通过 |
| 几何验算 | heads 16 / head_dim 128 / state 9，三处对齐 PLE-01 |
| Qwen3.5 | 两个 optional 保持空 |
| 新增 Xid | **0** |

## 7. 仍未做

| 项 | 说明 |
|---|---|
| **`bind_block`（safetensors 名）** | 需传层索引 + `ple_layer_ids`，且 PLE 表是 128 分片区间 |
| **`TextRun` 层循环** | 参数可装填、config 可解析，仍未调用 |
| `ple_layer_index` → 分片区间映射 | 未写 |
| `hc_mix` 绑定 | 仍只 3 个 entry |
| MTP 的 HC | 未建模（与 Q4-01 遗留同一项）|
