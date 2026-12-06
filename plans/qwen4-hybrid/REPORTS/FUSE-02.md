# FUSE-02 — PLE / HC 的权重定义与装填

状态：**PASS（装填层）**（20 项测试，全套 1293 passed）
依赖：FUSE-03

## 1. 缺口是三层，不是一层

FUSE-03 加了 `execution::BlockParameters` 的域，但装填链是：

```
checkpoint 张量
   ↓  artifact 定义
BlockWeights            ← 本任务加（weights.h）
   ↓  parameters.cpp 的 block()
BlockParameters         ← FUSE-03 已有域
   ↓  TextRun
层循环                  ← 仍未接
```

**所以 FUSE-02 拆两半**：本报告是**装填层**（前两层），
层循环调用另算。

## 2. `BlockWeights` 的三处新增

### 2.1 `PleWeights`

| 字段 | 类型 | 说明 |
|---|---|---|
| `key_proj` / `value_proj` | `WeightId` | 线性层 |
| `norm_key/query/conv` | `WeightId` | 三个 RMSNorm |
| `conv_kernel` | `WeightId` | `[8192,1,4]` depthwise |
| `layer_multipliers` | `WeightId` | 层种子 |
| **`embedding_shards`** | **`std::vector<WeightId>`** | **128 个 NF4 分片** |

**★ 表是 vector 不是单个 `WeightId`**：57 GiB / 128 分片，
单对象放不下。且**分片区间由 `ple_layer_index` 选**（不是层索引）——
两个 PLE 层读同一张表的不同区间，不是两张表。

### 2.2 `HyperConnectionWeights`

```cpp
WeightId norm, input_mix_down, input_mix_up, block_inject;
```

**★ `block_inject` 用"未设 `WeightId`"表示缺失，不用零张量**：
零注入**仍贡献一个项**，缺失不贡献 —— 两者是不同陈述。
`WeightId` 的缺失值本就是 `index == max()`，语义自洽。

### 2.3 `BlockWeights` 三个 optional

`ple` / `attn_hyper_connection` / `mlp_hyper_connection`。

**为何 PLE 与 HC 分开**：HC 在**全部 40 层**，PLE 只在 **1 层**。
绑在一起会让 39 层带上一个空 PLE。

## 3. 装填函数的两条设计

### 3.1 `projection_rows` 是**推导**的，不是存常量

```cpp
const std::array rows{dimension(key.shape[0]), dimension(value.shape[0])};
out.projection_rows = {rows[0], rows[1], rows[0], rows[0]};
```

**从权重形状推出**，所以不可能与 checkpoint 不一致。若存 `{8192,2048,...}`
常量，checkpoint 一变就静默错。

### 3.2 每个新阶段都有 optional 守卫

```cpp
if (w.ple) out.ple = ...
if (w.attn_hyper_connection) out.attn_hyper_connection = ...
if (w.mlp_hyper_connection) out.mlp_hyper_connection = ...
```

**Qwen3.5 一个都不构造** —— 测试逐一断言这三个守卫存在。

## 4. 结果

| 项 | 值 |
|---|---|
| `test_ple_hc_parameters.py` | **20 passed**（原 14 + 新增 6）|
| 全套 | **1293 passed, 26 skipped, 0 failed** |
| 编译 | `shifter_native_ops` 通过 |
| Qwen3.5 行为 | **无变化**（三个守卫 + 全回归）|
| 新增 Xid | **0** |

## 5. 仍未做的（本任务边界）

| 项 | 说明 |
|---|---|
| **artifact 定义侧** | `BlockWeights` 加了域，但**从 safetensors 名解析**的定义层未改 |
| **`TextRun` 层循环调用** | 参数已可装填，层循环仍未调用 PLE/HC |
| `ple_layer_index` → 分片区间 | 选择逻辑未写（需 `ple_layer_ids` 的 1-indexed 语义）|
| `Nf4EmbeddingShard` 与 `PleCpuTable` 对接 | 两套表示未接 |
| `hc_mix` 绑定 | bindings 只绑 3 个 entry |
