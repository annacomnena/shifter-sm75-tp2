# FUSE-01 — RegionBindings 加 PLE / hyper-connection 域

状态：**PASS**（8 项测试，全套 1273 passed）
依赖：FUSION-ASSESSMENT

## 1. 判定：kernel 早已存在，缺的是可达性

`FUSION-ASSESSMENT` 结论：`TextRun::execute()` 的 40 层循环已存在，
Qwen4 缺的是 `RegionBindings` 的两个域。

**核实后的完整实现清单**（推翻"需写大量 CUDA"）：

| 阶段 | 实现文件 | 函数 |
|---|---|---|
| PLE lookup | `ple/lookup.cu` | `ngram_embedding_lookup` |
| PLE gate | `ple/gate.cu` | `ple_gate` |
| PLE conv | `ple/conv.cu` | `ple_conv_add` / **`ple_conv_add_norm`**（融合）|
| PLE 状态 | `ple/state_extract.cu` | `ple_state_extract` |
| HC 展开 | `gated_residual/` | `hc_expand_norm` |
| HC 分组 norm | 同上 | `hc_grouped_rmsnorm` |
| HC 合并 | 同上 | `hc_combine` / `hc_combine_norm`（两重载）|
| HC mix | 同上 | `hc_mix` |

**全部存在且已编译。** 只是没有一处能从层循环够到它们。

## 2. ★ 两个只有编译才会发现的错

### 2.1 `ple_lookup` 不是函数

`qwen4_moe/components.h` 里的 id 是 `ple-lookup-v1`，
**但 `ple.h` 里没有 `ple_lookup` —— 真名是 `ngram_embedding_lookup`**。

写 `decltype(&ops::ple_lookup)` 会编译失败。**组件 id ≠ 函数名**，
这是我第三次踩"从命名推断而不读头文件"（前两次：`channel_unpack_four`、
nibble 交错）。

### 2.2 `hc_combine_norm` 是重载 → `decltype` 歧义

```cpp
void hc_combine_norm(..., const Tensor& injection, ..., Tensor&, Tensor&, CudaExecutionView);
void hc_combine_norm(...,                          ..., Tensor&, Tensor&, CudaExecutionView);
```

两个重载参数个数不同，`decltype(&ops::hc_combine_norm)` **无法解析**。
必须显式命名指针类型：

```cpp
using HcCombineNorm = void (*)(const Tensor&, const Tensor&, const Tensor&, float,
                               Tensor&, Tensor&, CudaExecutionView);
HcCombineNorm hc_combine = nullptr;
```

**测试断言 `decltype(&ops::hc_combine_norm)` 不出现**，防止有人"简化"回去。

## 3. 设计决定：为什么加在共享 struct 而非 Qwen4 专属

**不建 Qwen4 专属 struct**：那样会有两个层循环，只要有一个人改其中一个就漂移。
**一个 `TextRun` 服务两种 checkpoint**，null 是"本架构没有这个阶段"的信号。

代价：Qwen3.5 的 `RegionBindings` 多 6 个 null 指针（48 字节）。

## 4. Qwen3.5 不受影响的证据

8 个共享域**逐一断言未被修改**：
`attention`、`dense`、`routed`、`gdn_control`、`gdn_prefill`、`gdn_update`、`gdn_record`。

**全回归 1273 passed**（原 1265 + 新增 8），无一项改变行为。

## 5. 新增的默认值契约

**6 个新域全部 `= nullptr`**，测试逐行断言。

**为什么必须 null 而不是指向实现**：若 Qwen3.5 默认绑上 PLE，
它会用**未初始化的表**跑一遍 lookup —— 得到"合理但错"的数，而不是报错。
与 Q4-01 的 `LinearPolicy::AllowA8` 同一类：静默走错误路径。

## 6. 结果

| 项 | 值 |
|---|---|
| `test_region_bindings.py` | **8 passed** |
| 全套 | **1273 passed, 26 skipped, 0 failed** |
| 编译 | `shifter_native_ops` 通过 |
| Qwen3.5 行为改变 | **无**（8 个共享域逐一断言）|
| 新增 Xid | **0** |

## 7. 遗留（FUSE-02 的输入）

| 项 | 说明 |
|---|---|
| `TextRun` 未调用新域 | 本任务只加可达性，不改层循环 |
| `BlockParameters` 无 `ple`/`hc` 域 | FUSE-03 |
| Qwen4 planning | `text.cpp` 用 qwen3_5 的 planning |
| `ple_conv_add_norm` 的 `next_hc_norm_weight` | **PLE 与 HC 的交界**：conv 融合版已收下下一层的 HC norm 权重 |
| `hc_mix` 未绑定 | 只在 4 流 mix 时需要；本任务绑 3 个 entry |
