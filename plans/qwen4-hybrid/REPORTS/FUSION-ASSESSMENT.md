# 融合 kernel —— 判定：已存在，Qwen4 缺的是两个 RegionBindings 域

状态：**判定完成**（推翻长期假设）

## 1. ★ 推翻一条长期悬置的假设

我一直把"融合 kernel（40 层串联）"记为**不存在**，作为 Q4-04 PPL/KL
和 QSA-01 本体的共同前置。

**实测：它存在。**

`native/execution/text.cpp:367-375`：

```cpp
void TextRun::execute() {
    prefix();
    for (std::uint32_t layer = 0; layer < view_.parameters.text.layers.size(); ++layer) {
        mixer(layer);
        post_mixer(layer);
        capture_features(layer);
    }
    finish();
}
```

**这就是 40 层串联。** 不是"计划中"，是已经在跑的 Qwen3.5 路径。

## 2. 框架的完整度

| 组件 | 位置 | 状态 |
|---|---|---|
| 层循环 | `text.cpp:367` | ✅ |
| `prefix`（embedding） | `text.cpp:115` | ✅ |
| `mixer`（按 `layer_types` 分派 attention/GDN）| `text.cpp:294` | ✅ |
| `post_mixer`（按 ffn 变体分派 dense/routed）| `text.cpp:322` | ✅ |
| `finish`（final norm）| `text.cpp:353` | ✅ |
| `RegionBindings` 函数指针表 | `regions/shifter/qwen3_5/cuda/bindings.h:8` | ✅ |
| Session/prefill/decode | `session/session.h` | ✅ |
| TP allreduce | `text.cpp:283` | ✅ |
| MoE 预取提示 | `text.cpp:288` | ✅ |

**这是生产级执行器，不是骨架。**

## 3. ★ Qwen4 真正缺的东西

`RegionBindings`（`bindings.h:13-22`）只有 8 个域：

```cpp
ops::ProjectionKernels projections;
attention / gdn_control / gdn_prefill / gdn_update / gdn_record
dense / routed
```

**没有 `ple`，没有 `hyper_connection`。**

而 `plans/.../qwen4_moe/cuda.py` 的 Python 侧**已经绑定**这两个：

```python
QWEN4_EXTRA_BINDINGS = {'ple': '.../ple-v1', 'hyper_connection': '.../hyper-connection-v1'}
```

**但 C++ 侧 `grep ple-v1|hyper-connection-v1` 在 kernels/regions 下零命中**
—— 只有 id 字符串，**无实现注册**。

## 4. 精确的缺口清单

| 缺口 | 现有 | 需要 |
|---|---|---|
| `RegionBindings::ple` | ❌ | 函数指针域 + `ple_lookup/ple_gate/ple_conv` 调用 |
| `RegionBindings::hyper_connection` | ❌ | 函数指针域 + `hc_norm/input_mix/block_inject` |
| `TextRun` 调用 PLE | ❌ | 层 2（`ple_layer_ids=[2]`）插入调用 |
| `TextRun` 调用 HC | ❌ | 每层 `mixer`/`post_mixer` 各有一次 |
| Qwen4 `BlockParameters` | ❌？ | 需含 `ple`/`hc` 权重域 |
| Qwen4 `planning` | ❌ | `text.cpp` 用的是 qwen3_5 的 planning |

## 5. 为什么这不是"大量 CUDA 工作"

**PLE-01/02/03 和 Q4-01 已把 kernel 侧做完了**：

| 已完成的参考实现 | 落地形式 |
|---|---|
| `tools/quantization/ple_cpu_table.py` | CPU 表 + mmap（PLE-02）|
| `tools/quantization/hyper_connection_ref.py` | HC 公式（Q4-01）|
| `tools/quantization/ple_layer_ref.py` | PLE 层前向（Q4-02）|
| `kernels/cuda/.../ple_*` | `ple_lookup/ple_gate/ple_conv` id 已声明 |

**所以本任务从"写融合 kernel"降级为"接线 + 验证"**，
与 MOE-01（从"从零实现"降为"验证既有")是同一类修正。

## 6. 修正后的任务分解

```
FUSE-01  RegionBindings 加 ple / hyper_connection 两个域         —— 小
FUSE-02  TextRun 在 layer 2 插 PLE、每层插 HC                    —— 中
FUSE-03  Qwen4 BlockParameters + planning 适配                    —— 中
FUSE-04  端到端数值对拍（对 Q4-02 / Q4-01 的 CPU golden）        —— 关键
```

**FUSE-04 才是 PPL/KL 的真正前置**，不再是"写 40 层 kernel"。

## 7. 实测依据

| 项 | 值 |
|---|---|
| `TextRun::execute()` 层循环 | `text.cpp:368`，`layers.size()` 驱动 |
| `RegionBindings` 域数 | **8**（无 ple/hc）|
| `ple-v1` 在 C++ kernels 注册 | **0 命中** |
| qwen4_moe recipe `__init__.py` | **0 行**（空）|
| qwen4_moe `cuda.py` | **15 行**（仅继承）|
| 新增 Xid | **0** |
