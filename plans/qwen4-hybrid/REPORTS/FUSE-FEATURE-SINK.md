# feature sink 在 HC 模式下的决定 —— fail closed

状态：**PASS**（41 项测试，全套 1314 passed）
依赖：FUSE-02D-ASSESSMENT

## 1. 决定：显式拒绝，不猜宽度

**Qwen4 4 流残差 + 非空 `DFlashFeatureSink` → `throw`。**

## 2. 为什么不能猜

三条路都能把 8192 压成 2048，**但没有一条有依据**：

| 做法 | 为什么不行 |
|---|---|
| **截断前 2048** | 丢掉 3/4 的流；哪 2048 都没有训练依据 |
| **4 流求平均** | 是另一个张量，不是模型输出 |
| **套 `hc_mix`** | 那是**块的输入**（`mixed`），不是**层的输出** |

**关键区分**：`mixed[2048]` 是 block 的输入，**不是 layer 的输出**。
官方 `Qwen4MoeTextDecoderLayer` 的返回值是 `hidden[8192]`。
**模型在任何层结束时都不存在一个"与最终表示同语义的 2048 维层输出"。**

## 3. 宽度的唯一权威：未来的 DFlash2 checkpoint

`feature_projection` 的**输入列数**决定宽度：

- 若训练侧取 DecoderLayer 输出 → `8192 × layers.size()`
- 若训练侧做了降维/取单流 → `2048 × layers.size()`

**现在无 Qwen4 DFlash2 权重**（SPEC-01 在 P4，仍 TODO）。
**所以宽度不可知，只能拒绝。**

## 4. 两道防线

### 4.1 构造函数（配置层）

```cpp
if (features_ && config.hyper_connection) {
    throw std::invalid_argument(
        "Main feature sink is unsupported on a hyper-connected model: the residual is "
        "hc_count times hidden_size wide and no draft checkpoint defines the capture");
}
```

**Qwen3.5 无 `hyper_connection` → 永不触发。**

### 4.2 `capture_features`（算术层）

```cpp
if (view_.parameters.profile->config.text.hyper_connection) {
    throw std::invalid_argument("Main feature capture is unsupported on a hyper-connected model");
}
```

**为何两处**：越界的**铡刀是那条算术**，不是那个选项：

```cpp
Tensor target = features_->features.slice(0, feature * residual_.ne[0], residual_.ne[0]);
```

`residual_.ne[0]` 在 HC 模式下是 8192，而 sink 按 2048 分配 →
`feature * 8192` **索引越界**，且行宽 8192 **超出 target**。

**测试断言 guard 在 slice 之前**（`guard < capture.index("slice(")`）。

## 5. 消息必须说理由，不只是条件

消息里含两条理由（测试逐一断言）：
1. `hc_count times hidden_size` —— 说明几何冲突
2. `no draft checkpoint` —— 说明**这是决定不是未完成**

**若只写 "unsupported"**，读起来像"功能没做完"，下一个人会想补上它。
写明"checkpoint 不存在"才让人知道**补不了**。

## 6. Qwen3.5 零回归

- 守卫以 `hyper_connection` 为条件，Qwen3.5 无此字段
- 原有单流几何检查**逐字未改**（测试断言）
- 全回归 **1314 passed**（1314 = 1309 + 5 新测试）

## 7. 结果

| 项 | 值 |
|---|---|
| `test_ple_hc_parameters.py` | **41 passed**（原 36 + 新增 5）|
| 全套 | **1314 passed, 26 skipped, 0 failed** |
| 编译 | `shifter_native_ops` 通过 |
| Qwen3.5 行为 | **无变化** |
| 新增 Xid | **0** |

## 8. 遗留（SPEC-01 时再定）

| 项 | 说明 |
|---|---|
| **宽度来源** | 届时从目标 DFlash2 的 `feature_projection` 列数反推 |
| 驱动方式 | `DFlashPersistentSpec::feature_rows` + `text.cpp`/`draft.cpp` 校验改由 `target_feature_width` 驱动 |
| **同类风险未处理** | `finish()` 的 `rmsnorm(residual_, final_norm, ..., hidden)`：HC 模式下 `residual` 8192、`final_norm` 2048、`hidden` 2048 —— **同一类宽度冲突，本任务未动**（需 FUSE-02d 本体先定 finish 语义）|
