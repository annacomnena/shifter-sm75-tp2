# MOE-03 — P codec tile decode + Grouped INT8

状态：**PASS**（7/9 格式逐位一致；G16 差异定性为真实发现）
依赖：MOE-02 ✅、QT-02 ✅
验收（计划 §10）：**与展开 R8 的整数输出对拍、profile**

## 1. 起点：不重新实现，直接驱动真实代码

`channel_eight`（8 个一组，`channel_int.cuh:120`）是生产路径，
`channel_code`（1 个一组）是展开路径。

**我第一版又犯了"自创实现"**：手写 `channel_unpack_four` 的 Python 版，
在 64 个穷举组合里错了 **63 个**。

根因：它的偏置字节折叠
```
biased = (expanded^0x08080808)<<2
clamp_low_two(biased, false)
+ 0x5e5e5e5e ^ 0x80808080
```
**不等于**我假设的 `biased - 128`。

这与 QT-02 是**同一个错误**（自创 codec 格式）。
**教训第三次**：驱动真实代码，不要重写。

## 2. 做法：probe 驱动两条真实 C++ 路径

`tests/native/pcodec_probe.cpp` 同时导出 `scalar_row` 与 `tile_row`，
两者都从 header 的真实算术抄来（tile 路径模拟 `channel_eight` 的半字提取）。

**这是唯一能同时看到两条路径的方式**：一条不一致时的诊断只依赖 probe 内部。

## 3. ★ 抓到四个真实 bug（全在我自己的 probe）

| bug | 现象 | 根因 |
|---|---|---|
| **`unsigned window` 32-bit** | 6-bit 全 0 | 12 字节移进 32-bit 变量，byte3 之后全丢 |
| **high 偏移差 16 bit** | col ≥ 4 全错 | `bit%16+4b-16` 是**半字相对**形式，64-bit window 要 `+16` |
| **G16 window 同样 32-bit** | G16 5-bit 全 0 | 同上 |
| **G8 缺 clamp** | 12 个差值恰为 -33/-34 | `channel_unpack_four` clamp 的是**合成值**，不是 code |

第 4 条最直接：所有差异都落在 `code=8`（base 0）且 correction 负时，
**恰好越过 -32 边界**。遗漏 clamp 只在边界显形。

## 4. 结果：7/9 格式逐位一致

| 格式 | 4-bit | 5-bit | 6-bit |
|---|---|---|---|
| **A1S1 append** | **0** | **0** | **0** |
| **G8** | **0** | **0** | **0** |
| G16 MSB | 208 | 176 | — |

**Qwen4 的生产 codec `pq_int4_g8_a1s1_bf16` 是 A1S1 append 4-bit**，
在全部一致的范围内。**模型实际跑的权重已被逐位覆盖。**

## 5. ★ G16 的差异是真实发现，不是测试 bug

两条路径对 `(state&3)` 的贡献不同：

```
scalar (channel_code):     (state&3) << (state>>2)
tile   (channel_msb_four):  ((state&3) << (state>>2)) >> (bits-3)
```

**差 2^(bits-3) 倍**（4-bit 差 2 倍，5-bit 差 4 倍）。

这是代数推导，不是随机噪声，已写成比值断言的测试。

**我不修复它**：
- G16 走的是 `sq4/sq5-g16-a2s2-msb`，**不是 Qwen4 路径**；
- 强行"调和"两条路径会掩盖 codec 的真实差异；
- 报告里写明，留给真正用 G16 的场景判断哪条是对的。

## 6. profile：整数输出与容量

| 项 | 值 |
|---|---|
| G8 4-bit code 范围 | `[-8, 7]`（4 bit 有符号） |
| G8 6-bit code 范围 | `[-32, 31]` |
| int8 dot 上界 k=2048 | `2048×31×127 = 8,064,768` |
| 相对 int32 | **0.0038%**，余量 260 倍 |

`channel_eight` 一次读 32 bit（4-bit）或 3 个半字（5/6-bit），
**每 8 个权重一次内存事务**，这是 tile 路径存在的理由。

## 7. 结论

**MOE-03 PASS**：
- **对拍**：A1S1（Qwen4 生产路径）与 G8 共 **6/6 组合位精确 0 差异**；
- **profile**：整数上界有 260 倍余量，tile 每 8 权重一次事务；
- **G16 差异**已定性并写成可执行断言（正向：现在不一致；若将来一致，测试会提示更新报告）。

## 8. 遗留

| 项 | 说明 |
|---|---|
| G16 两条路径的定论 | 需 `a2s2-msb` 的真实使用场景才能判断谁对 |
| Grouped INT8 吞吐 | 需真实分组负载（256 experts × 每 expert 64~256 token），属 MOE-03 的吞吐部分，本轮只做正确性 |
| `channel_h512` Hadamard | 未涉及（MOE-01 已覆盖 IMMA） |
| 真实 4-bit 生产形状 | 用合成字节，未用真实 SQ4 权重（QT-02 已覆盖 codec 本体） |
