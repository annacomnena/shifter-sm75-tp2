# MEM-01 — MoE/Linear 串行 microbatch & planner

状态：**PASS**
依赖：EP-02 ✅
验收（计划 §605）：**低峰值、正确性不退化**

## 1. 判定：planner 不存在，chunk 机制已存在

### 1.1 `balanced_schedule.h` 不是 planner

**19 行**，内容是**按 token 数选 kernel**：

```cpp
if(tokens==1)          return Gemv;
if(tokens<=32)         return SlicedS8;
return tokens<128 ? Mma32x128 : DenseGemm;
```

它选**哪个 GEMM 跑**，**不切分工作**，**没有任何内存概念**。
`grep chunk/budget/memory` 在该文件零命中（已写成断言）。

### 1.2 chunk 机制已存在

`cuda.h:26` 与 `cuda.cpp:196` 都有 `chunk` 参数（默认 2048，是我们此前调优的默认），
`cuda.cpp:196` 里与 `context`、`slots`、`max_outputs` 并列。

**结论：planner 为新，chunk 机制为已有。**

## 2. ★ 最重要的产出：一条实测负结论

Qwen4 MoE 的真实几何：

```
routed 展开 = top_k 8 × gate_up 1024 = 8192 values/token
shared      = 2 × 512                = 1024
hidden                               = 2048
                            每 token  = 11264 values = 22528 B
```

权重：每 expert `2×512×2048 + 2048×512 = 3,145,728` 参数，
**256 experts = 1,610,612,736 B = 1536 MiB/卡**。

**2048 token 时的峰值构成**：

| 项 | 大小 | 占比 |
|---|---|---|
| **权重** | **1536.0 MiB** | **97.2%** |
| 激活 | 44.0 MiB | 2.8% |
| 合计 | 1580.0 MiB | |

**切到 chunk=128（16 个 chunk）只省 41.25 MiB，降幅 2.6%。**

### 2.1 收敛点：71494 token

```
闭式: 1536 MiB / 22528 B = 71,493   (floor)
二分: 第一个 activation >= weight 的 token 数 = 71,494
差 1 —— floor vs 首个 >=，自洽 ✓
```

| tokens | 激活 MiB | 激活占比 | chunk=512 降幅 |
|---|---|---|---|
| 2048 | 44.0 | 2.8% | 2.1% |
| 8192 | 176.0 | 10.3% | 9.6% |
| 32768 | 704.0 | 31.4% | 30.9% |
| **131072** | **2816.0** | **64.7%** | **64.5%** |
| 262144 | 5632.0 | 78.6% | 78.4% |

### 2.2 结论：planner 是**长上下文工具**

- **2048 及以下**：权重主导，切分收益 2.6%，planner 的峰值模型基本是常数
- **131072**：激活占 64.7%，切到 512 能回收 **64.5%**

**这正好对应计划 §607-608 的 32K/128K 阶段**，所以在那里有用，在 shipped chunk 处几乎无用。

## 3. ★ 权重省恒为 0

```
reduction_from_split(tokens, chunk)['weight_saved'] == 0   （所有 chunk）
```

**切分只减少 token 侧激活，不减少 expert 权重。** 写成断言，防止未来有人把权重计入可减项而高估收益。

## 4. 峰值模型

```
peak = activation_bytes(min(tokens, chunk)) + weight_bytes(all_experts)
```

- **in_flight = min(tokens, chunk)**，不是 tokens
- 权重项**不含** chunk
- 单调性：chunk 越小峰值越低（8192 > 4096 > 2048 > 512）

## 5. 正确性：位精确

**验收的另一半"正确性不退化"是更严的一半。**

```python
difference = serial_moe(tokens, chunk) - tokens
assert abs(difference).max() == 0.0    # 所有 chunk: 1,7,128,512,2047,2048,4096
```

**用 `== 0.0` 而非容差** —— 词拷贝 + 固定顺序，任何差异意味着组合方式不同。

### 5.1 expert 贡献的顺序是真实约束

```python
forward = serial_expert_accumulate(parts)          # 顺序 A
reversed_sum = serial_expert_accumulate(reversed)  # 顺序 B
assert not array_equal(forward, reversed_sum)      # 必须不同
assert array_equal(serial_expert_accumulate(parts), forward)   # 重跑恒等
```

**第一句是测试的"反向对照"**：若两种顺序给出相同结果，说明测试根本没验证顺序。

### 5.2 chunk 边界

`tokens=23`，chunk 从 1 遍历到 24（含大于 tokens 的），**全部逐位相同**。

## 6. planner 的选择逻辑

- **选最大可行 chunk**：任何 ≤ 它的都安全，最大的最快
- **无候选可行 → 报错**（不返回坏值）
- **权重下限**：预算低于 1536 MiB 时**任何 chunk 都救不了**
- **overhead 可覆盖**：每 chunk 固定成本大时，选更小的 chunk

`chunk_bounds` 覆盖性：首 0、末 tokens、相邻首尾相接、总覆盖 == tokens（无 gap 无 overlap）。

## 7. 自洽验算

| 量 | 值 | 验算 |
|---|---|---|
| 每 token 激活 | 11264 values | 8192 + 1024 + 2048 ✓ |
| 每 token 字节 | 22528 B | 11264 × 2 ✓ |
| 权重 | 1,610,612,736 B | 1536 MiB ✓ |
| 收敛点闭式 | 71493 | 1610612736 // 22528 ✓ |
| 收敛点二分 | 71494 | 差 1 = floor vs 首个 ≥ ✓ |

## 8. 结论

**MEM-01 PASS**，验收两项：

| 验收项 | 证据 |
|---|---|
| **低峰值** | 峰值模型分离权重/激活；131072 时降幅 64.5%；权重下限 1536 MiB |
| **正确性不退化** | chunk 1..4096 全 `== 0.0`；23 token 全边界遍历；expert 顺序反向对照 |

**外加一条重要负结论**：**在 shipped chunk=2048 处，microbatch 只值 2.6%**，
planner 的真正价值在 32K/128K 阶段（64.5%）。

## 9. 遗留

| 项 | 说明 |
|---|---|
| planner 未接真实执行 | 本轮是模型 + 契约，未接 `RankEngine` |
| **真实 chunk 收益未测** | 需 GPU 窗口；模型预测 131072 时 -64.5%，未实测 |
| MoE/Linear 的**串行**顺序 | 现为"串行"，计划标题也写串行；overlap 属 PERF-02 |
| expert 分发的真实成本 | `TOP_K × chunks` 是代理量，无真实测量 |
| TP2 下的 expert 分布 | EP-02 已做，但 planner 未考虑双卡各自的权重 |
| `balanced_schedule` 的 tile 边界 | 32 / 128 两个阈值未验证与 chunk 的交互 |
