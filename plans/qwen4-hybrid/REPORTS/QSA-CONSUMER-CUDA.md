# QSA Consumer GPU kernel — score + top-k

状态：**PASS**（8 项 GPU 测试，全套 1247 passed）
依赖：QSA-CONSUMER（CPU reference）

## 1. 判定：GPU 侧从零

```bash
grep -rn "topk|searchsorted|selection_mask" components/shifter-runtime/src/
# 只有 sampling/ 的 topk，与 QSA 无关
```

**softmax_attention/ 下无 indexer 通道的 score/select，从零。**

## 2. ★ 最重要的 bug：ReLU 的位置

我第一版逐通道 `sum(relu(q_c * k_c))` —— **与官方语义完全不同**。

```
官方: relu(q @ k^T).sum(heads)      ← ReLU 每 (head, group) 一次
我的: sum(relu(q_c * k_c))          ← ReLU 每 channel 一次
```

**实测差异不是常数倍数**，而是依赖数据：
```
官方 0.4291
我的 5.8446      ← 比值 13.6，但换个输入就不是 13.6
```

**为什么容易错**：逐通道 ReLU 是保持累加非负的"自然写法"，
但官方是**先点积再 ReLU**，每个 head 产生一个非负标量。

修正：
```cpp
float partial = 0.0f;
for (channel = lane; channel < Dim; channel += 32)
    partial += query_head[channel] * (float(key_row[channel]) * key_scale);
const float head_sum = fmaxf(common::warp_sum<32>(partial), 0.0f);   // 先归约，再 ReLU
```

**这是 Q4-03 报告中"ReLU/sum/sqrt128"那条的精确落地** —— reference 写对了，kernel 写错了。

## 3. ★ 第二个 bug：top-k 的单调假设

第一版用 `floor_index` 递增扫描（"从上次位置之后继续"），**只能选出 1 个**。

```
topk(arange(4), 6) -> [3, -1, -1, -1]   期望 [3,2,1,0]
```

**根因**：top-k 的选择**不按索引单调** —— 最高分可能在任意位置。
从上次索引之后扫描会**丢掉它下面所有组**。

改用 **taken-set 位图**：
```cpp
for (group = threadIdx.x; group < groups; group += Threads)
    if (picked[group]) continue;
```

并把测试改为断言**按分数降序**（真正成立的性质），而非按索引递增。

## 4. 第三个 bug：`floor_index` 是线程私有

`floor_index` 在 `threadIdx.x == 0` 里更新，但**其他线程读的是自己的旧副本**。
改为 `__shared__`。

## 5. 竞态：并行 tie-break

第一版多线程同时写 `best_value`/`best_index` —— **数据竞态**，且它的胜者
**决定 attention 读哪些 key**。

改为**每线程局部最优 + 配对归约**：
```cpp
const bool take_right = right >= 0 &&
    (left < 0 || row[right] > row[left] ||
     (row[right] == row[left] && right < left));    // tie 取低索引
```

## 6. 两个 kernel 不融合的理由

| kernel | 并行维度 |
|---|---|
| `indexer_score_kernel` | 跨 group（每 block 一组）|
| `indexer_topk_kernel` | 需全部 scores 对**单 block** 可见 |

**融合会迫使 score 跨 block 协作做它本不需要的归约。**

score 保持 **float32**（虽然 cache 是 int8）：top-k 前的 BF16 舍入可能
**重排两个接近的组**，改变 attention 读哪些 key —— 幅度上不可见，下游全变。

## 7. 结果

| 项 | 值 |
|---|---|
| `test_indexer_cuda.py` | **8 passed**（真实 GPU probe）|
| 全套 runtime | **1247 passed, 26 skipped, 0 failed** |
| 对拍 | score 与 float64 参考 `rtol=2e-5`；top-k 与 `argsort` 全等 |
| 512 组生产规模 | 通过（非玩具值）|
| 新增 Xid | **0** |

## 8. 遗留

| 项 | 说明 |
|---|---|
| **top-k 是 O(budget × groups)** | 512×512 = 262k 次比较；未做 radix select |
| **未与 indexer cache 串联** | 现在 score 用独立 keys，未从 `write_indexer_kernel` 的输出读 |
| **selection → attention 未接** | `ranks_to_kv` 的 GPU 侧未做 |
| 多 query 批处理 | kernel 支持 queries 维，但未测多 query |
| `searchsorted` GPU 实现 | 无 |
| 真实 32K / 多文档 packed | 未测 |
