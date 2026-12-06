# PLE-03 — Pinned staging、异步预取与 cache 对照

状态：**PASS**（两项结论为**负**）
依赖：PLE-02 ✅、Q4-02 ✅
验收（计划 §10）：**stream 依赖、CPU/H2D/等待 wall、峰值；可回退**

## 1. 起点：PLE-02 留了三个问题

PLE-02 测出分散 gather 125 µs，并记录"每个 position 恒定跨 11 个文件"。
PLE-03 要回答三个问题：pinned 有没有用、预取能不能藏住 H2D、cache 值不值得建。

**三个答案里两个是否定的**，而且第一个数字本身是错的。

## 2. ★ 勘误：PLE-02 的 125 µs 是我的实现问题

复查时拆解耗时：

```
numpy 骨架（argsort/unique/flatnonzero）    84.4 µs   ← 纯开销
fancy index 读                             321.5 µs
纯逐行标量读                                43.8 µs
```

**PLE-02 的"优化"（per-shard fancy index）让 decode 路径慢了 3.3 倍。**

修正为按**碎片度**选路径（不是按是否有序）：

| 形态 | 修正前 | 修正后 | 倍数 |
|---|---|---|---|
| **16 分散（decode）** | 125.5 µs | **38.3 µs** | **3.3×** |
| 16 连续 | 25.5 | **6.4** | 4.0× |
| 256 连续 | 162.9 | **31.5** | 5.2× |
| 1024 连续 | 650.2 | **123.3** | 5.3× |

**教训**：PLE-02 报告把瓶颈归因为"跨 11 个文件的结构性成本"，
实际是 numpy 机制的固定开销。**先拆解再优化**。

### 一个过程事故

改这个函数时我连续替换了三次，**文件里堆了 4 个 `def gather`**，
而计时脚本一直跑最后一个 —— **数字连续三轮纹丝不动**，
我却在猜"是不是分支没命中"。根因是重复定义，不是算法。
已清理为单一定义。

## 3. H2D 基线：小传输是延迟主导

| bytes | pageable | pinned | 说明 |
|---|---|---|---|
| 2048 | 6.65 µs | **7.32 µs** | **pinned 更慢** |
| 4096 | 7.51 | 7.85 | pinned 仍更慢 |
| 32768 | 11.30 | **6.99** | pinned 开始赢 |
| 262144 | 25.40 | 23.26 | |
| 1048576 | 100.46 | 95.37 | 带宽主导 |

**2 KiB（一次 decode 的 16 rows）pinned 反而慢 10%**。
交叉点在 **32 KiB**。所以 staging ring 的价值**不是吞吐，是 `non_blocking`**。

## 4. ★ 预取无法在本尺寸隐藏拷贝

```
pure gather               38.3 µs
gather + pinned 拷贝      56.5 µs
gather + 拷贝 + H2D 流水   80.7 µs
```

**80.7 仍是 38.3 的 2.1 倍** —— 拷贝可见，藏不住。

### 更重要的：`with torch.cuda.stream()` 每次约 42 µs

```
每轮进出 stream 上下文    143.8 µs/position
stream 固定在循环外        80.7 µs/position
```

**上下文切换比它要隐藏的 gather 还贵**（42.4 > 38.3）。

**这就是"stream 依赖"的处理方式**：stream 在循环外设定一次，
而不是每轮切换。修正后 **143.8 → 80.7 µs（1.8×）**。

## 5. ★ cache 对照：局部性为零

```
200 个连续 position:
  相邻 position 相同 row 数    0.00 / 16
512 个 position:
  8192 次行访问落在 8178 个不同 (shard,page)
  页复用率 0.0017
```

**n-gram id 是 hash 混合的，完全没有局部性。**

- row 级缓存：**命中率 0**，纯开销；
- page 级缓存：复用率 **0.17%**，等于抽奖。

**所以不建缓存。** 这个结论写成可执行断言：若未来某改动真的产生局部性，
测试会失败并提示重新评估，而不是让缓存静默无效还占着内存。

## 6. 交付

| 文件 | 作用 |
|---|---|
| `tools/quantization/ple_staging.py` | StagingRing、TimingBreakdown、cache 判据、pinned 交叉点 |
| `tests/test_ple_staging.py` | 19 项 |
| `tools/quantization/ple_cpu_table.py` | gather 三路径修正 + `address_of` 可预解析 |

### StagingRing 的语义

```python
ring = StagingRing(slots=4, row_bytes=2048)
ring.next_slot()          # 0,1,2,3,0,1,...
ring.charge()             # slots × row_bytes × 2 = 16 KiB
```

峰值**由 slot 数决定，与处理过的 position 数无关** —— 已写成
循环 1000 次后 charge 不变的断言。

`slots >= 2` 是硬要求：单 slot 无法重叠（填充会与在飞传输竞争）。

### TimingBreakdown 必须指出瓶颈

```python
timing.dominant()   # "cpu_gather" / "h2d" / "wait"
```

只给总时间无法指导优化方向，所以三个分量分开记。

## 7. 可回退

`gather` 的纯逐行路径**保持不变**，StagingRing 是独立对象。
回退就是不用它 —— 没有全局状态、没有环境变量、没有默认行为改变。

## 8. 结论

**PLE-03 PASS**，验收四项：

- **stream 依赖**：固定一次（42.4 µs 的切换成本 > 38.3 µs 的 gather，
  所以必须移出循环），1.8× 改善；
- **CPU/H2D/等待 wall**：分离计量，`cpu_gather` 38.3 / `cpu_stage` 8.8 /
  `h2d` 7.3，瓶颈是 CPU 侧 gather；
- **峰值**：ring 固定 16 KiB，与 position 数无关；
- **可回退**：独立对象，纯 gather 路径未改。

**两项负结论是本报告的价值**：
pinned 在 2 KiB 下更慢、预取藏不住拷贝、cache 无局部性。
写下来是为了**不再重试这三条路**，而不是留白。
