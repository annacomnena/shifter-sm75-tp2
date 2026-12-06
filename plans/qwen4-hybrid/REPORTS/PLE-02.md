# PLE-02 — CPU 一份表、mmap + 同步 Gather

状态：**PASS**
依赖：PLE-01 ✅、WP-01 ✅
验收（计划 §10）：**精确 row、Host budget、双 rank 共享**

## 1. 起点

PLE-01 建立了 n-gram index 的 golden fixture（5 个 case、16 heads、layer multipliers），
WP-01 把表精确建模为 **19.07 GiB**（实测 19.11，比值 0.998）。

PLE-02 要做的是：**把这张读不到 GPU 的表放到 host 上，并让两个 rank 共享一份**。

## 2. 真实布局：128 shard 分散在 11 个文件

```
128 shard × [1,250,028, 128] F8_E4M3 = 20,480,458,752 B = 19.074 GiB
分布在 11 个 safetensors 文件，每文件 12 个连续 shard
```

**第 129 个 `ngram_embedding.*` 名字是 `weight_scale`**（shape `[1]`、BF16、**2 字节**），
不是第 129 个 shard。把它当 shard 会得到"129 个 shard"的错误结论。

## 3. ★ 我自创的 row 计算完全错误

### 错误实现

我按数学直觉写了：

```python
combined = combined * vocab_size + id      # 线性拼接
row = OFFSETS[head] + combined
```

数学上自洽，产出的 row 在合法范围内，**但我一测就失败**：

```
TableError: combined id 10000019 outside head 0's range [0, 10000019)
```

`(vocab-1, vocab-1, vocab-1)` 三个 id 拼起来是 `vocab³ ≈ 10^18`，必然溢出。
这不是极端输入 —— **任何非平凡 id 都会溢出**。

### 真实契约（读 `qwen4_ngram_ref.py:242-290`）

```python
mixed = t0 * m[0]
for order in range(1, ngram):
    mixed ^= shifted[order] * m[order]        # XOR 混合，非拼接
for size, offset in zip(sizes, offsets):
    rows.append(mixed % size + offset)        # 直接得到全局 row
```

`m` 是 layer multipliers `(23703573157769, 20109073645365, 8052911324071)`。

**没有"per-head index 再转全局 row"这一步** —— `mixed % size + offset` 直接产出全局 row。

### 修正后与 golden 逐位相同

```
plain case (tokens [10,11,12,13,14]) 最后位置:
expected: [6234526, 10292390, 27925622, ..., 152700105]
mine    : [6234526, 10292390, 27925622, ..., 152700105]
MATCH: True (16/16)
```

**并且 16 个 row 恰好落在 16 个不同 head，每个 head 一个** —— 这本身就是正确性的结构证明。

这是第三次"不要自创格式"的教训（继 QT-02 自创 codec、QT-01 nibble 交错之后）。
**差分测试优先于读源码**，但这次是 **golden fixture 优先于数学直觉**。

## 4. Host budget：committed ≠ touched

mmap 的关键语义是**地址空间不是 RSS**：

```
预算 = 19.07 GiB committed（地址空间）
touched = 实际触碰的 row × 128 B
```

一次 16-row gather 只占 2048 B。若把 committed 当已用，会误判任何稀疏访问都超预算。

`HostBudget` 分别记 `committed_bytes` / `touched_bytes` / `pinned_bytes`，
`check_host_budget` 只对 committed 判容量。**pinned 留给 PLE-03**。

## 5. 双 rank 共享：registry 是真实机制

两个 rank 是同进程内的线程（EP-02 的 NVLink 握手就是这么建的），
所以 **module-level registry 才是真共享**，不是 IPC handle。

```python
SharedTable.acquire(dir)   # 第一次打开，之后返回同一对象
table._readers += 1
release()                  # 最后一个 reader 才 close
```

打开两次会**双倍常驻内存**，更糟的是产生同一批 row 的两个独立视图。

## 6. ★ 实测：每个 position 恒定触及全部 11 个文件

这是 PLE-02 最重要的发现。

```
200 次随机 position 采样:
  文件数: 平均 11.0,  min 11,  max 11   (完全无变化)
  shard 数: 平均 16.0, min 16, max 16
```

**16 个 head 的 row 被 id mixing 均匀散布到整张表**，所以一次 decode 必然
触及 128 个 shard 中的 16 个、以及**全部 11 个文件**。

### gather 成本（warm pages，128 B/row）

| 形态 | n | 总耗时 | 每行 |
|---|---|---|---|
| **16 dispersed（decode 真实形态）** | 16 | **125.5 µs** | **7.84 µs** |
| 16 连续 | 16 | 25.5 µs | 1.60 µs |
| 256 连续 | 256 | 162.9 µs | 0.64 µs |
| 1024 连续 | 1024 | 650.2 µs | 0.64 µs |

### 优化过一轮，但服务于连续路径

第一版逐行读 → 连续 1024 行 2.09 µs/row。
改为**连续 run 用切片、分散用 per-shard fancy index** → 0.64 µs/row（**3.0×**）。

**但这不改善 decode 的真实形态**：分散 16 行仍 125 µs，因为瓶颈是"进入 11 个
不同 memmap 对象"的固定开销（每次约 12 µs），不是循环或分页。

单文件随机 128 B 读实测 **1.53 µs/行**（83.9 MB/s），纯 numpy 本底开销。

## 7. 结论与被推翻的假设

| 我的假设 | 实测/事实 |
|---|---|
| 逐行读是慢的原因 | 连续路径靠切片已到 0.64 µs/row；**分散路径的瓶颈是跨 11 个文件** |
| 分散读取可优化 | **不可**在 PLE-02 范围内优化 —— 需换布局或预热心 staging（PLE-03） |
| row 靠线性拼接 | **XOR 混合 + 取模**，golden 逐位校准 |
| 129 个 shard | **128 个 shard + 1 个 2 字节 `weight_scale`** |

## 8. 遗留（归入 PLE-03 / Q4-02）

| 项 | 说明 |
|---|---|
| 分散 gather 125 µs | 结构性；需 pinned staging / 预取 / 换布局 |
| 真实 RSS 实测 | 全部为解析计算，未与 `/proc/self/statm` 对照 |
| `pinned_bytes` | 结构支持，值恒 0 |
| 跨 chunk / prefix 恢复 | Q4-02 |
| packed `seq_idx` | 参考实现支持，本层未接 |
| FP8 E4M3 → BF16 数值路径 | 只在测试里解码验证有限性，生产路径未接 |

## 9. 结论

**PLE-02 PASS**，验收三项全部具备：

- **精确 row**：与 PLE-01 golden 逐位相同（16/16），且 16 行分居 16 个 head；
- **Host budget**：`committed`/`touched`/`pinned` 分离，19.07 GiB committed 可拒；
- **双 rank 共享**：registry + reader 计数，第二次 acquire 返回同一对象。

**最有价值的产出是那个"恒定 11 个文件"的实测**：它把 decode 路径的真实成本
从"gather 一次约几十微秒"变成"每步必然跨全部 11 个文件"，这直接定义了 PLE-03
的优化目标，也说明为什么"把表放 host"不能只算容量账。


## 10. 【PLE-03 勘误】第 6 节的数字被后续测量推翻

PLE-03 复查发现我的"优化"方向是错的。当时的 per-shard fancy index
**本身就是瓶颈**：

```
numpy 骨架（argsort/unique/flatnonzero）    84.4 us   ← 纯开销
fancy index 读                             321.5 us
纯逐行标量读                                43.8 us
```

**16 个分散 row 用纯逐行标量切片只要 38.3 us**，而我的实现要 125.5 us。

修正后的实测：

| 形态 | PLE-02 原报告 | 修正后 | 倍数 |
|---|---|---|---|
| 16 分散（decode） | 125.5 µs | **38.3 µs** | 3.3× |
| 16 连续 | 25.5 | **6.4** | 4.0× |
| 256 连续 | 162.9 | **31.5** | 5.2× |
| 1024 连续 | 650.2 | **123.3** | 5.3× |

**第 6 节"优化过一轮，连续 3.0×"的说法作废**：那次"优化"让连续路径变快
但让分散路径（decode 的真实形态）**变慢 3.3 倍**。

修正方案是三条路径按**碎片度**选择（不是按是否有序）：
一段升序 run → 一次切片；完全碎片 → 逐行标量；混合 → 排序后合并 run。

**留下的教训**：我一度以为瓶颈是跨 11 个文件（第 6 节这么写的），
实际上是 numpy  Machinery 的固定开销。**先拆解再优化**，
不要从"结构性的 11 个文件"直接跳到结论。
