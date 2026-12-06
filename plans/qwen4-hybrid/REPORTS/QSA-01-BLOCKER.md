# QSA-01 阻塞分析 — 共享内存几何

状态：**ANALYSIS（非 PASS）** — QSA-01 本身未实现，本报告只判定其阻塞的真实规模
依赖：Q4-04（融合 kernel，未存在）

## 0. 本报告的目的

QSA-01 依赖 Q4-04 的融合 kernel，而后者未存在。此前的记录是：

> KV mma `Br=64,Bc=32` shared = 65536 B 零余量

**这个记录有两处错。** 本报告把共享内存几何算清楚，判定 QSA-01 的阻塞是
"改一个参数"还是"需要架构改造"。

## 1. ★ 更正一：`Br=64,Bc=32` 是 55296 B，不是 65536 B

逐项（读自 `schedule.cuh:33-43`）：

| 项 | 公式 | 64×32 |
|---|---|---|
| `kQBytes` | `Q*256` | 16,384 |
| `kQScaleBytes` | `Q*4*4` | 1,024 |
| `kKBytes` | `K*256` | 8,192 |
| `kVBytes` | `K*256` | 8,192 |
| `kVStageBytes` | `K*256*2` | 16,384 |
| `kPBytes` | `Q*K*2` | 4,096 |
| `kScaleBytes` | `2*K*4*2` | 512 |
| `kStatsBytes` | `2*Q*4` | 512 |
| **合计** | | **55,296 B = 54 KiB** |

**余量 10,240 B。**

**65536 是设备上限，不是该 kernel 的用量。** 把两者混为一谈，让一个能放下的配置看起来像是失败的原因。

## 2. ★ 更正二：真正失败的是**所有 `KeyTile=64`**

| Q | K | 总字节 | vs 64 KiB |
|---|---|---|---|
| 16 | 32 | 38,784 | ok |
| 32 | 32 | 44,288 | ok |
| **64** | **32** | **55,296** | **ok（余 10240）** |
| 16 | 64 | 73,088 | **FAIL −7552** |
| 32 | 64 | 79,616 | **FAIL −14080** |
| 64 | 64 | 92,672 | **FAIL −27136** |

**约束在 `Bc` 上，不在 `Br` 上。** `Bc=32` 在**所有** query tile 下都能放下。

## 3. 设备上限是**实测**的

```
device 0: optin shared = 65536 B (64 KiB), SM 7.5
device 1: optin shared = 65536 B (64 KiB), SM 7.5
```

**SM75 (Turing) 的 `cudaDevAttrMaxSharedMemoryPerBlockOptin` = 65536。**

而头文件里的 `static_assert(kSharedBytes <= 99 * 1024)` 是**编译期合理性边界，不是硬件上限**。
介于两者之间的 kernel **编译通过、在 `cudaFuncSetAttribute` 时才失败** ——
这正是 14 个测试的报错：

```
cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes) failed: cudaErrorInvalidValue
```

**两个上限必须分开记**：99 KiB 是编译期断言，64 KiB 是 Turing 硬件。

## 4. 两个 schedule 差**三项**，不是一项

`Int8VectorWarpSchedule` 的注释写 "eliminates its shared tile"，但三项都不同：

| 项 | Tiled | Warp |
|---|---|---|
| P tile | `Q*K*2` **有** | **无**（留在 MMA fragment）|
| `kScaleBytes` | `2*K*4*2` | `2*K*2` |
| `kStatsBytes` | `2*Q*4` **有** | **无** |

差异分解（Q=64,K=32）：
```
P = 4096  +  scale 差 (512−128) = 384  +  stats = 512   →  4992
```
实测 `tiled − warp = 55296 − 50304 = 4992` ✓

**我第一版只减了 P，算出差 4096，错。** 三处都减才对上。

## 5. 可行配置全集（4 个）

| schedule | Q | K | 字节 | 余量 |
|---|---|---|---|---|
| tiled | 16 | 32 | 38,784 | 26,752 |
| tiled | 32 | 32 | 44,288 | 21,248 |
| **tiled** | **64** | **32** | **55,296** | **10,240** |
| warp | 64 | 32 | 50,304 | 15,232 |

**`warp Q=128, K=32` 是 67,712 B，超 2,176 B** —— warp schedule 不是免费的，它把 query tile 的余量吃掉了。

## 6. 结论：阻塞是"改一个参数"，不是架构改造

| 问题 | 判定 |
|---|---|
| `Bc=32` 能放下？ | **能，余 10240 B** |
| 需要重写 tile 结构？ | **不需要** |
| 需要减小 query tile？ | **不需要**启用的 64×32 已可行 |
| 阻塞 14 个测试的原因 | 某些路径用了 `K=64`，需降到 `K=32` |
| 修改规模 | **一个模板参数** |

**因此 QSA-01 的阻塞被显著缩小**：不是"65536 B 零余量的硬墙"，
而是"若干调用点传了 `KeyTile=64`，改成 32 即可"。

## 7. ★ 我差点记录的假 bug

第一版读到 `launch.h:29` 的 `static std::uint64_t configured_mask = 0;`，
判断这是"**不同 kernel 共享同一 mask**，第一个设了后续跳过"。

**错。** 该 static 在**函数模板**内，模板参数是 `<int Bytes, auto Kernel, bool AlwaysDynamic>`，
**每个组合一份独立的 mask**，不存在共享。

真实原因是**请求字节数超过设备上限**，仅此而已。已写成断言固定，防止重新误诊。

## 8. 遗留

| 项 | 说明 |
|---|---|
| **QSA-01 本体未实现** | 本报告只是几何判定 |
| 14 个失败测试的具体调用点 | 需逐个定位哪个 dispatch 传了 `K=64` |
| `Bi=96/128 KiB` 的低端 GPU | SM80+ 可以，SM75 不行；不是本机问题 |
| warp schedule 的 `Q=128` | 67,712 B 超限 2,176；需其他手段 |
| 融合 kernel | QSA-01 的真正前置，未存在 |
