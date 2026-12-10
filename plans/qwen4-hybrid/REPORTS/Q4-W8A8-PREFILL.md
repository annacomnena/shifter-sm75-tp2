# Qwen4 layer-0 主投影 W8A8 TP1/TP2 性能、误差与校准报告

日期：2026-12-10

设备：两张 RTX 2080 Ti，SM75，NV2 直连，TP2

输入规模：T=512

测试对象：Qwen4 layer-0 GDN QKV+Z、GDN out，以及 layer-3
Attention Q/K/gate/V、Attention out

## 结论

四个主投影的 W8A8 在 TP1 T=512 大 M 路径上实测约 5.6×–8.7×加速，
TP2 production 四投影实测约 5.7×–7.7×。
BF16 和 W8A8 均按同一次进程、同一输入和同一输出 workspace 测量，中位数
来自 3 次独立运行，加速比优先使用每次运行内 BF16/W8A8 配对比值的中位数。

TP1 plain W8A8 相对 BF16 的 relL2 为 1.29%–2.56%。加入 H512 signed
Hadamard rotation 后降为 0.74%–1.48%。TP2 plain 为 1.28%–2.41%，
H512 为 0.72%–1.15%。同一测试包中的 W8A8 总时间没有明显退化。H512
是当前无需重训、无需校准集就能显著降低误差的首选权重版本。

可以不重新训练就加入输出校准值。以真实 prompt 的前 256 个 token 拟合逐输出
通道 bias，后 256 个 token 留出，H512 四个投影的留出 relL2 分别为
0.7006%、1.1045%、1.1261%、1.4446%。QKV 的收益只有约 1.3%–1.5% 相对
下降，两个 out 投影分别下降 15.35% 和 2.84%。

activation scale 的最有效改进是 per-token、每 K 段一个 scale。H512 下把
K 从整行改为 K=128 后，四个投影的 CPU 等价错误由 0.7293% / 1.1552% /
1.2929% / 1.4944% 降到 0.6564% / 1.0340% / 1.0743% / 1.3175%。
K=512 已获得大部分收益。这些是确定 scale 和数值上限的实验，新的
INT32-partial GPU kernel 及其端到端时间尚未实现。

layer-0 四个主投影的 TP2 production 内层路径已经完成两个 rank 的全量验收。
完整模型调用中的 `AllowA8` policy 接线仍待批量权重更新。GDN 使用
`[4096,2048]` 输出组，Attention 使用
`[2048,256,2048,256]`。plain 与 H512 的完整 parent 和两个 rank-local
输出都对 CPU BF16 参考通过，`M=512` trace 确实进入 INT8 MMA。

旧报告中的 158%/312% 等 TP2 误差来自验收探针读错 object、分组与 production
不一致以及只抽样前 8 行，没有证据支持它们属于 runtime 切片或 W8 kernel
错误。本轮修复了
探针和验收后，production split 输出与 CPU INT8 replay 的 relL2 为
0.054%–0.088%，out 本地 GEMM 与 replay 的差为 0.035%–0.097%。剩余
out 合并误差来自每个 rank 本地写回 BF16 后再次 peer-sum 并舍入，不能把它
当作 GEMM 误差。

当前完成的是单层、四投影、TP2 的闭环，尚不能把四项局部加速写成完整 40 层
prefill 加速。完整 logits/KL、40 层批量转换和长前缀性能仍未验证。

## 1. 测试口径

激活来源：

- 两个 QKV 投影使用真实 layer-0 HC 输出
  `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-real-layer0-hc-t512.npy`。
- GDN out 使用官方
  `Qwen4MoeTextGatedDeltaNet.forward` 捕获的真实 `out_proj` 输入。
- Attention out 使用官方 `Qwen4MoeTextAttention.forward` 捕获的真实
  `o_proj` 输入。QSA indexer、compression mask、M-RoPE、sparse attention
  和 output gate 均执行。实测 indexer 输出为 `[1,512,2051]`，
  每 query 可见 1–512 个位置，唯一选中位置为 512。

计时函数包含一次完整 operator 调用，覆盖输入转换、activation A8
量化、权重访问、INT8 MMA、outlier correction、输出 scale 和 BF16 写回。
每个 case 先 warmup 3 次，再取 7 次测量的中位数。BF16 与 W8A8 共用 operator
入口和 BF16 输出形状。TP2 的一次 wall 测量并发执行两个 rank，rank-local
event 则分别记录。split 的 BF16 与 W8 都走 production `linear_split`，out
的 BF16 与 W8 都走 production `linear` 和 `p2p_sum_contribution_bf16`。

严格验收不只是比较 GPU 与去量化后的理想矩阵。CPU replay 使用权重原始 INT8
codes、每 128 行 `co`、逐 K channel `ci`、per-token 动态 A8 scale、
六倍 RMS outlier protection、INT32 点积和一次 BF16 finish。H512 还在
BF16 边界执行 signed Hadamard。两个 rank 的 local GEMM、local payload 到
parent 的映射、完整 merged parent 及 out peer-sum 后的两个输出均参与检查。

历史字段 `fp16_ms` 在早期结果中实际重复 W8A16 时间，不能解释为纯 FP16
权重 GEMM。最新 JSON 已把该字段置空。本报告的加速基线全部使用 BF16，
不把旧的 `fp16_ms` 混入结果。

## 2. 四投影端到端时间与 BF16 数值差

BF16、W8A8 两列分别是三次独立运行中位时间。加速比列是三次运行内
`BF16_ms / W8A8_ms` 的中位数。

| 投影与权重 | BF16 ms | W8A8 ms | 配对加速 | vs BF16 relL2 | max abs |
|---|---:|---:|---:|---:|---:|
| plain GDN QKV+Z | 4.0060 | 0.4610 | 8.684× | 1.2899% | 2.3125 |
| plain GDN out | 1.0701 | 0.1651 | 6.474× | 2.5611% | 0.1543 |
| plain Attention QKV | 2.2151 | 0.3962 | 5.624× | 1.9932% | 0.9063 |
| plain Attention out | 1.0686 | 0.1572 | 6.816× | 2.2997% | 0.4785 |
| H512 GDN QKV+Z | 3.5410 | 0.4651 | 7.613× | 0.7362% | 0.3125 |
| H512 GDN out | 1.0751 | 0.1637 | 6.606× | 1.3016% | 0.0508 |
| H512 Attention QKV | 2.2091 | 0.3972 | 5.561× | 1.1656% | 0.2500 |
| H512 Attention out | 1.0700 | 0.1629 | 6.568× | 1.4812% | 0.1719 |

plain Attention QKV 有一次 W8A8 测量为 0.719456 ms，另外两次为
0.396160 / 0.389792 ms。该异常保留在结果中，中位数和配对加速比按三次运行
计算。两次独立重跑中该 route 均未复现异常。

TP1 T=512 的 W8A8 workspace 如下，plain 和 H512 相同。TP2 使用第 7 节的
一半宽度本地权重和相应 workspace。

| 投影 | workspace bytes |
|---|---:|
| GDN QKV+Z | 58,991,104 |
| Attention QKV | 48,775,680 |
| GDN out | 23,204,352 |
| Attention out | 23,204,352 |

trace 中实际出现了下列 INT8 MMA 外层形状，证明结果不是 A16 fallback：

```text
GDN QKV  [512,8192,2048] + [512,4096,2048]
Attention [512,4096,2048] + [512,512,2048]
          [512,4096,2048] + [512,512,2048]
GDN out  [512,2048,4096]
Attention out [512,2048,4096]
```

## 3. 单次 W8A8 内部 GPU 阶段

使用 plain artifact 与 NVTX 标记的单次 `AllowA8` 调用。每次先完整执行一次
warmup，再记录一个隔离调用。下列值是 NVTX 范围内的 kernel GPU duration，
单位为 µs。INT8 GEMM 列只统计两个 CUTLASS MMA kernel，
`pquant_s8_blas_finish` 单独列在 finish 列。

| 投影 | A8 量化 | CUTLASS INT8 GEMM | weight transpose | interleaved finish | kernel 合计 |
|---|---:|---:|---:|---:|---:|
| GDN QKV+Z | 35.709 | 229.608 | 139.153 | 84.664 | 489.134 |
| GDN out | 36.765 | 80.248 | 42.588 | 31.004 | 190.605 |
| Attention QKV | 63.450 | 225.512 | 98.390 | 64.313 | 451.665 |
| Attention out | 36.413 | 80.504 | 42.555 | 20.158 | 179.630 |

表中 CUTLASS GEMM 和 kernel 合计来自同一 NVTX range 的 CUDA kernel 记录。
最初的生成脚本把 `pquant_s8_blas_finish` 同时算入 GEMM 与 finish 两列，现已
去重。SQLite range 总跨度为 670.587 / 536.551 / 495.349 / 218.104 µs，
包含 Python/NVTX 提交开销，也不等于 CUDA event 总时间。最终性能结论使用
无 profiler 的第 2 节 benchmark。

NVTX 内的 CUDA event 总时间分别为 497.888 / 199.008 / 473.536 /
198.240 µs。profiler 插桩改变了部分阶段的绝对时间，不能用 profiler 合计
替代无 profiler 的 benchmark。

`transpose_s8` 在每次调用中重新转置权重，占两个大 QKV range 内 kernel GPU
时间的 28.4% 和 21.8%。这是当前最直接的优化点。按 weight format/codec
预先打包转置平面，或缓存第一次调用生成的平面，可以避免重复的全局内存读写。

`SHIFTER_A8_TRANSPOSE_PLANE=0` A/B 中，H512 的数值和 H512 调用总时间改善：

| H512 投影 | transpose 开 ms | transpose 关 ms | 下降 |
|---|---:|---:|---:|
| GDN QKV+Z | 0.4651 | 0.3251 | 30.1% |
| GDN out | 0.1637 | 0.1234 | 24.6% |
| Attention QKV | 0.3972 | 0.2988 | 24.8% |
| Attention out | 0.1629 | 0.1278 | 21.6% |

关闭 transpose 的 H512 W8A8 relL2 分别为 0.7362% / 1.3016% /
1.1656% / 1.4812%，与开启时一致。

同一开关不能作为全局 production 默认。plain GDN QKV 和 Attention QKV 在关闭
transpose 后分别退化到 2.5410 / 1.7158 ms，说明部分 plain route 会改走较慢
fallback。后续应按 layout/codec 选择预打包版本，并逐 route 验证数值与 trace。

## 4. W8 artifact 与 Hadamard rotation

两个独立 artifact 均从官方 FP8 checkpoint 的 BF16 非专家主投影读取，使用
Shifter `int8-channel-v1`、CPU 拟合、4 次 iteration。Attention 从官方
`q_proj` 中按 `[4096,256]` 的两两交错 256-channel 顺序拆出 Q 和 gate，
再组装为 Q/K/gate/V。专家 W4/W5、PLE、MTP、router 和控制投影未改动。

| 权重 | shape | plain relL2 | H512 relL2 | plain payload B | H512 payload B |
|---|---:|---:|---:|---:|---:|
| GDN QKV+Z | 12288×2048 | 1.8043% | 0.8218% | 25,583,616 | 25,587,712 |
| GDN out | 2048×4096 | 2.5144% | 1.0090% | 8,523,776 | 8,531,968 |
| Attention QKV | 9216×2048 | 1.6786% | 0.8219% | 19,187,712 | 19,191,808 |
| Attention out | 2048×4096 | 1.9723% | 0.9602% | 8,523,776 | 8,531,968 |

H512 同时把权重重建和端到端输出误差降低。端到端 relL2 相对下降为
GDN QKV+Z 42.9%、GDN out 49.2%、Attention QKV 41.5%、Attention out
35.6%。H512 是 signed Hadamard rotation，运行时先对 activation 应用同一组
符号，再使用现有 INT8 MMA 和 inverse signed transform。它不需要 Basalt 或
activation calibration set。量化 codes 因此不会与 Basalt 的 `amax/127`
版本逐位一致。

artifact 路径与 SHA256：

| artifact | SHA256 |
|---|---|
| `qwen4-l0-main-w8-plain.shiftr` | `bef18559714fc5131fc39471c54866b89515a3677b14952cb24c6581dd6e8f2e` |
| `qwen4-l0-main-w8-h512.shiftr` | `f4030e6660566f70552d27066305e33d40caebb383f1660380aeb5d5312bb235` |
| `qwen4-l0-w8a8-verification.shiftr` | `064d0f803f712167e0191ac3d8b388da3376f8e9661c1c5305f6c29de94bc1b0` |

测试 extension 重新编译后的 SHA256 为
`691050128e52a1245eadacff6d31bc9644dfeb832337b9d8e158941ced52a878`。
用重新编译的 extension 做 H512 GDN QKV+Z 单次 smoke measurement，得到
BF16 4.00384 ms、W8A8 0.492256 ms，relL2 仍为 0.7362%，确认编译和测试
入口可复跑。

## 5. 不重训添加校准值

校准定义为一个真实 prompt 的 T=512 输入，前 256 token 拟合，后 256 token
完全留出。参考是原 BF16 权重 projection，候选保留动态 per-token A8、W8
channel code、输出 scale 和最终 BF16 rounding。

### 5.1 output bias

bias 定义为校准 token 上 `BF16 reference - W8A8 candidate` 的每输出通道均值。
它可以在 W8A8 finish 后、最终 BF16 rounding 前加入。

| 权重与投影 | 校准前 relL2 | bias 后 relL2 | 相对下降 |
|---|---:|---:|---:|
| plain GDN QKV+Z | 1.3507% | 1.3201% | 2.27% |
| plain Attention QKV | 2.1290% | 2.0852% | 2.06% |
| plain GDN out | 4.6722% | 4.3432% | 7.04% |
| plain Attention out | 2.7534% | 2.6624% | 3.30% |
| H512 GDN QKV+Z | 0.7101% | 0.7006% | 1.34% |
| H512 Attention QKV | 1.1430% | 1.1261% | 1.48% |
| H512 GDN out | 1.3048% | 1.1045% | 15.35% |
| H512 Attention out | 1.4868% | 1.4446% | 2.84% |

### 5.2 affine 与 static clipping

per-channel `alpha*y+bias` 中的 `alpha` 接近 1，实测范围主要是
0.9676–1.0257。只加 scale 会使 QKV 留出误差变大，scale+bias 也未胜过单独
bias。

固定 activation clipping factor 候选为
`0.75/0.8125/0.875/0.9375/0.96875/1.0`。plain GDN、H512 GDN 和 H512
Attention 都由训练集选择 1.0。plain Attention 训练集选择 0.96875，但留出
误差反而从 2.1290% 变为 2.1491%。现有 A8 已使用 per-token 动态 amax，并带
outlier protection，静态缩小 scale 没有稳定的泛化收益。

### 5.3 落地方式

不重训可以加入 bias，但这属于对固定 activation 集的离线校准，并不证明能
泛化到所有 prompt。当前 artifact schema 没有 calibration field，
`TensorSpec` 不携带独立 bias，W8 split 调用也没有 calibration bias 参数。
要落地需要：

1. 在 artifact 或 companion tensor 中保存每个投影的 BF16/FP16
   `[out_features]` bias。
2. artifact reader、W8 dispatch 和 INT8 finish epilogue 接受该 companion。
3. 在最终 BF16 rounding 前应用 `alpha * projected + bias`。

现有 runtime 更适合先接 bias-only。affine 的额外参数和收益不成比例。
如果 target 是进一步降低 activation 量化误差，K 分组 scale 比 output affine
更有效。

## 6. activation scale 粒度与 Hadamard

下表保持 W8 codes、per-output-row weight scale 和 BF16 rounding，仅改变
activation scale 覆盖的 K 宽度。A8 永远是 per-token 动态计算，不写进权重
文件。`K=full` 指当前整行 scale，`K=512/128` 指每个 token 每个 K 段一个
scale。

| 投影 | 粒度 | plain relL2 | H512 relL2 |
|---|---|---:|---:|
| GDN QKV+Z | K=2048 | 1.4043% | 0.7293% |
| GDN QKV+Z | K=512 | 1.3182% | 0.6907% |
| GDN QKV+Z | K=128 | 1.2318% | 0.6564% |
| Attention QKV | K=2048 | 2.1941% | 1.1552% |
| Attention QKV | K=512 | 2.0306% | 1.0962% |
| Attention QKV | K=128 | 1.8916% | 1.0340% |
| GDN out | K=4096 | 4.6310% | 1.2929% |
| GDN out | K=512 | 3.1365% | 1.1105% |
| GDN out | K=128 | 2.6361% | 1.0743% |
| Attention out | K=4096 | 2.5088% | 1.4944% |
| Attention out | K=512 | 2.3826% | 1.3752% |
| Attention out | K=128 | 2.3273% | 1.3175% |

本表是 CPU 等价实验，误差与第 2 节 GPU W8A8 不完全相同。GPU 路径还执行
outlier correction。

K=128 相对整行在 H512 下降低 9.99% / 10.49% / 16.91% / 23.07%。
收益最大的是 GDN out。K=512 已得到大部分收益，比 K=128 少一次或数次
partial-sum 处理。

当前 `pquant_s8_blas` 对完整 K 做一次 MMA，finish 只乘一个每 token scale。
K 分段 scale 不能只增加 lookup，因为不同 K 段的 INT32 partial 必须分别乘
自己的 scale 再相加。可实现方案是按 K 段启动 MMA 并累计 INT32/FP32 partial，
或在主循环内按 K tile 累计并应用段 scale。两者都需要新 workspace 和
finish kernel，且会增加 launch 或 normalization 流量。

H512 的 weight input scale 在全行共享。实验中的
`pre-rotation-token` 是每 token 一行 scale，误差与当前 K=full H512 完全相同。
因此不需要为了逐 token H512 scale 重写权重格式。真正产生收益的是缩小
activation scale 覆盖的 K 宽度。

## 7. TP2 production 内层路径验收

TP2 split dispatch 已补两个 production shape：

| parent | rank-local shape | 输出 segments |
|---|---|---|
| GDN QKV+Z | 6144×2048 | 4096, 2048 |
| Attention Q/K/gate/V | 4608×2048 | 2048, 256, 2048, 256 |

`pquant_split` 也补了对应 segment 输出组装。六次正式运行通过 production
native `linear_split` / `linear` 与 `p2p_sum_contribution_bf16` 入口，
在探针中显式选择 `AllowA8`。完整模型 policy 接线尚未完成。

TP2 T=512 workspace：

| 投影 | workspace bytes |
|---|---:|
| GDN QKV+Z | 32,641,536 |
| Attention QKV | 26,350,080 |
| GDN out | 15,864,320 |
| Attention out | 15,864,320 |

plain 与 H512 的 smoke trace 都出现以下 INT8 MMA：

```text
S8GEMM 512 6144 2048 2
S8GEMM 512 4608 2048 2
S8GEMM 512 2048 2048 2
```

三次正式运行使用 `warmups=3`、`repeats=7`。BF16、W8 是三次运行中位
wall 时间，加速比是三次运行内配对比值的中位数：

| 权重与投影 | BF16 ms | W8A8 ms | 配对加速 | merged vs BF16 relL2 |
|---|---:|---:|---:|---:|
| plain GDN QKV+Z | 3.107844 | 0.447826 | 6.894× | 1.27894% |
| plain Attention QKV | 3.000930 | 0.388452 | 7.723× | 1.98640% |
| plain GDN out | 2.078157 | 0.347094 | 5.966× | 2.41244% |
| plain Attention out | 1.951445 | 0.322283 | 6.047× | 1.93483% |
| H512 GDN QKV+Z | 3.119408 | 0.462235 | 6.738× | 0.71806% |
| H512 Attention QKV | 3.012782 | 0.411012 | 7.508× | 1.15385% |
| H512 GDN out | 2.180685 | 0.368488 | 5.715× | 0.93001% |
| H512 Attention out | 2.027575 | 0.339734 | 5.968× | 0.95784% |

这里的 out 时间是两次 local GEMM 加 peer-sum 的 production 调用总 wall。
它仍然只代表一个测试调用，不能把 5.7×–7.7× 直接乘成 40 层 prefill 加速。

两个 rank 的 W8 split event 时间接近。GDN 为
0.295/0.299 ms（plain）和 0.294/0.301 ms（H512），Attention QKV 为
0.260/0.269 ms 和 0.272/0.277 ms。未出现一个 rank 明显等待另一个 rank
完成切片的失衡。

out 的 P2P reduction 单独计时后，占 production 总 wall 的
48.0%–52.5%。plain GDN/Attention out 的 P2P wall 为
0.1733/0.1630 ms，H512 为 0.1769/0.1723 ms。去掉这段 P2P 后的本地
W8 GEMM wall 为 0.1452–0.1916 ms。P2P 是当前 out TP2 路径的主要时间
组成部分，下一轮优化应优先处理 reduction 的 BF16 本地写回和再次通信。

### 7.1 数值归因

split 两个 parent 的完整 merged W8 输出相对 raw INT8 CPU replay：

| 权重 | GDN QKV+Z | Attention QKV |
|---|---:|---:|
| plain | 0.0545% | 0.0694% |
| H512 | 0.0674% | 0.0884% |

每个 rank 与 replay 的差也在这个范围内。local W8 权重 payload 与完整 parent
逐段 dequant 后完全相等，signs 也逐元素相等。BF16 merged 与本轮 common
oracle 的差为 0.16582% / 0.16596%，这一点来自 BF16 split 的本地 GEMM 和
舍入，不能算成 INT8 切片误差。

两个 out 的 rank-local W8 GEMM 相对 replay：

| 权重 | GDN out rank 0/1 | Attention out rank 0/1 |
|---|---:|---:|
| plain | 0.0441% / 0.0349% | 0.0472% / 0.0587% |
| H512 | 0.0715% / 0.0750% | 0.0752% / 0.0966% |

两个 rank 的完整 peer-sum 输出与原 BF16 的区别另行记录。只看 peer-sum 把
两个已经 BF16 舍入的 local 结果再次舍入的差别，plain 为 GDN 1.4522%、
Attention 1.2869%，H512 为 0.8765%、1.0186%。这解释了 out 最终 merged
相对 replay 的额外误差。runtime reduction 输出的数值与把它作用在已保存的
两个 local W8 输出上的结果一致。

plain 的六倍 RMS outlier protection 实际被触发，每 token 最多
13/17 个保护项。H512 在本输入上通常为 0 个，只有 Attention out 每个 rank
各 3 个。CPU replay 已包含这些保护项。H512 signed Hadamard 在 BF16
边界后执行，不能换成普通 float32 Hadamard 验收。

### 7.2 Xid 与修复

一次早期 H512 smoke 在两张卡上各触发了 Xid 31。根因是测试探针错误地把
host `install_rotation()` 指针覆盖到 GPU sliced parent，`native_weight()`
已经正确设置 GPU signs 时又被这次覆盖破坏。修复后重新编译，保留已知根因
清理 trip。随后 plain/H512 smoke 和本轮六次正式运行均记录为
`new: 0`。两个 rank 的全量输出在进程内完成比较，raw JSON 保留数值摘要、
trace、workspace 和 CPU replay 统计；矩阵本体未落盘，以控制临时证据占用。
不需要再拿旧的 158%/312% 作为 runtime 结论。

| 尚未完成 | 状态 |
|---|---|
| 完整模型 `AllowA8` policy 与主投影接线 | 未完成 |
| 40 层批量 W8 artifact | 未完成 |
| 完整 layer-0 / 40 层 logits 与 KL | 未完成 |
| 长前缀和多 prompt 泛化 | 未完成 |
| K 分段 A8 scale GPU kernel | 未实现性能 |
| output bias companion 落地 | schema/runtime 尚未接入 |

## 8. 建议的下一轮

1. 采用 H512 四个主投影作为首个候选版本。它无需 activation calibration，
   在本轮 TP2 输入上降低数值误差，总 wall 未出现系统性退化。
2. 把已经通过的内层 `AllowA8` 路径接回完整 artifact 的 production policy，
   批量生成 40 层四个主投影对象，并保持未改 expert W4/W5、PLE、MTP、router
   和控制投影的现有 payload。
3. 为 H512 预打包或缓存 `transpose_s8` 平面。实测本地 TP1 可减少约
   22%–30% 的投影总时间，但必须先按 route 验证，不能直接关闭全局 transpose。
4. 如果 activation scale 是主要误差来源，实现 K=512 分段 scale 的 partial
   kernel，再做端到端时间。K=128 的额外收益较小，成本更高。
5. output bias 只适合作为最后的小幅修正。优先 H512 和 K 分段 scale。
6. 完成 40 层 T=1887 的 native/wall、logits、KL，以及当前构建的
   HTTP C=1/2/4/8 测试。
7. 两个 out 投影的 P2P reduction 已占总 wall 的约 48%–52%。先用
   Nsight 单独 profile `p2p_sum_contribution_bf16`，再评估减少本地 BF16
   写回、合并通讯或直接 FP32/INT32 对端累加能否降低这段固定开销。

## 9. 限制

- 当前严格数值对照是一个真实 prompt 的 T=512，不能代表多 prompt 或长前缀
  泛化。
- out 投影使用 layer 3 的真实 Attention 输入，但没有把 layer-0 与 layer-3
  组装成完整模型前向。
- 尚未执行 40 层 logits/KL，不能把单层 projection 的 5.6×–8.7×加速直接乘成
  完整 prefill 加速。
- K=512/K=128 已有数值结果，没有对应 GPU kernel 性能。
- 本轮验收对象是 layer-0 直连四投影，不是完整 layer-0 组装前向。out 的输入
  来自真实 layer-3 Attention capture，Attention 权重也来自 layer 3。
- 旧的 `fp16_ms` 是 W8A16 alias，本轮没有可报告的纯 FP16 runtime 路径。
- bias/affine 的留出集只有同一 prompt 的后半段，存在 prompt-level 过拟合
  风险。

## 10. 证据与复现

最终 benchmark：

- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-w8a8-four-projection-qsa-t512.json`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-w8a8-four-projection-qsa-t512-final.json`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-w8a8-four-projection-qsa-t512-run2.json`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-w8a8-four-projection-qsa-transpose-off-t512.json`

TP2 production：

- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-tp2-production-plain-final-run1.json`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-tp2-production-plain-final-run2.json`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-tp2-production-plain-final-run3.json`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-tp2-production-h512-final-run1.json`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-tp2-production-h512-final-run2.json`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-tp2-production-h512-final-run3.json`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-tp2-production-plain-smoke-outlier-run1.json`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-tp2-production-plain-smoke-outlier-run1.log`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-tp2-production-h512-smoke-outlier-run1.json`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-tp2-production-h512-smoke-outlier-run1.log`

阶段 profile：

- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-w8a8-stages-qsa-t512-summary.json`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-w8a8-stages-qsa-t512.json`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-w8a8-stages-qsa-t512.nsys-rep`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-w8a8-stages-qsa-t512.sqlite`

校准与 scale：

- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-output-bias-qsa-t512.json`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-output-bias-qsa-t512.log`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-activation-scale-qsa-t512.json`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-activation-scale-qsa-t512.log`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-affine-calibration.json`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-l0-clipping-calibration.json`

真实输入与 artifact：

- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-real-layer0-hc-t512.npy`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-layer0-gdn-core-qsa-t512.npy`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4-layer3-attn-core-qsa-t512.npy`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/qwen4-l0-main-w8-plain.shiftr`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/qwen4-l0-main-w8-h512.shiftr`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/qwen4-l0-w8a8-verification.shiftr`

测试源码：

- `tools/quantization/qwen4_l0_core_activations.py`
- `tools/quantization/qwen4_l0_main_w8_probe.py`
- `tools/quantization/build_qwen4_l0_verification_artifact.py`
- `tools/quantization/run_qwen4_l0_w8a8_verification.py`
- `tools/quantization/run_qwen4_l0_w8a8_stages.py`
- `tools/quantization/qwen4_l0_calibration_study.py`
- `tools/quantization/qwen4_l0_activation_scale_study.py`
- `tools/quantization/run_qwen4_l0_tp2_production.py`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4_tp2_production_probe.cpp`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4_w8a8_complete_probe.cpp`

测试 extension 的编译命令如下。编译后已有 JSON 可以用
`run_qwen4_l0_main_w8_timing.py` 或 `run_qwen4_l0_w8a8_stages.py` 复跑。

```bash
mkdir -p .qwen4-w8a8-build
c++ -std=c++20 -O3 -DNDEBUG -shared -fPIC \
  $(python -m pybind11 --includes) \
  -I components/shifter-runtime/src \
  -I build-sm75/cuda/generated \
  -I /usr/local/cuda-13.0/targets/x86_64-linux/include \
  -I components/shifter-quant/include \
  -D SHIFTER_NATIVE_HAS_SM75_CUTLASS=1 \
  -D SHIFTER_NATIVE_HAS_TMA=0 \
  plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4_w8a8_complete_probe.cpp \
  -L build-sm75/cuda/lib \
  -Wl,-rpath,"$PWD/build-sm75/cuda/lib" \
  -lshifter_native_ops -lshifter_native_core -l cudart -l nvToolsExt \
  -o ".qwen4-w8a8-build/_qwen4_w8a8_complete$(python-config --extension-suffix)"
```

TP2 production 探针可用同一编译参数复现。`python-config` 不在该环境的
PATH 中，扩展后缀可读取 `sysconfig.get_config_var("EXT_SUFFIX")`。

```bash
mkdir -p /tmp/qwen4-tp2-prod-build
c++ -std=c++20 -O3 -DNDEBUG -shared -fPIC \
  $(python -m pybind11 --includes) \
  -I components/shifter-runtime/src \
  -I build-sm75/cuda/generated \
  -I /usr/local/cuda-13.0/targets/x86_64-linux/include \
  -I components/shifter-quant/include \
  -D SHIFTER_NATIVE_HAS_SM75_CUTLASS=1 \
  -D SHIFTER_NATIVE_HAS_TMA=0 \
  plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw/qwen4_tp2_production_probe.cpp \
  -L build-sm75/cuda/lib \
  -Wl,-rpath,"$PWD/build-sm75/cuda/lib" \
  -lshifter_native_ops -lshifter_native_core -l cudart -l nvToolsExt \
  -o /tmp/qwen4-tp2-prod-build/_qwen4_tp2_production$(python - <<'PY'
import sysconfig
print(sysconfig.get_config_var("EXT_SUFFIX"))
PY
)
```

strict replay smoke 的命令如下。`--output` 必须指向新路径：

```bash
PYTHONPATH=tools/quantization tools/safe_run.sh --timeout 300 \
  "qwen4 TP2 strict replay smoke" \
  env PYTHONPATH=tools/quantization SHIFTER_S8_TRACE=1 \
  python tools/quantization/run_qwen4_l0_tp2_production.py \
    --probe /tmp/qwen4-tp2-prod-build/_qwen4_tp2_production*.so \
    --warmups 1 --repeats 1 \
    --output /tmp/qwen4-tp2-smoke.json
```

本轮临时 extension、构建目录、旧 smoke 和 Python 缓存已清理。报告保留源码、
编译/运行命令、正式 artifact、六份 final raw 结果、带 trace 的两份 smoke、
Nsight profile 和输入矩阵。
