# PERF-03 — SM75 小 M BF16 投影分派（MTP 窗口提速）

日期：2026-12-09
设备：2 × NVIDIA GeForce RTX 2080 Ti（sm_75，68 SM/卡）
运行时：SM75 CUDA build（`CMAKE_CUDA_ARCHITECTURES=75-real`），TP2 eager，
`graphs=false`，完整 40 层 `models/Qwen4-35B-A3B-Shifter-W4W5.shiftr`，
prefill 16 token 后测量宽度 1–8 的连续窗口，不计算 LM head。

## 结论

此前 `MTP` 窗口在 `M=2` 时从 `13.70 ms` 跳到 `125.51 ms`，根因是
`cublasGemmEx` 在 SM75 上没有 BF16 Tensor Core：`M=1` 走手写 `gemvx`，`M>=2`
退回 MAGMA SIMT BF16 GEMM，而 `qwen4_hc_mix` 的 `N=256/N=4/K=8192` 瘦长矩阵与
TP2 分片后的 `N=4096/N=256` 投影只启动 1–64 个 CTA，整窗 95.3% 的时间花在
`magma_sgemmEx_kernel`。

本轮把 `T<=8` 的注册形状改为“一次读权重、按 token 批量复用”的 SIMT 收缩
（`T=1` 仍用 GEMV，HC 的 `T>8` 用 sliced-K MMA / portable MMA），并补齐 TP2
分片形状。结果：

| 窗口 token 数 | 修复前 no-head (ms) | 修复后 no-head (ms) | 倍数 |
| ---: | ---: | ---: | ---: |
| 1 | 13.70 | 11.11 | 0.81× |
| 2 | 125.51 | 12.00 | 10.46× |
| 3 | 128.83 | 13.40 | 9.62× |
| 4 | 132.29 | 14.95 | 8.85× |
| 5 | 133.84 | 16.98 | 7.88× |
| 6 | 131.88 | 18.75 | 7.03× |
| 7 | 134.68 | 19.46 | 6.92× |
| 8 | 136.85 | 20.29 | 6.75× |

`M=2..8` 不再出现断崖：`M=2` 只比 `M=1` 多 0.89 ms。逐窗 `M=2..8` 的增量约
1.2–2.5 ms/token，主要来自 MoE 与 TP2 `p2p_sync`，不再是 BF16 投影。

三次中间测量用于归因：

| 阶段 | M=1 | M=2 | M=3 |
| --- | ---: | ---: | ---: |
| 初始小 M 分派（HC + TP1 形状） | 12.63 | 21.59 | 22.92 |
| 调优 HC batch / 第二刀 BT4/BT8 | 11.62 | 21.12 | 21.49 |
| 补齐 TP2 分片 `4096×2048`、`256×2048` | **11.11** | **12.00** | **13.40** |

（ms，no-head，CUDA event 中位数。）

## 根因

`components/shifter-quant/include/shifter_quant/cuda/blas_gemm.h` 与
`kernels/cuda/linear/projection/bf16/bf16_dispatch.cpp` 的未注册形状统一走
`cublasGemmEx(..., CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)`。SM75
没有 BF16 MMA，`M=1` 命中 `gemvx`/`gemmSN_TN`；`M>=2` 落到
`magma_sgemmEx_kernel`（64×16 tile，无 split-K）：

| 调用 | 形状 (N,K) | 修复前 grid | 修复前单次 |
| --- | --- | ---: | ---: |
| HC down | 256, 8192 | 4×1×1 | ~615 us |
| HC block inject（FP32） | 4, 8192 | 1×1×1 | 510–770 us |
| QSA k/v（TP2 分片） | 256, 2048 | 4×1×1 | ~162 us |
| GDN in_proj（TP2 分片） | 4096, 2048 | 64×1×1 | ~178 us |

68 SM 上只开 1–4 个 CTA 时，带宽与单 CTA SIMT 串行都严重欠饱和；`M=2` 与
`M=3` 落在同一 tile，所以 `w=2` 和 `w=3` 几乎同价。

## 修复

### 1. 新增小 M 形状（`rtx5090/shapes`，SM75 同样编译）

| 形状 (N,K) | T=1 | T<=4 | T<=8 | T>8 |
| --- | --- | --- | --- | --- |
| `256×8192` HC down | GEMV | SIMT BT4 | SIMT BT4 | sliced-K MMA (T<=64/128) → MMA |
| `8192×256` HC up | GEMV | SIMT BT4 | SIMT BT4 | sliced-K MMA (T<=16/64) → MMA |
| `4×8192` HC inject (FP32) | GEMV | SIMT BT4 | SIMT BT4 | row-tail sliced-K MMA → row-tail MMA |
| `12288/9216/8192/4096/2048×2048`、`2048×4096`、`640/64/257/4096/256×2048` | GEMV | SIMT BT4 | SIMT BT8 | 保持原 cuBLAS |

SIMT schedule 为 8 warp/CTA；每行由 2 或 8 个 warp 切 K（`WarpsPerRow`），
一次加载的 weight pack 同时更新 4 或 8 个 token，输出仍以 FP32 归约后写
BF16/FP32。`T>=9` 的 HC 形状改用 sliced-K MMA，避免 prefill 16 又回到
1 CTA 的 MAGMA。

关键点：

- HC 三个形状权重只有 4 MiB/64 KiB，`T<=8` 统一用 `BlockTokens=4`；其余
  2048 宽形状 `T<=4` 用 4-token batch、`T=5..8` 用 8-token batch，避免为
  `M=2` 计算 8 个 token，同时在 `M=5..8` 只读一次大权重。
- HC 三个形状的 launcher 根据 `output.dtype` 选择
  `LinearBf16Output`/`LinearF32Output`；block inject 直接写 FP32 系数，不再
  先写 BF16 再转换。
- HC 三个形状覆盖全 T 区间；其余形状 `T>8` 返回 `nullptr`，由形状表回落到
  原来的 `dense_bf16_head`，prefill 行为不变。

### 2. `bf16_matrix_product` 只对 HC 形状启用新分派

`ops::bf16_matrix_product` 同时服务 HC 和 PLE。PLE 的 `[8192,2048]`、
`[2048,2048]` 投影有 `full` 与 `chunked` 逐位相等的测试契约；如果按 T 切换
归约顺序会破坏该契约。因此 `bf16_matrix_product` 只对
`(4,8192)/(256,8192)/(8192,256)` 使用新选择器，其余形状继续走 cuBLAS。
GDN/QSA/attention/MTP 的 `ops::linear` 仍按注册表获得新内核。

## 验证

全部 GPU 命令均在 `tools/safe_run.sh` 下执行，三次正式运行前后 Xid 均为
`203 -> 203`，无新增 Xid。

### 精确 oracle（新增测试）

`tests/test_qwen4_bf16_small_m_cuda.py` 通过
`tests/native/qwen4_bf16_small_m_probe.cpp` 直接调用 `ops::linear`。输入取
`int(-8..8)/8` 的 dyadic BF16，乘积与 FP32 部分和都精确，整数 oracle 必须与
内核逐位相等。覆盖 13 个形状 × T=1/2/7/8：

```text
52 passed in ~22 s
```

### 现有回归

```text
test_qwen4_bf16_small_m_cuda.py + test_qwen4_hc_ple_cuda.py
+ test_qsa_sparse_attention_cuda.py + test_indexer_cuda.py
+ test_indexer_cache_lifecycle.py    -> 88 passed in 62.81s
test_qwen4_mtp_cuda.py（TP1 eager + TP2 graph, k=2） -> 2 passed in 29.45s
```

`test_qwen4_hc_ple_cuda.py` 现在覆盖 `T=1/7/33/129` 的数值对照与 PLE
full/chunk 逐位相等断言；`T=129` 走 HC 的 sliced-K/row-tail MMA 路径，
说明 `bf16_matrix_product` 的 HC-only 路由没有破坏 PLE 契约。

### 逐形状微基准（单调用，CUDA event，50 次中位数）

| 形状 (N,K) | T=2 (us) | T=8 (us) | 修复前 T=2 (us) |
| --- | ---: | ---: | ---: |
| 256×8192 | 12.2 | 22.5 | ~615 |
| 8192×256 | 11.8 | 22.2 | ~10.5（gemmSN；T=3 时 42） |
| 4×8192 | 4.8 | 5.7 | ~527 |
| 4096×2048 | 35.3 | 54.4 | ~178 |
| 256×2048 | 5.7 | 11.5 | ~162 |
| 12288×2048 | 107.3 | 147.6 | ~179 |
| 9216×2048 | 71.4 | 112.4 | ~160 |
| 2048×4096 | 36.3 | 51.3 | ~163 |
| 640×2048 | 9.8 | 15.6 | ~158 |
| 64×2048 | 4.4 | 6.7 | 同 grid 族 |
| 257×2048 | 7.0 | 11.3 | 同 grid 族 |

### nsys 窗口归因（GPU 0）

40 层 TP2，prefill 16 后对 `M=1/2/3` 的单次 execute 打 NVTX 区间，按
`CUPTI_ACTIVITY_KIND_RUNTIME -> KERNEL` correlation 统计区间内 launch 的
kernel（v3 构建，`/tmp/qwen4-w23-final.nsys-rep`）：

| 类别 | M=1 n/ms | M=2 n/ms | M=3 n/ms |
| --- | ---: | ---: | ---: |
| MAGMA BF16 GEMM | **0 / 0.000** | **0 / 0.000** | **0 / 0.000** |
| BF16 SIMT（新） | 394 / 4.34 | 394 / 4.84 | 394 / 4.92 |
| TP2 p2p sync | 80 / 6.42 | 80 / 5.03 | 80 / 0.64 |
| MoE（含 route/quantize） | 240 / 2.10 | 240 / 2.92 | 240 / 4.30 |
| HC reduce/combine/norm | 240 / 0.82 | 240 / 0.83 | 240 / 0.84 |
| QSA sparse attention | 10 / 0.55 | 10 / 0.55 | 10 / 0.55 |
| GDN recurrence/conv | 90 / 0.38 | 90 / 0.42 | 90 / 0.45 |
| norm | 61 / 0.10 | 61 / 0.10 | 61 / 0.11 |
| PLE/embed | 4 / 0.01 | 4 / 0.01 | 4 / 0.01 |
| **合计** | 1432 / 15.24 | 1432 / 15.28 | 1432 / 12.40 |

此前同一窗口内 MAGMA 为 `119.44 ms`（95.3%）；现在 window 区间内没有任何
`magma_sgemmEx_kernel`，也没有 `gemvx`/`gemmSN_TN`。`M=2` 的剩余大头是
TP2 eager 的 `p2p_sync` 与 MoE，不再是投影。

## 边界与后续

- `T>8` 的非 HC 形状仍走原 cuBLAS。`prefill 16` 的 nsys 全量 profile 里
  `magma_sgemmEx_kernel` 仍是最大类（43.3%），这是本轮范围外的 prefill
  形状；窗口测量不包含它。
- `8192×256` 的 HC up 在 `M=2` 从此前 `gemmSN_TN ≈10.5 us` 变为 `11.8 us`，
  基本持平；`M>=3` 从 42 us 降到 12 us。
- MTP 端到端已经重测，见
  [PERF-03-MTP-THROUGHPUT.md](PERF-03-MTP-THROUGHPUT.md)：24-token 3 轮
  中位数下，PERF-03 逐行 verify 的 `k=1`/`k=2` 为 58.00/64.05 与
  49.79/51.27 tok/s；随后 PERF-04 改成单窗口 `M=k+1` verify，`k=1`/`k=2`
  进一步提升到 60.73/78.74 与 63.33/73.75，关闭 MTP 为 64.50/78.01。
  整窗后 `k=1`/`k=2` 已基本与基线持平。
- 下一步若继续压窗口，应针对 TP2 `p2p_sync` 与 MoE 小 M 路径；继续扩
  `T<=16/128` 的投影 MMA 分派可缩短 `prefill 16`，但不属于本次 MTP 窗口
  断崖修复。

## 复现命令

所有 GPU 命令经 `tools/safe_run.sh`：

```bash
# 40 层 TP2 窗口 timing（无 nsys，最终数据）
PYTHONPATH=components/shifter-runtime/src tools/safe_run.sh --timeout 1800 \
  "Qwen4 40L TP2 window timing" \
  /home/annacomnena/miniconda3/bin/python3 /tmp/qwen4-window-timing.py \
  models/Qwen4-35B-A3B-Shifter-W4W5.shiftr

# 单窗口 kernel 归因
PYTHONPATH=components/shifter-runtime/src tools/safe_run.sh --timeout 900 \
  "Qwen4 40L TP2 window kernel attribution" \
  nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
  --output=/tmp/qwen4-w23-final \
  /home/annacomnena/miniconda3/bin/python3 /tmp/qwen4-w23-profile.py \
  models/Qwen4-35B-A3B-Shifter-W4W5.shiftr

# 精确 oracle + 回归
SHIFTER_NATIVE_BUILD_DIR=$PWD/build-sm75/cuda tools/safe_run.sh --timeout 1800 \
  "Qwen4 small-M exactness + regressions" \
  /home/annacomnena/miniconda3/bin/python3 -m pytest \
  components/shifter-runtime/tests/test_qwen4_bf16_small_m_cuda.py \
  components/shifter-runtime/tests/test_qwen4_hc_ple_cuda.py -q

SHIFTER_QWEN4_MTP_ARTIFACT=/tmp/qwen4-4l-mtp.shiftr \
SHIFTER_NATIVE_BUILD_DIR=$PWD/build-sm75/cuda tools/safe_run.sh --timeout 1800 \
  "Qwen4 MTP k=2" \
  /home/annacomnena/miniconda3/bin/python3 -m pytest \
  components/shifter-runtime/tests/test_qwen4_mtp_cuda.py -q
```
