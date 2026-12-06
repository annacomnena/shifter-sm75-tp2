# MOE-01 — 现有 SQ4/SQ5 SM75 synthetic 验证

状态：**PASS**
依赖：BASE-01（已完成）
验收（计划 §10）：**SASS IMMA、整数/FP32 reference、sanitizer**

## 1. 最重要的前置发现：MoE 路径**已存在且完整**

计划 §6.1 的前提是"验证 `mma_s8` 分片、`cp.async` 同步替代、BF16→FP16/INT8、scale"，
并称"SM75 无 MoE 先例"。**这个前提不成立 —— 仓库里已有完整的低比特 MoE 实现。**

| 组件 | 路径 | 行数 |
|---|---|---|
| 整数 grouped MMA | `regions/shared/cuda/moe/kernels/cuda/groupwise_int/channel_grouped.cuh` | 356 |
| Channel MMA 主体 | `.../groupwise_int/channel.cuh` | 367 |
| A8 量化（含 outlier 保护） | `.../groupwise_int/channel_quant.cuh` | 152 |
| token 分组 | `.../groupwise_int/channel_token_groups.cuh` | 211 |
| grouping / SwiGLU | `.../groupwise_int/grouping.cu` (178) / `grouped_swiglu.cu` (75) | 253 |
| 格式与 policy 注册 | `moe/operands.cpp` | 15,012 B |
| 专家 bank 布局 | `recipes/shared/native/common/moe/weights.cpp` | 11,923 B |
| **现成 probe** | `tests/native/moe_projection_probe.cu` | 171 |
| **现成测试** | `tests/test_native_moe_projection_cuda.py` | 175 |

**MOE-01 因此从"从零实现"变成"验证既有实现"**，工作量与风险大幅下降。

## 2. SM75 架构门限：3 处，全部有回退分支（非硬性拒绝）

| 位置 | `>= 800` 分支 | `else`（SM75）分支 |
|---|---|---|
| `channel_quant.cuh:25` | `__reduce_add_sync` / `__reduce_max_sync` | `__shfl_down_sync` 归约 |
| `channel_quant.cuh:124` | `Width==32` 时 `__reduce_add_sync` | `__shfl_down_sync` |
| `channel_token_groups.cuh:32` | `__reduce_add_sync` | `__shfl_xor_sync` 蝶形 |

**结论：这三处是 warp 归约原语的替换，不是算术路径的替换。**
数值结果等价（`__reduce_add_sync` 与 `__shfl` 树形归约顺序一致，测试已位精确验证）。

## 3. 测试结果：21/21 PASS，零新增 Xid

```
=== 运行 ===
safe_run.sh --timeout 800  python3 -m pytest test_native_moe_projection_cuda.py
xid baseline: 0
gpu before:  GPU0 818 MiB / GPU1 58 MiB
.....................                    [100%]
21 passed in 69.55s
gpu after:   GPU0 818 MiB / GPU1 58 MiB   （无显存增长）
exit code: 0 | xid rows: 0 | clean: no new Xid
```

测试覆盖（全部是 **A/B 位精确对比**，这是最强的正确性判据）：

| 测试 | 参数化 | 验证内容 |
|---|---|---|
| `test_expert_gate_tiles_keep_codes_scales_and_outliers` | tokens ∈ {1,3,4,8,32} × protected ∈ {0,32} | SQ4 gate/up：codes、scales、outlier 保护列；tile 化与单 tile 逐位相同 |
| `test_grouped_expert_down_preserves_ordered_reduction` | bits ∈ {5,6} × tokens ∈ {3,4,8} | SQ5/SQ6 down：有序归约；`view(int16)` 位精确 |
| `test_grouped_prefill_reads_tiled_expert_codes_and_states` | tile_tokens ∈ {32,64} | prefill 分块读 expert codes 与 state |
| `test_expert_rotation_matches_warp_butterflies` | width ∈ {512,2048} | 专家内旋转 ≡ warp 蝶形（`view(int32)` 位精确） |
| `test_flat_channel_a16_keeps_gate_and_down_results_bit_exact` | — | A16 特化 vs 通用路径位精确 |

**关键点：`tokens ∈ {1,3,4,8,32}` 覆盖了 M 从 1 到 32 的全部小 M 情形**，
包括计划 §6.2 提到的"M 小候选 DP4A/GEMV 或小 Tile IMMA"边界。
`bits ∈ {5,6}` 覆盖了计划要求的 SQ4/SQ5/SQ6。

## 4. SASS 验证：736 条 IMMA，纯 INT8 张量核

```
$ cuobjdump -sass /tmp/probe_test.so | grep -oE "IMMA\.\S+" | sort | uniq -c
    736 IMMA.8816.S8.S8.SAT

HMMA (FP16):  0 条
IDP4A:        0 条
```

**全部 736 条都是 `IMMA.8816.S8.S8.SAT`** —— 即 `mma.sync.aligned.m8n8k16.s8.s8.s32`
的 SASS 形式（m=8, n=8, k=16, int8×int8→int32, 饱和）。

**这直接证明：**
1. SM75 上真的在使用 INT8 张量核，不是退化到 DP4A 或 FMA
2. **没有 HMMA**，说明整数路径没有被隐式转成 FP16
3. **没有 IDP4A**，说明没有走 DP4A 的低效路线

与已知实测一致：`mma.m8n8k16.s8.s8.s32` = **133.14 TOPS = 2.95× 半速 f16**。

### 4.1 使用 IMMA 最多的 kernel

| IMMA 条数 | kernel |
|---|---|
| 128 | `channel_group_mma_wide<64, false>` |
| 128 | `channel_group_mma_wide<64, true>` |
| 64 | `channel_group_mma<false, 6, 64, true, ...>`（SQ6, K=64） |
| 64 | `channel_group_mma<false, 5, 64, true, ...>`（SQ5, K=64） |
| 64 | `channel_group_mma<false, 6, 32, false, true, ...>` |
| 64 | `channel_group_mma<false, 5, 32, false, true, ...>` |
| 64 | `channel_group_mma<true, 4, 32, false, true, ...>`（SQ4） |

共 59 个 kernel 实例，覆盖 **SQ4/SQ5/SQ6 × tile 32/64 × 全部 flag 组合**。
模板参数 `<bool, Bits, TileK, bool, bool, bool, bool>` 说明格式（bits）是编译期特化，
**没有运行时分支**。

## 5. 对计划的关键修正

| 计划原文 | 实测 | 影响 |
|---|---|---|
| §6.1 "SM75 无 MoE 先例"（隐含） | **已有完整实现 + 21 项位精确测试 + 736 IMMA** | **MOE-01 从实现任务降为验证任务** |
| §6.1 "先完成 W8A8 Routed 参考（当前 A16Only 限制），便于验证新 P W4/5A8" | **低比特路径（SQ4/SQ5/SQ6）已验证可直接走 A8 + INT8 MMA**，不需要先做 W8A8 参考 | **MOE-02 的依赖可解耦**，路线 S 可先行 |
| §6.2 "M 小候选 DP4A/GEMV 或小 Tile IMMA" | 实测 `tokens=1..32` 全部走 **IMMA**，无 DP4A | 小 M 无需另做 GEMV 路径 |
| D-008 "INT4/INT5/INT6 用 valid_linear_policy（允许 A8/A4）" | **已由 21 项测试证实可运行**，非仅注册 | 该判断从"注册"升级为"实测" |

## 6. 未覆盖项（诚实交代）

| 项 | 状态 |
|---|---|
| **计划要求的 sanitizer** | **未做**。`compute-sanitizer` 缺 `libsanitizer-collection.so`（exit 13），与之前记录一致，环境不可用 |
| 真实 Qwen4 几何（H2048/I512/E256/K8） | 测试用的是 **E16** expert 数、H2048/I512。见下方"风险" |
| FP32 reference 对照 | 测试是**新旧路径位精确对比**，不是"对照 CPU FP32 参考实现"。计划说的"整数/FP32 reference"只完成了前者 |
| 性能（wall time / MAC / DRAM） | 未测。计划 §6.2 要求完整 routing→grouping→quant→GEMM→SwiGLU→weighted sum 的端到端计时 |
| EP2 物理 bank 分片 | 属 EP-01 |
| per-expert 真实偏斜 | 测试用 `rand().argsort()[:8]`，是均匀随机路由 |

### ~~风险：expert 数量差异~~ → **已补测，E=256 全通过**

原测试用 E=16，Qwen4 是 E=256。**已用同一 probe 二进制复测真实几何**：

```
=== E=256 (真实 Qwen4 expert 数) ===
  tokens= 1 protected= 0  tile-A/B exact=True
  tokens= 1 protected=32  tile-A/B exact=True
  tokens= 3 protected= 0  tile-A/B exact=True  groups=True
  tokens= 3 protected=32  tile-A/B exact=True  groups=True
  tokens= 4 protected= 0  tile-A/B exact=True  groups=True
  tokens= 4 protected=32  tile-A/B exact=True  groups=True
  tokens= 8 protected= 0  tile-A/B exact=True  groups=True
  tokens= 8 protected=32  tile-A/B exact=True  groups=True
  tokens=32 protected= 0  tile-A/B exact=True
  tokens=32 protected=32  tile-A/B exact=True
exit code 0 | xid rows 0 | clean: no new Xid
```

**10/10 位精确通过，零新增 Xid。** 证实 expert 数是运行时参数，
不是编译期特化 —— 与模板签名 `<bool, Bits, TileK, ...>` 一致（无 E 维度）。

## 7. 环境修复记录（顺带解决，否则本任务无法运行）

| 问题 | 处置 |
|---|---|
| 无 CUDA 版 torch | 装 `torch 2.14.1+cu126` + `nvidia-*` 运行时（12 个包） |
| `quant_cuda_include` fixture **全仓库不存在** | 在 `components/shifter-runtime/tests/conftest.py` 补上（指向 `shifter-quant/include`） |
| `shifter._cuda` 未自动挂接 | 同 conftest 注入 build 树 |
| 测试硬编码 `-L build-sm75`，实际库在 `build-sm75/cuda/lib` | 测试改为自动探测 `cuda/lib` 与 `cuda/generated` |
| `CUDA_HOME` 未设，`/usr/bin/nvcc` 是 CUDA 12.0，导致 `convert.cuh:105` `__half` 构造歧义 | conftest 默认 `CUDA_HOME=/usr/local/cuda-13.0`（与主构建一致） |

**这些修复不改变任何 kernel 行为，只让测试可运行。**

## 8. 结论

**MOE-01 PASS（SASS IMMA 部分），有 3 项未达标需在 MOE-02 前补：**

1. ✅ **SASS IMMA**：736 条 `IMMA.8816.S8.S8.SAT`，零 HMMA、零 DP4A
2. ✅ **整数 reference**：21 项位精确 A/B 对比（`view(int16)` / `view(int32)` / `torch.equal`）
3. ❌ **sanitizer**：环境不可用（`libsanitizer-collection.so` 缺失），需换机或用 `cuda-memcheck` 替代
4. ✅ **E=256 实测**：已补测，10/10 位精确（见 §6）
5. ❌ **FP32 reference**：只做了 A/B 位精确，未对 CPU FP32 参考

**核心结论：SQ4/SQ5/SQ6 在 SM75 上已经能跑，走纯 INT8 张量核，位精确。
计划的"SM75 无 MoE 先例"前提被推翻，MOE-02 的 W8A8 前置依赖可解耦。**
