# MOE-02 — Pinned Upstream W8A8/W8A16 Audit

状态：**PARTIAL**

审计基线：工作区 `5793ac8283a37ca7007e45b7f261d2c6cef8e3ca`，
上游固定修订
[`639bb69332431df6ae17f9398bf1805d311cc0bf`](https://github.com/yufenghuang/shifter/tree/639bb69332431df6ae17f9398bf1805d311cc0bf)。
本报告只描述该固定修订，不声称它是最新上游。初始任务基线
`9e83270` 与固定审计修订均已保留，便于复查变更边界。

## 1. 结论

固定修订公开支持的 MoE 型号是 **Qwen3.6-35B-A3B SQ4**，同时
运行时内部的 `qwen3_5`、`qwen3_5_text` 与
`Qwen3_5ForCausalLM` 仍是兼容命名。固定修订的 W8 channel
注册只接受 `LinearPolicy::A16Only`。工作区为审计面单独开放了合法的
A8 policy，使真实
`pq_int8_channel_bf16` bank 能进入 W8A16/A8 探针。

先前报告的“expert 1 A8 kernel mismatch”不再成立。`7.77e-3`
差异来自 CPU oracle 把 W8 完整入口和 standalone 探针都建模成共享的
cached activation。当前完整入口的 W8 `Plan` 不打开 token channel cache，
`allocate_token()` 因此不分配 `channel_token_inputs`，运行时选择
非缓存的 `channel_a8_dot`。按实际分派修正 oracle 后，所有 T1
persisted outputs 都处于 FP32 噪声级。

因此，本轮的确定结论是 **oracle 分派模型已修正，CPU 回归已修复**。
真实 GPU 输出只覆盖审计 bank 和既有 T1/T4/T33 探针。固定上游完整模型、
SQ4 生产入口以及最新上游行为仍不在本报告的证据范围。

## 2. 型号与命名

固定修订的 README 明确列出
`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF` 及其性能数据
（[README.md](https://github.com/yufenghuang/shifter/blob/639bb69332431df6ae17f9398bf1805d311cc0bf/README.md)），
serving 文档也把
`Qwen3.6-35B-A3B SQ4` 列为支持的 checkpoint
（[serving.md](https://github.com/yufenghuang/shifter/blob/639bb69332431df6ae17f9398bf1805d311cc0bf/docs/serving.md)）。

适配器返回
`Qwen3_5ForCausalLM`、`qwen3_5_text`，tokenizer 预处理器名称为
`qwen35`
（[ggml_qwen35.py](https://github.com/yufenghuang/shifter/blob/639bb69332431df6ae17f9398bf1805d311cc0bf/components/shifter-runtime/src/shifter/weights/adapters/ggml_qwen35.py)）。
这些名称属于现有 checkpoint 与 recipe 的兼容契约，不应改名为
Qwen3.6，否则会改变 artifact 和模型识别路径。

## 3. W8 注册与工作区改动

固定修订对 INT8 channel 的 routed gate/up 与 down 均要求
`A16Only`
（[operands.cpp](https://github.com/yufenghuang/shifter/blob/639bb69332431df6ae17f9398bf1805d311cc0bf/components/shifter-runtime/src/shifter/regions/shared/cuda/moe/operands.cpp)）。
SQ/SH 的低比特注册使用
`valid_linear_policy`，因此 SQ4 的 A8 声明并不等价于 W8 channel
的 A8 许可
（[prepare.py](https://github.com/yufenghuang/shifter/blob/639bb69332431df6ae17f9398bf1805d311cc0bf/components/shifter-runtime/src/shifter/weights/adapters/sq/prepare.py)）。

工作区将 W8 routed 和 shared 校验改为 `valid_linear_policy`，允许
审计 profile 显式请求 `AllowA8`。这是一项工作区 W8 扩展。SQ4 的
protected-A8 契约、上游 benchmark 通过的 SQ4 checkpoint 以及
`A16Only` 注册，都不能直接证明审计 bank 的普通
`pq_int8_channel_bf16` A8 数值正确。

## 4. 实际 W8 分派

完整 `topk_softmax_swiglu_moe` 与 standalone `routed_swiglu`
的 INT8 channel 分支返回默认
`Plan{}`
（[complete dispatch.cpp](https://github.com/yufenghuang/shifter/blob/639bb69332431df6ae17f9398bf1805d311cc0bf/components/shifter-runtime/src/shifter/regions/shared/cuda/moe/topk_softmax_swiglu_moe/dispatch.cpp)、
[routed dispatch.cpp](https://github.com/yufenghuang/shifter/blob/639bb69332431df6ae17f9398bf1805d311cc0bf/components/shifter-runtime/src/shifter/regions/shared/cuda/moe/routed_swiglu/cuda/dispatch.cpp)）。
`TokenPlan.channel` 因而为 `false`，`allocate_token()` 不分配
`channel_token_inputs`
（[workspace.h](https://github.com/yufenghuang/shifter/blob/639bb69332431df6ae17f9398bf1805d311cc0bf/components/shifter-runtime/src/shifter/regions/shared/cuda/moe/kernels/cuda/groupwise_int/workspace.h)）。

`launch_channel()` 的 `cache` 条件包含
`storage.channel_token_inputs`，所以当前 W8 调用为 false。A8
gate/up 和 down 分别调用 `channel_a8_dot`；它是 warp 级
quantize-and-dot，直接把当前 projection panel 的 input scales 用于整个
K 向量
（[channel.cuh](https://github.com/yufenghuang/shifter/blob/639bb69332431df6ae17f9398bf1805d311cc0bf/components/shifter-runtime/src/shifter/regions/shared/cuda/moe/kernels/cuda/groupwise_int/channel.cuh)、
[channel_a8.cuh](https://github.com/yufenghuang/shifter/blob/639bb69332431df6ae17f9398bf1805d311cc0bf/components/shifter-runtime/src/shifter/regions/shared/cuda/moe/kernels/cuda/groupwise_int/channel_a8.cuh)）。

非 `signs` 分支先按 lane-strided FMA 计算 energy，经完整 warp XOR
reduction 后用 FP32 除法计算 `energy/K`，再计算
`threshold = 6.f * sqrtf(energy/K)`。该 threshold 固定，只执行一次
peak reduction 与 `peak/127.f` FP32 除法。它没有 cached
`channel_quantize_values` 的 32-outlier cap，也不会在 count 超过 32 时
对 threshold 加倍。K=2048 时 RMS*6 理论上限可超过 32，因此 standalone
contract 的 outlier columns 数组不能按“最多 32”建模。

4-bit integer 分派显式设置
`p.integer.token.channel = true`。W8 的默认 `Plan{}` 明确关闭这条缓存，
两种 contract 必须分别建模。新增 synthetic 回归用同一激活输入展示：
cached 256-thread 量化和 standalone warp 量化虽保护相同 outlier columns，
但 reduction order 会产生不同 scale、codes 和最终点积。另一项 K=2048
边界使用 40 个相同大值、其余为零的向量，确认 standalone 保留固定
threshold 和 40 个 outlier columns，regular codes 全为零。cached K=512
路径则在超过 32 个 outlier 时继续 threshold 扩展。另一个 synthetic
case 用非全零 regular peak 核对 `peak/127.f` 的 FP32 除法结果，并同时
核对 `energy/K` 与 RMS threshold。

## 5. 先前 mismatch 的根因

旧 oracle 的 A8 helper 先调用
`protected_activation_block()` 生成一个 cached activation，再把它复用给
gate、up 和所有 down panels。这个模型有三个与当前 non-cached kernel
不一致的地方：

1. 缓存路径使用 256-thread `channel_quantize_values`。W8 standalone
   使用 warp `channel_a8_dot`。
2. 旧 helper 把同一个 gate-domain activation 同时用于 gate 和 up。
   `channel_gu` 实际在同一 row 对 gate/up 两次调用
   `channel_a8_dot`，二者因当前 bank 都为全一 input smoothing scales
   而共享该 row 的 scale domain，但每次调用仍各自执行量化与点积。
3. 旧 helper 把 gate/up 的缓存量化和结果用于 down。实际 down 路径在
   独立的 `channel_dn` 调用中重新量化 SwiGLU activation。

修正后的 `tools/qwen4_moe_reference.py` 增加了
`standalone_activation()` 和 `standalone_dot()`，复现
`channel_a8_dot` 的 lane 分布、32-lane 归约、dp4a 整数顺序与 sparse
outlier correction。A8 expert 路径现由这一 standalone contract 计算。

## 6. CPU 回归结果

固定 bank：

```text
/tmp/qwen4-bank.w3dijz/bank.shiftr
sha256 ef6dcbc2ebeef6307a77d5e9445eb86f643bc2e1e40e3f35586eb276bf7f4599
```

persisted T1 W8A8 P2P 输出与修正 oracle 的指标如下。相对 L2 的分母是
文件中的实际 GPU 输出，bit mismatch 只用于说明 FP32 舍入差异。

| 输出文件 | 相对 L2 | 最大绝对差 | RMSE | bit mismatch |
|---|---:|---:|---:|---:|
| `.0` | `1.0679186297996922e-7` | `1.1920928955078125e-7` | `1.4391396400606836e-8` | 1362/2048 |
| `.1` | `1.0724167821703659e-7` | `5.9604644775390625e-8` | `7.7471958302086138e-9` | 1448/2048 |
| `.complete.0` | `1.040658368601967e-7` | `5.9604644775390625e-8` | `1.1686694948309566e-8` | 1382/2048 |
| `.complete.1` | `1.0724167821703659e-7` | `2.9802322387695312e-8` | `3.8735979151043069e-9` | 1448/2048 |
| `.complete.sum.0` | `1.0996763417643666e-7` | `5.9604644775390625e-8` | `1.2970271321050767e-8` | 1403/2048 |
| `.complete.sum.1` | `1.0996763417643666e-7` | `5.9604644775390625e-8` | `1.2970271321050767e-8` | 1403/2048 |

`.1` 的 SHA-256 在 non-P2P、完整和 P2P 运行中均为
`6280f4882121e01373f0ea9547a0c17737b640a17ae12e6c172de4d8c4dcc3fe`。
`.complete.1` 是 S 路 routed expert 1 加本 rank 零 shared
down 的输出，`.complete.sum.0` 是 rank 0 shared 加 S 路 routed 输出。
两个相加文件 SHA-256 相同，设备端也确认两个加法方向逐元素一致。

完整的 T1 A16/A8、六个 suffix、cached/non-cached separation、
standalone 40-outlier boundary 和 source-order FP32 scale
回归已在 host-only suite 中通过：

```bash
QWEN4_MOE_BANK=/tmp/qwen4-bank.w3dijz/bank.shiftr \
QWEN4_MOE_OUTPUT_ROOT='/tmp/MOE-02-t{tokens}-p2p-{mode}-final' \
python3 -m pytest -q components/shifter-runtime/tests/test_qwen4_moe_oracle_cpu.py
```

结果：`10 passed in 2.11s`。测试不调用 runtime kernel 或 quantization
extension 的 dequantizer，只读取 native artifact 与 persisted output files。

## 7. 缺陷判断与证据边界

| 原结论 | 修正后状态 |
|---|---|
| expert 1 A8 CPU/GPU mismatch `7.77e-3` | **oracle dispatch modeling error** |
| expert 1 GPU kernel 缺陷 | **未确认**；现有六项 T1 A8 输出均吻合 |
| W8 A8 已走 non-cached 路径 | **源码确认**；CPU contract 与文件结果一致 |
| non-cached outlier 上限 | **不存在**；固定 threshold 可保留超过 32 个 outlier |
| 4-bit cache contract | **单独保留 cap 32**；与 W8 standalone 不可混用 |
| 固定修订完整 Qwen3.6 SQ4 数值 | **未审计**；不在本探针证据范围 |
| 最新上游行为 | **未审计**；网络不可用，固定修订是唯一基线 |

CPU oracle 修复不能让 production entry 自动升为 PASS。EP2 边界契约、
absent expert 的显式零输出、FP32 public contract、synthetic affine bank、
P2P sanitizer 以及生产 `TextRun` 仍未验收，所以 MOE-02 保持
**PARTIAL**。

如果后续需要证明 GPU 调用本身而非源码分派，应新增一个窄探针，
记录 `launch_channel()` 选择的 `cache` 值及 gate/up/down 实际使用的
quantize 路径。该探针还需要确认完整 W8 调用保持 non-cached。
本报告没有执行该 GPU 探查，也没有声称由 GPU 重新验证了
`cache == false`。GPU 需要独占访问后通过 `tools/safe_run.sh` 运行。

## 8. 复用边界

- 用 `expert_a8()` 对拍 W8 standalone 探针和当前完整 W8 调用。
- 用 `protected_activation_block()` / `protected_dot()` 覆盖显式 cached
  `PquantA8Workspace` 的四比特 contract。
- 不要把 W8 `pq_int8_channel_bf16` 的 A8 结果外推到 SQ4、其他 channel
  格式或固定修订之外的上游版本。
- 不要把兼容名 `qwen3_5` 当作错误的 Qwen3.5 型号识别。
