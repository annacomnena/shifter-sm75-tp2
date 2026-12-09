# MOE-02 W8A8/W8A16 Production 验收

状态：**PARTIAL**。生产 `topk_softmax_swiglu_moe` 完整入口已在真实双专家
W8 bank、EP2 mask、T1/T4/T33、A8/A16 和真实双卡 P2P 下通过数值检查，
且相关 sanitizer 为零错误。完整 MoE 的独立 CPU oracle、若干边界契约和
synthetic affine bank 尚未完成，因此本报告把 MOE-02 记为 PARTIAL，
`TASKS.md` 保持原状。

依赖：MOE-01、QT-02、QT-03。工作区已有 HC、PLE、QSA、converter 等未提交
改动均保留。本任务只审计并修改 MoE、EP2 探针及其公开契约。

上游审计基线：
[`639bb69332431df6ae17f9398bf1805d311cc0bf`](https://github.com/yufenghuang/shifter/tree/639bb69332431df6ae17f9398bf1805d311cc0bf)。
这是固定审计修订，不是“最新上游”。初始任务基线为工作区 `9e83270`，
本报告的 production 改动位于当前工作树。上游与历史边界见
`MOE-02-UPSTREAM.md`。

## 1. 结论与证据边界

本轮解决的是生产完整入口不可达、shared-only W8 路径缺 scratch、channel
整数分派把真实位宽写死，以及 EP2 mask 下 absent 专家仍可能提前构造权重
访问的问题。修复后，完整入口确实执行 W8 channel profile、shared expert、
真实 router、本地 owned routed experts 和双卡贡献相加。

生产检查的输入为真实 W8 bank
`/tmp/qwen4-bank.w3dijz/bank.shiftr`，其中含专家 0、1；全局专家域被探针
扩为 256，EP2 ownership mask 分别为 `[1,0]` 与 `[0,1]`。完整 router 的
输入控制矩阵全零，实际选出的 ID 为每 token 的 `0..7`，系数和设备端
shared coefficient 均回读后参与参考。真实数据路径执行完毕。

数值参考由同一库的三条独立算子组合而成，即 standalone routed
`routed_swiglu` 加 standalone shared 路径，再按回读的实际系数相加。它验证
完整入口对 routed、shared、router 和 EP2 汇总的调用语义。独立 CPU 解码
W8 bank 后计算的 T1 端到端 oracle 已接入；A16/A8 的 routed、complete
与双卡 sum 共六个 suffix 都达到 FP32 噪声级，见第 4 节。

## 2. 生产构建

实际命令：

```bash
cmake --build build-sm75 --target shifter_native_ops -j1 \
  2>&1 | tee /tmp/MOE-02-production-build.log
```

结果：退出码 0，完成时间 `2026-12-07 16:55:02 +08:00`，日志
`/tmp/MOE-02-production-build.log`。产物：

```text
build-sm75/cuda/lib/libshifter_native_ops.so
size   103,157,192 bytes
sha256 693d734af7c6950d213df194347de7d1a91b65c0ca0e504668b2203564932e40
```

构建仅有 PTXAS `minnctapersm out of range, ignored` 与 nvlink
`libdl.a` 不兼容警告。探针随后以新库单独编译成功，退出码 0，日志
`/tmp/MOE-02-probe-build.log`。

实际编译命令：

```bash
g++ -O3 -DNDEBUG -std=gnu++20 -fPIE \
  -Icomponents/shifter-runtime/src \
  -Icomponents/shifter-runtime/third_party \
  -Icomponents/shifter-quant/include \
  -Ibuild-sm75/cuda/generated \
  -isystem /usr/local/cuda-13.0/targets/x86_64-linux/include \
  components/shifter-runtime/tests/native/qwen4_ep2_bank_probe.cpp \
  -o /tmp/shifter-qwen4-moe02-production \
  -Wl,-rpath,/home/annacomnena/shifter-sm75/build-sm75/cuda/lib:/usr/local/cuda-13.0/lib64 \
  build-sm75/cuda/models/libshifter_native_model_loading.a \
  build-sm75/cuda/artifact/libshifter_native_artifact.a \
  build-sm75/cuda/lib/libshifter_native_ops.so \
  build-sm75/cuda/runtime/libshifter_native_runtime_support.a \
  build-sm75/cuda/lib/libshifter_native_pquant_e0.so \
  build-sm75/cuda/lib/libshifter_native_core.so \
  build-sm75/cuda/lib/libshifter_native_cpu.so \
  /usr/local/cuda-13.0/lib64/libcudart.so -ldl \
  2>&1 | tee /tmp/MOE-02-probe-build.log
```

## 3. 双卡完整 MoE 与 P2P

运行方式均为：

```bash
tools/safe_run.sh --timeout <SECONDS> "<LABEL>" \
  /tmp/shifter-qwen4-moe02-production \
  /tmp/qwen4-bank.w3dijz/bank.shiftr <OUTPUT_PREFIX> \
  --tokens <T> [--a8] \
  --shared /tmp/qwen4-bank.w3dijz/bank.shiftr \
  2>&1 | tee <RUN_LOG>
```

其中 `--a8` 只在 W8A8 行出现。P2P 行没有 `--no-p2p`，探针先在两卡分别
执行完整 `topk_softmax_swiglu_moe`，再把两个 FP32 complete 输出经真实
P2P 相加。最终探针逐元素检查 `float(local + peer)` 等于设备端汇总结果，
同时用独立 routed/shared 参考检查完整 MoE 输出。

| 用例 | 日志 | rc | 新增 Xid | 数值参考 GPU 0 rel L2 | 数值参考 GPU 1 rel L2 |
|---|---|---:|---:|---:|---:|
| T1 W8A16 | `/tmp/MOE-02-t1-p2p-a16-final-run.log` | 0 | 0 | `3.02656e-08` | `0` |
| T1 W8A8 | `/tmp/MOE-02-t1-p2p-a8-final-run.log` | 0 | 0 | `2.93344e-08` | `0` |
| T4 W8A16 | `/tmp/MOE-02-t4-p2p-a16-accepted-run.log` | 0 | 0 | `2.77179e-08` | `1.81165e-08` |
| T4 W8A8 | `/tmp/MOE-02-t4-p2p-a8-accepted-run.log` | 0 | 0 | `2.76432e-08` | `1.79971e-08` |
| T33 W8A16 | `/tmp/MOE-02-t33-p2p-a16-accepted-run.log` | 0 | 0 | `2.80821e-08` | `1.889e-08` |
| T33 W8A8 | `/tmp/MOE-02-t33-p2p-a8-accepted-run.log` | 0 | 0 | `2.79824e-08` | `1.91126e-08` |

T1 W8A16 日志早于“逐元素 FP32 加法必须精确相等”的强化检查，当时通过
单 ULP 上限 `2.98023224e-8`。T1 W8A8 当时使用双精度重算比对，设备端
结果与主机重算的最大差为 `2.6077e-08`。两行所用在线二进制早于最终
源码，在线 P2P 结果需要以最终输出文件的离线复核作为补充证据。

T4/T33 四行在强化后的源码和二进制下运行，逐元素
`float(local + peer) == reduced` 均无 mismatch。T1 在线运行时只使用了
较早的 P2P 检查，后续离线复核最终输出文件，W8A16/W8A8 两卡汇总均有
0 mismatch，且两卡汇总逐元素一致。GPU 在 sanitizer 后停止，没有改用
强化后的源码与二进制重新在线运行 T1，也没有重新编译同一 T1 二进制。

所有 P2P 行最终 `xid rows: 203 -> 203`。`.gpu-trip` 未设置。

## 4. A8 对 A16

对 T1 的最终二进制输出重新计算：

| 输出 | 值数 | 不同值数 | 相对 L2 | 最大绝对差 | RMSE |
|---|---:|---:|---:|---:|---:|
| `complete.sum.0` 完整 P2P 汇总 | 2048 | 2048 | `0.011455896991323159` | `0.0068284571170806885` | `0.0013497221566826972` |
| `complete.0` GPU 0 完整输出 | 2048 | 2048 | `0.011605968755929341` | `0.006151840090751648` | `0.0013020293849476474` |
| `complete.1` GPU 1 完整输出 | 2048 | 2048 | `0.009905684558226987` | `0.001324184238910675` | `0.00035717618221425514` |

A8 与 A16 在全量 2048 个值上都不同，说明 A8 profile 没有静默退回
A16。A8 的完整入口参考相对 L2 使用 `2e-2` 阈值，A16 使用 `1e-5`。
T1 的 `0.01146` 来自 A8 激活量化与共享项共同作用。A8 参考检查使用
`2e-2` 阈值，A16 参考检查使用 `1e-5` 阈值。

先前固定路由的独立 routed W8 投影 CPU 对拍相对 L2 为
`1.9473644e-7`，原始持久日志当前未找到，故本表只把它作为过程证据。
本轮新增的独立 CPU oracle 不调用 runtime kernel 或 quantization
extension 的 dequantizer。它直接从 native artifact 读取
`pq_channel_m128_v1` code、BF16 output/input scales，并复现 protected-A8
量化、int32 lane 累加、warp 归约和 sparse correction。

T1 实际 CPU oracle 结果为：

| 输出 | 相对 L2 | 最大绝对差 | RMSE | bit mismatch |
|---|---:|---:|---:|---:|
| A16 routed `.0` | `1.09505e-7` | `8.94070e-8` | `1.47420e-8` | 1312/2048 |
| A16 routed `.1` | `9.02982e-8` | `4.47035e-8` | `6.51189e-9` | 1250/2048 |
| A16 complete `.0` | `1.06785e-7` | `5.96046e-8` | `1.19798e-8` | 1328/2048 |
| A16 complete `.1` | `9.02982e-8` | `2.23517e-8` | `3.25594e-9` | 1250/2048 |
| A16 P2P sum 两方向 | `1.09509e-7` | `5.96046e-8` | `1.29022e-8` | 1384/2048 |
| A8 routed `.0` | `1.06792e-7` | `1.19209e-7` | `1.43914e-8` | 1362/2048 |
| A8 routed `.1` | `1.07242e-7` | `5.96046e-8` | `7.74720e-9` | 1448/2048 |
| A8 complete `.0` | `1.04066e-7` | `5.96046e-8` | `1.16867e-8` | 1382/2048 |
| A8 complete `.1` | `1.07242e-7` | `2.98023e-8` | `3.87360e-9` | 1448/2048 |
| A8 P2P sum 两方向 | `1.09968e-7` | `5.96046e-8` | `1.29703e-8` | 1403/2048 |

先前 A8 expert 1 的 `7.7747379e-3` 是 oracle 分派错误，不是已确认的
kernel 缺陷。W8 `Plan` 默认 `TokenPlan.channel == false`，因此
`allocate_token()` 不分配 `channel_token_inputs`，`launch_channel()` 的
`cache` 为 false，A8 gate/up/down 实际调用 non-cached
`channel_a8_dot`。旧 oracle 却把一个 cached 256-thread activation 复用于
gate、up 和 down，因而和实际 warp-level quantize-and-dot 契约不同。

修正后的 oracle 新增 `standalone_activation()` 与 `standalone_dot()`，
按 `channel_a8_dot` 的 lane-layout、dp4a、warp reduction 和 sparse
correction 计算。非 `signs` 分支的 RMS threshold 只计算一次，没有
cached 路径的 32-outlier cap，也不会倍增 threshold。energy 使用 FP32
除法计算 `energy/K`，scale 使用 FP32 除法计算 `peak/127.f`。
`channel_gu` 在同一个 row 上分别对 gate 与 up 调用两次
`channel_a8_dot`。该 bank 的 input smoothing scales 为 all-one，因此两次
调用使用同一 row scale domain，且各自执行量化与点积。down 则在其独立
`channel_dn` 调用中重新量化 SwiGLU activation。完整细节和 fixed upstream
边界见 `MOE-02-UPSTREAM.md`。

新增 synthetic 回归用同一输入分别计算 cached
`channel_quantize_values` 和 standalone `channel_a8_dot`。两者保护相同的
outlier columns，但 reduction order 产生不同 scale 和 code。该测试保留
4-bit cached 与 W8 non-cached 两条 contract 的差异，防止 oracle 再次混用。
另一个 K=2048 synthetic case 在固定 threshold 下产生 40 个相同 outlier，
regular codes 全部为零。它直接覆盖旧 standalone 实现错误复刻 cached
cap 32 会丢失 8 个 outlier 的边界。另一个 case 用非全零 regular peak
固定 `peak/127.f` 的 FP32 除法结果，并同时核对 RMS threshold。

`.1` 文件 SHA-256
`6280f4882121e01373f0ea9547a0c17737b640a17ae12e6c172de4d8c4dcc3fe`
在 non-P2P、complete 和 P2P 运行中相同。`.complete.1` 与
`.complete.sum.0` 输出文件的 SHA-256 也相同，设备端两个加法方向均通过。

CPU oracle 运行入口：

```bash
PYTHONPATH=components/shifter-runtime/src \
python3 tools/qwen4_moe_reference.py \
  "$QWEN4_MOE_BANK" \
  --output-root "$QWEN4_MOE_OUTPUT_ROOT" \
  --tokens 1 --json <REPORT_JSON>
```

其中 `QWEN4_MOE_OUTPUT_ROOT` 需包含 probe 的
`*t{tokens}-p2p-{mode}-*`、`*t1-p2p-a16-*` 及同名
`.0/.1/.complete.*` 输出前缀模式。上述数字对应当前 probe fixture 和 bank
SHA-256 `ef6dcbc2ebeef6307a77d5e9445eb86f643bc2e1e40e3f35586eb276bf7f4599`。

正式 host-only 回归入口为
`components/shifter-runtime/tests/test_qwen4_moe_oracle_cpu.py`。
它无条件执行 M128 decode、A16 token-major projection、router tie
和 protected int8 quantization 的 synthetic 检查；设置
`QWEN4_MOE_BANK` 与 `QWEN4_MOE_OUTPUT_ROOT` 后再读取真实 T1
输出。缺少变量或 fixture 时 real-case 检查会 skip。A8 expert 1
不再使用 `xfail`。T1 A16/A8 的六个 suffix 均要求相对 L2 小于
`1e-6`，同时保留 A16 的 `1e-5` 端到端检查和 A8 synthetic separation。

无 fixture 时结果为 `7 passed, 3 skipped`。使用当前真实 bank
和 T1 输出时结果为 `10 passed`（`2.11s`）。

## 5. Sanitizer

运行方式为：

```bash
tools/safe_run.sh --timeout <SECONDS> "<LABEL>" \
  /usr/local/cuda-13.0/compute-sanitizer/compute-sanitizer \
  --tool <memcheck|racecheck|synccheck> --error-exitcode 9 \
  /tmp/shifter-qwen4-moe02-production \
  /tmp/qwen4-bank.w3dijz/bank.shiftr <OUTPUT_PREFIX> \
  --tokens <1|33> [--a8] \
  --shared /tmp/qwen4-bank.w3dijz/bank.shiftr --no-p2p \
  2>&1 | tee <RUN_LOG>
```

| 工具 | 用例 | rc | 结果 | 日志 |
|---|---|---:|---|---|
| memcheck | T1 W8A16 | 0 | 0 errors | `/tmp/MOE-02-memcheck-t1-a16-run.log` |
| memcheck | T33 W8A8 | 0 | 0 errors | `/tmp/MOE-02-memcheck-t33-a8-run.log` |
| racecheck | T1 W8A16 | 0 | 0 errors, 0 warnings | `/tmp/MOE-02-racecheck-t1-a16-run.log` |
| racecheck | T33 W8A8 | 0 | 0 errors, 0 warnings | `/tmp/MOE-02-racecheck-t33-a8-run.log` |
| synccheck | T1 W8A16 | 0 | 0 errors | `/tmp/MOE-02-synccheck-t1-a16-run.log` |
| synccheck | T33 W8A8 | 0 | 0 errors | `/tmp/MOE-02-synccheck-t33-a8-run.log` |

六次运行均新增 Xid 0。Sanitizer 使用 `--no-p2p`，因此这些结果覆盖
完整 MoE 的本地发射、routed/shared 计算和输出回读，未覆盖 P2P 传输
内核。

## 6. 本轮代码修复

主要修改位于：

- `components/shifter-runtime/src/shifter/regions/shared/cuda/moe/operands.cpp`
- `components/shifter-runtime/src/shifter/regions/shared/cuda/moe/kernels/cuda/groupwise_int/workspace.h`
- `components/shifter-runtime/src/shifter/regions/shared/cuda/moe/kernels/cuda/groupwise_int/channel.cuh`
- `components/shifter-runtime/src/shifter/regions/shared/cuda/moe/topk_softmax_swiglu_moe/entry.cpp`
- `components/shifter-runtime/src/shifter/native/include/shifter_native/ops/moe.h`
- `components/shifter-runtime/tests/native/moe_projection_probe.cu`
- `components/shifter-runtime/tests/native/qwen4_ep2_bank_probe.cpp`

W8 channel profile 的 operand 校验从 `A16Only` 改为合法的 policy 集合，
使 `AllowA8` production profile 可以进入现有 kernel。shared-only
channel 路径现在分配 gate/up 与 down activation scratch，避免在没有
routed experts 时写空指针。

`channel_gu`、`channel_dn` 与 `channel_token_quantize` 现在先判断 EP2
mask 的 active 状态。absent routed expert 不再在判断前构造其权重视图，
down 路径也不读取 absent scale。最终 down 部分和只在 active 分支读取
scale，mismatch 的 routed slot 写入零。
cached W8 gate/up/down
改为按真实 `Bits` 静态分派，非 cached A8 不再把路由专家位宽硬编码成
4 bit。4/5/6/8 bit 均有静态实例化。

`ExpertSubsetKind::None` 不再为 routed scratch 预留空路径。完整 MoE 的
FP32 `Write` 现在接受受支持的 channel integer profile，公开头文件注释
也同步为实际契约。

`qwen4_ep2_bank_probe.cpp` 新增 T1/T4/T33、A8/A16、真实 shared W8 bank、
实际 router/shared 系数回读、完整输出写出和双卡 FP32 加法检查。

## 7. 探针修复过程

T1 的早期 `rc=1` 发生在探针主机参考映射，GPU 0 已打印参考相对 L2
`3.84657e-08`，GPU 1 随后失败。原因包括假定固定 slot 系数、混用完整
与单卡输出、以及共享参考的设备缓冲复用。完整 MoE 的参考相对 L2 `1e-5`
未改变。

T4 曾因把手工 route slot 排布当成全零控制矩阵的 router ID 排序而失败，
当时 rc=1、新增 Xid 0，且失败发生在 router ID 自检、尚未进入 P2P。
随后改为检查 router 输出为 `0..7`，并按实际 ID 映射固定输入参考。

P2P 先后发现 `2.98023e-08` 和 `4.47035e-08` 的主机双精度重算差。离线
检查确认最终设备结果逐元素等于主机 FP32 加法后，探针改为直接比较
`float(local + peer)` 与汇总输出，并删去常数容差。T4/T33 的最终二进制
通过该检查。

这些失败均为探针契约修复，GPU 侧没有新增 Xid。相关中间日志保留在
`/tmp/MOE-02-t1-p2p-a16-debug*-run.log`、
`/tmp/MOE-02-t4-p2p-a16-final-run.log` 及对应输出文件中，便于复查。

## 8. 未验证项

| 项 | 当前边界 |
|---|---|
| 完整 MoE 独立 CPU oracle | T1 已接入。A16/A8 六个 suffix 均通过 FP32 噪声检查。 |
| standalone outlier 边界 | K=2048、40 个 outlier 通过固定 threshold 保留，regular codes 全零。 |
| standalone FP32 算术 | `energy/K`、`sqrtf`、乘法和 `peak/127.f` 按源码顺序单次舍入。 |
| full-entry `ExpertSubsetKind::None` | 待单独测试。shared standalone 参考调用了 `routed_swiglu(None)`。 |
| absent routed expert 输出显式为零 | 待做隔离断言。实际 router 选择 0..7，仅 0/1 resident，mask 路径已执行，sanitizer 与 Xid 无异常。 |
| FP32 输出契约 | `Write` 接受、`AddResidual` 拒绝，以及字节数等于 `H*T*sizeof(float)` 待专门测试。 |
| synthetic affine bank | 256 expert、rank-3 affine 的 W8 bank 待验证。 |
| P2P sanitizer | 本轮 sanitizer 使用 `--no-p2p`，NVLink 传输路径待覆盖。 |
| 正式 repo tests | 已新增 `test_qwen4_moe_oracle_cpu.py`；无 fixture 为 7 passed/3 skipped，真实 T1 为 10 passed。 |
| 全模型与生产 `TextRun` | 待接入与验证真实模型 logits、PPL 或端到端调用。 |

## 9. 运行边界

GPU 验证于 `2026-12-07 17:32:40 +08:00` 结束。结束时
`tools/safe_run.sh --status` 显示：

```text
xid total: 203
xid last:  2026-12-07T11:47:07.209641+08:00
no trip set
```

没有清理熔断，没有 reset，也没有在 sanitizer 后启动额外 GPU 任务。

## 10. 验收判断

本轮可为后续任务提供以下生产层级结论：

- W8 channel profile 可通过合法 `AllowA8` policy 进入完整 MoE。
- T1/T4/T33 的完整入口在真实 W8 experts、shared expert 和 EP2 mask 下
  完成 A16/A8 计算。
- 两卡完整输出经真实 P2P 求和，T4/T33 在强化后的源码和二进制下逐元素
  等于本地 FP32 和。T1 的最终输出经离线复核逐元素一致，在线断言版本
  较早。
- A8 在两卡完整输出和汇总输出上都与 A16 全量不同，未观察到静默
  A16 fallback。
- T1/T33 的本地完整入口在 memcheck、racecheck、synccheck 下为零错误。
- 修正独立 oracle 后，T1 A16/A8 routed、complete、P2P sum 的 CPU
  相对 L2 最坏值为 `1.09968e-7`。
- 所有最终运行与 sanitizer 均零新增 Xid，未触发熔断。

因此，**production full entry 的关键运行路径已经成立**。独立 oracle、
边界契约、affine bank、P2P sanitizer 和生产 `TextRun` 接线仍待补齐
（CPU oracle 的当前 fixture 部分已补齐）。
MOE-02 当前应记录为 **PARTIAL**；待上述未验证项完成后，才能重新评估
是否将整体任务提升为 PASS。
