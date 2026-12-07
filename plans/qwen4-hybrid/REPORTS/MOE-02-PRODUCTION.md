# MOE-02 W8A8/W8A16 Production 验收

状态：**PARTIAL**。生产 `topk_softmax_swiglu_moe` 完整入口已在真实双专家
W8 bank、EP2 mask、T1/T4/T33、A8/A16 和真实双卡 P2P 下通过数值检查，
且相关 sanitizer 为零错误。完整 MoE 的独立 CPU oracle、若干边界契约和
synthetic affine bank 尚未完成，因此本报告把 MOE-02 记为 PARTIAL，
`TASKS.md` 保持原状。

依赖：MOE-01、QT-02、QT-03。工作区已有 HC、PLE、QSA、converter 等未提交
改动均保留。本任务只审计并修改 MoE、EP2 探针及其公开契约。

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
W8 bank 后计算的 T1 端到端 oracle 已接入；A16 与 expert 0 达到 FP32
噪声级，A8 expert 1 仍有关键不一致，见第 4 节。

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
| A16 complete `.1` | `9.02982e-8` | `2.23517e-8` | `3.25594e-9` | 1250/2048 |
| A8 routed `.0` | `1.06792e-7` | `1.19209e-7` | `1.43914e-8` | 1362/2048 |
| A8 routed `.1` | `7.7747379e-3` | `2.13531e-3` | `5.61651e-4` | 2048/2048 |
| A8 complete `.1` | `7.7747379e-3` | `1.06765e-3` | `2.80826e-4` | 2048/2048 |
| A8 P2P sum | `2.3809622e-3` | `1.06765e-3` | `2.80826e-4` | 2048/2048 |

`.1` 表值包含 probe 写出的 routed coefficient `0.25`；比较独立专家
输出时已确认 `float(gpu / 0.25) * 0.25 == gpu`。因此不一致位于
expert 1 的 W8A8 expert 计算，不是输出系数舍入。

CPU 定位结果：

- 真实 expert 1 gate/up smoothing-scale domains 为 panel 8–11。四个
  非 1.0 列为 `[281, 314, 1260, 1345]`，scale word 为 BF16
  `16255` (`0.99609375`)；CPU 当前使用这组正确 domain。
- 改用 expert 0 的 panel 0–3 只会把 column 314 的 int8 code 从
  `-63` 变为 `-64`。整条 expert 1 A8 CPU 输出相对变化仅
  `3.00448e-5`，不能解释当前 `7.7747379e-3`。
- down 矩阵的全部 input smoothing scales 都为 BF16 `16256`
  (`1.0`)，所以 down panel 或 domain 错选不会改变当前数值。
- gate/up cache assignment 为 routed `token*10+path`、shared
  gate/up `token*10+{8,9}`；down cache assignment 为 routed
  `token*9+path`、shared `token*9+8`。每个 gate/up slot 为 2312
  bytes，每个 down slot 为 776 bytes，与
  `channel_quant_storage()` 及 `token_activation` path 排布一致。
- `channel_cached_dot_bits` 的 32-lane W8 循环从 `lane*8` 开始并按
  `32*8` 前进，对 K=512 覆盖 0–255 与 256–511；没有遗漏或重复列。
- CPU 已复现 gate/up/down 的 separated int32 lane accumulators、warp
  reduction，以及专家 1 down 的 3 个 protected outliers
  `[258,356,375]`。删除这些 sparse corrections 会令误差恶化到
  `0.604`，说明 GPU 输出确实使用了 sparse correction。
- expert 1 的误差不是常数倍数：最佳全局缩放仍保留
  `7.629e-3` 相对 L2。误差分布在全部 16 个 down panels，
  没有单个 outlier-weight column 的明显投影。

因此当前不能把 A8 rank-1 差异归因于 CPU smoothing-scale domain、缓存
槽基址或常规 W8 点积漏列。尚未确定的具体边界在 GPU cached down
activation/算术与 CPU 精确复现之间的差异。当前结论必须保持
**PARTIAL**。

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
使用 `pytest.mark.xfail(strict=True)`，因此当前缺陷可见，且不会被
当成普通 A8 量化容差或普通通过。

无 fixture 时结果为 `4 passed, 3 skipped`。使用当前真实 bank
和 T1 输出时结果为 `6 passed, 1 xfailed`。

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
| 完整 MoE 独立 CPU oracle | T1 已接入。A16 通过 FP32 噪声检查；A8 expert 1 仍不一致，根因未确定。 |
| full-entry `ExpertSubsetKind::None` | 待单独测试。shared standalone 参考调用了 `routed_swiglu(None)`。 |
| absent routed expert 输出显式为零 | 待做隔离断言。实际 router 选择 0..7，仅 0/1 resident，mask 路径已执行，sanitizer 与 Xid 无异常。 |
| FP32 输出契约 | `Write` 接受、`AddResidual` 拒绝，以及字节数等于 `H*T*sizeof(float)` 待专门测试。 |
| synthetic affine bank | 256 expert、rank-3 affine 的 W8 bank 待验证。 |
| P2P sanitizer | 本轮 sanitizer 使用 `--no-p2p`，NVLink 传输路径待覆盖。 |
| 正式 repo tests | 已新增 `test_qwen4_moe_oracle_cpu.py`；无 fixture 为 4 passed/3 skipped，真实 T1 为 6 passed/1 xfailed。 |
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
- 所有最终运行与 sanitizer 均零新增 Xid，未触发熔断。

因此，**production full entry 的关键运行路径已经成立**。独立 oracle、
边界契约、affine bank、P2P sanitizer 和生产 `TextRun` 接线仍待补齐。
MOE-02 当前应记录为 **PARTIAL**；待上述未验证项完成后，才能重新评估
是否将整体任务提升为 PASS。
