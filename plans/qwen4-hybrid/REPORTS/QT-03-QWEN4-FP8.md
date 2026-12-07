# QT-03：官方 Qwen4 FP8 单专家转换

官方 `Qwen4-35B-A3B-FP8` 的第 0 层、第 0 个 routed expert 的 gate、up 和 down 已离线转换成原生 W8 与 W4 对象。编码使用仓库内的 `int8-channel-v1` 和 `sq4-g8-a1s1-v1`，以原始权重拟合 BF16 channel scale，关闭旋转，在 CPU 上运行。转换未使用训练、校准数据或 GPU。

## 对拍结果

Gate 和 up 的权重形状为 `[512,2048]`，尺度形状为 `[4,16]`。Down 的权重形状为 `[2048,512]`，尺度形状为 `[16,4]`。按 `128×128` 块乘 `weight_scale_inv`，三个矩阵的 FP32 结果与 Transformers 的 `_dequantize_fp8_weight` 逐元素一致。

| 投影 | W8 相对 L2 | W4 相对 L2 | W8 字节 | W4 字节 |
|---|---:|---:|---:|---:|
| Gate | 1.143% | 8.738% | 1,065,984 | 574,464 |
| Up | 1.049% | 8.516% | 1,065,984 | 574,464 |
| Down | 0.831% | 8.229% | 1,069,056 | 577,536 |
| 合计 | | | 3,201,024 | 1,726,464 |

原生对象以 `encoded_size()` 核对，包含 M128 布局中的输入和输出 scale 及 W4 状态位。W4 对象总字节比 W8 少约 46.1%。六个对象经 `ArtifactWriter` 落盘后，原生 C++ `Reader` 均通过对象校验和读取。Python 将落盘字节反解回 codec 表示，所得 FP32 权重与编码器直接解码的结果逐元素一致。

## 复现

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 tools/quantization/qwen4_expert_artifact.py \
  models/Qwen4-35B-A3B-FP8 "$(mktemp -d)/expert.shiftr"
```

本次 CPU 运行约 60 秒，同时生成两档精度。全量转换仍需单独测吞吐、峰值临时空间与恢复行为。产物是六个权重对象的验证 artifact，使用空模型绑定。

## SM75 单专家数值对拍

`test_qwen4_expert_artifact_cuda.py` 通过 `SHIFTER_QWEN4_EXPERT_ARTIFACT` 读取上述产物。三个投影使用原生 GPU `linear`，中间的 SwiGLU 在 CPU 上计算。参考侧用相同落盘权重做 FP32 矩阵乘，再按相同位置舍入为 BF16。以下是整条测试链的相对 L2，不包含相对于原始 FP8 权重的量化误差：

| Token 数 | W8 A16Only | W8 AllowA8 | W4 A16Only | W4 AllowA8 |
|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 1.89e-7 | 1.89e-7 |
| 33 | 0.100% | 1.698% | 0.477% | 1.667% |

33 token 时两种 policy 的输出不同；1 token 时一致，不能据此声称走了 INT8 激活。四项通过，`safe_run.sh` 报告新增 Xid 为 0。未验证 EP2 bank 装填、生产 grouped MoE、跨卡规约、全量转换或模型 logits/PPL/KL。

## W8 专家 Bank 布局

`tools/quantization/qwen4_expert_bank.py` 将同一层的专家 0、1 的 W8 对象合并。`gate_up` 为 `[2048,2048]`、4,263,936 B，顺序为 gate0、up0、gate1、up1；`down` 为 `[4096,512]`、2,138,112 B，顺序为 down0、down1。实际落盘后按专家切出的六个投影，与独立对象解码结果逐元素一致。这一步仅验证原生布局的 CPU 打包与读回。

## 双卡 EP2 装填

`qwen4_ep2_bank_probe.cpp` 通过原生 `select_weights`、`materialize` 和 `bind_selected_experts` 从同一个 bank 装填两个 rank。每卡实际上传 3,201,024 B、仅两个设备对象（本地 gate/up 和 down）；从设备回读的 ownership mask 分别为 `[1,0]`、`[0,1]`。`safe_run.sh` 验证通过，新增 Xid 为 0。

```bash
src=components/shifter-runtime/src
c++ -std=c++20 -O2 -I "$src" -I components/shifter-runtime/third_party \
  -I /usr/local/cuda-13.0/include \
  components/shifter-runtime/tests/native/qwen4_ep2_bank_probe.cpp \
  "$src/shifter/recipes/types/cuda/native/core/cpu/system.cpp" \
  build-sm75/cuda/models/libshifter_native_model_loading.a \
  build-sm75/cuda/artifact/libshifter_native_artifact.a \
  -L build-sm75/cuda/lib -lshifter_native_ops -lshifter_native_core \
  -L /usr/local/cuda-13.0/lib64 -lcudart \
  -Wl,-rpath,"$PWD/build-sm75/cuda/lib" -o /tmp/shifter-qwen4-ep2-probe
bash tools/safe_run.sh --timeout 30 'Qwen4 real W8 EP2 placement' \
  /tmp/shifter-qwen4-ep2-probe /path/to/bank.shiftr /tmp/qwen4-routed
```

**GPU 验证暂停：** 两专家装填已通过；上面的新探针用 E=256、top-k=8 执行 routed 路径，每卡只拥有一个真实专家，其他测试路由由掩码排除。W8 生产路径只接受 A16Only。GPU 0 在同步时报告 `cudaErrorMisalignedAddress`，`safe_run.sh` 记录 203 条新增 Xid 日志并熔断（Xid 13 和 43）。未清除熔断，未重跑 GPU。

源码审计发现 W8/A16 down kernel 跳过了非本卡专家的点积，却在写部分和时读取其输出 scale。已改成在读取 scale 前检查掩码，未拥有的专家直接写零。修复后经人工确认设备状态并解除熔断，同一 33-token 探针由 `safe_run.sh` 重跑，两张卡均正常输出，Xid 日志计数 203 → 203（新增 0）。使用各自独立的 W8 artifact 解码权重，以 CPU FP32 计算 gate/up、SwiGLU、down 和路由系数。相对 L2 误差：rank 0 为 `2.95e-7`，rank 1 为 `3.01e-7`，两卡输出在主机求和后为 `2.99e-7`。这验证了固定路由下两个真实专家的 W8/A16 本卡贡献。单卡完整 bank 对照仍受 W8 rank-3 布局限制。

## NVLink FP32 归约

`test_qwen4_real_w8_contributions_p2p` 通过 `SHIFTER_QWEN4_EP2_OUTPUT_PREFIX` 读入上面的两份真实本卡输出，并重新上传至两张卡。现有 EP2 探针调用原生 `p2p_sum_contribution_f32` 在两张卡间求和。原顺序、交换 rank 输入和反号三组测试中，每张卡的 67,584 个 FP32 结果均与对应 NumPy 求和逐位相同。EP2 测试文件 24 项通过，`safe_run.sh` 确认新增 Xid 为 0。

## 同一探针内的设备端归约

`qwen4_ep2_bank_probe.cpp` 现在让每个 rank 的 `routed_swiglu` 直接写入本卡 P2P slot。仍保留每卡 MoE 完成后的同步以保证探针的权重与 scratch 生命周期；归约在同一条 rank stream 上提交，两张卡均提交归约后才同步并回读。两步之间没有贡献数据的主机回读或重新上传。复用上面的编译与运行命令，额外输出 `<prefix>.sum.0` 和 `<prefix>.sum.1`。

在双 RTX 2080 Ti 上，33 token × 2048 通道的本卡输出各有 67,584 个值，与此前独立对拍的输出逐位一致；两个设备端归约结果也均与 NumPy FP32 求和逐位一致。`safe_run.sh` 确认新增 Xid 为 0（203 → 203）。这是两位真实 W8/A16 专家、固定路由的集成探针，不是 `TextRun` 的生产接线。真实 top-k、完整 256 专家和生产调用中的归约仍待验证。

## 完整 MoE 算子的 W8 FP32 输出

`topk_softmax_swiglu_moe` 的 W8 channel profile 支持 FP32 `Write`，供后续 EP2 归约使用。其他格式仍走 BF16，FP32 不支持 `AddResidual`。探针使用全零 router logits 检查 top-k 并列、未持有专家掩码和非零 shared 项。对照使用固定路由探针的同权重输出及已知系数（routed 1/8，shared 1/2）。33 token 下两卡相对 L2 分别为 `3.87e-8` 和 `3.73e-8`，`safe_run.sh` 检查新增 Xid 为 0。这一检查单独回读完整 MoE 输出，不等同于完整 MoE 的设备端归约。RankEngine 的双卡 MoE 入口仍未开启。

## 完整 MoE 直接归约

探针让完整 W8/A16 MoE 直接写入各卡的 FP32 P2P slot，再通过 NVLink 求和；中间没有贡献数据的主机回读或重新上传。固定输入下，全零 router 产生并列 top-k，rank 0 的共享项非零，rank 1 用零权重屏蔽共享项。33 token × 2048 通道的两卡归约结果逐元素相同，与按路由系数和单份共享项构造的参考相对 L2 为 `4.64e-8`。`safe_run.sh` 确认新增 Xid 为 0。复用上面的编译和执行命令，完整 MoE 的归约输出为 `<prefix>.complete.sum.0` 和 `<prefix>.complete.sum.1`。本次未验证归约后的残差相加，也未接入生产 `TextRun`。
