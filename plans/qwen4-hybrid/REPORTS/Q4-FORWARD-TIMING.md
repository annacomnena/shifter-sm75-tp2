# Qwen4 four-layer real prefill forward

日期：2026-12-08  
设备：NVIDIA GeForce RTX 2080 Ti，sm_75  
运行时：SM75 CUDA build，TP1，`graphs=false`，MTP depth 0  
公共入口：`_cuda.prepare_recipe(artifact, RecipeOptions) -> reserve -> execute -> release`

## 结论

真实四层链已在 RTX 2080 Ti 上完成 prepare、T=128 smoke、compute-sanitizer
memcheck，以及 T=128/512/1024/2048 的 fresh-state timing。所有 timing 测量调用
都重新执行 `reserve -> execute -> release`，位置连续为 `0..T-1`。四次正式运行的
每组测量 logits 均为 248,077 个有限值且方差非零，Xid 均为 `203 -> 203`。

| T | wall 中位数 ms | CUDA event 中位数 ms | wall token/s | CUDA event token/s |
|---:|---:|---:|---:|---:|
| 128 | 36.433 | 34.665 | 3,513.33 | 3,692.51 |
| 512 | 64.383 | 61.663 | 7,952.39 | 8,303.15 |
| 1024 | 90.165 | 83.806 | 11,356.99 | 12,218.74 |
| 2048 | 155.442 | 149.315 | 13,175.31 | 13,715.95 |

每个 run 使用 warmup 1 次、measurement 3 次，表中取三次 measurement 的中位数。
`wall` 从 reserve 前开始，到公开 execute 返回结束，不包含 release。CUDA event
从 PLE gather/输入 staging 之后开始，到 logits D2H 之前结束，包含模型 GPU 主体，
不包含 PLE CPU gather、输入 staging、读回与 host synchronization。

| T | state B | workspace B | persistent B | prepare s |
|---:|---:|---:|---:|---:|
| 128 | 6,852,608 | 19,660,800 | 2,053,120 | 7.784 |
| 512 | 7,639,040 | 59,755,520 | 3,633,664 | 7.533 |
| 1024 | 8,687,616 | 113,214,464 | 5,741,056 | 7.657 |
| 2048 | 10,784,768 | 220,133,376 | 9,955,840 | 7.551 |

这些吞吐数字只代表四层 prefill 链，每个 run 只计算最后一个 position 的
output head。它们不能乘十推导 40 层模型吞吐。层 3 使用 dense causal attention
surrogate，QSA/indexer 执行缺失，MTP 与 CUDA graph 均未执行。

## 产物与检查

- Artifact：`/tmp/qwen4-4layer-test/qwen4_4l.repacked-ab.shiftr`
- Artifact ID：`5404d9856db2425c82f4c1040b88fd90`
- 文件大小：4,342,592,000 B
- 完整 SHA256：`53abac5adac3d9581348efcaa9375cafdefa9c970193bbd40ab54433b146d0dd`
- Objects/bindings/uses：92 / 3175 / 3139
- 公开词表：248,077
- component bindings：GDN、attention、hyper-connection、PLE、routed MoE 均为
  Qwen4 region

完整 SHA 和 parent payload 验证来自先前的转换/repack CPU 检查。正式 GPU timing
默认不重新读取完整 4.3 GB artifact hash，JSON 中因此显示 `sha256: null`。Artifact
provenance 为空，抽样 checkpoint payload 匹配不构成完整 provenance 证明。

T=128 smoke 结果：wall 中位数 36.433 ms，CUDA event 中位数 34.665 ms。
compute-sanitizer 使用 CUDA 13.0 memcheck 和 blocking launches，单 warmup +
单 measurement 均返回有限 logits，结果为 `ERROR SUMMARY: 0 errors`，Xid
`203 -> 203`。这次 sanitizer profile 的耗时包含 sanitizer 开销，不用于性能表。

## 数值边界

本次 PLE 修复把 checkpoint 的扁平 `[H*C]` BF16 权重在同一连续 payload 上
view 为 kernel 契约要求的 `[H,C]`。真实 T=128 smoke 和 sanitizer memcheck 已验证
该接线能够运行、输出 248,077 个有限 logits，并且 logits spread 和 std 非零。
本次没有新增独立的 PLE CPU oracle，也没有对完整 logits 与官方 Qwen4 逐元素对拍。
因此它证明的是执行接线与有限值 smoke，不是模型数值正确性或端到端 PPL/KL 验收。
四层 artifact 也不构成完整 40 层模型验收。

## fresh-state 契约

每次测量调用均使用新的 state lease。`reserve()` 将 frontier 重置为 0，并在同一
GPU stream 上同步清空整个 per-slot state image，覆盖 GDN、continuation hidden、
PLE conv state，以及存在时的 indexer state。

Paged KV 位于独立 arena，当前 `reserve()` 没有逐字节清空它。连续 positions `0..T-1`
配合 `history_skip=1` 从 position 0 开始，不读取旧 KV history。PLE host history
由位置重写，负 history 初始使用 EOS。此处可支持的结论是：连续前缀 prefill 不会
消费旧历史。任意跳位调用不在本次验证范围内。

## 计时设备与范围

`nvidia-smi` 看到设备 1 也有另一进程活动。正式运行通过 option 固定
`device=0`，runtime 设备识别为 RTX 2080 Ti。计时来自每次运行的 CUDA event 和
公开 execute 的 wall clock，不来自 `nvidia-smi` 利用率采样。运行前后 device 0
占用约 950 MiB，正式 T=2048 的 artifact preparation 报告 resident weights
4,328,434,944 B。

## T=2048 nsys/NVTX

profile artifact 位于 `REPORTS/Q4-FORWARD-TIMING/profile/t2048.nsys-rep`。采集使用
NVIDIA Nsight Systems 2024.6.2，trace 为 `cuda,nvtx,osrt`。warmup 1、measurement 1；
measurement benchmark event 为 156.374 ms，wall 为 163.699 ms。对应 host launch
API 窗口约为 11.701257–11.703326 s，186 次 launch 实际产生 194 个 GPU kernel，
GPU execution span 约为 156.042 ms，与 measurement CUDA event 接近。

CPU NVTX span 不能直接当 GPU 时间。首次 post-mixer 的 322.330 ms CPU span 包含
首次路径阻塞，且不是 measurement。CUPTI correlation 将 kernel 映射到对应 launch；
下表把 measured launch 产生的 kernel 按 host launch 时间、NVTX 栈顺序和执行顺序
做边界估计。值是 kernel duration 之和，并非严格逐 NVTX 或逐层的 GPU sampling。

| 区段 | 次数 | 归属 GPU kernel ms |
|---|---:|---:|
| GDN mixer 0/1/2 合计 | 3 | 70.828 |
| 三个 GDN 后置 post-mixer 与 MoE | 3 | 45.478 |
| 最终 full-attention layer | 1 | 22.682 |
| 层 3 后置 post-mixer 与 MoE | 1 | 17.155 |
| **measured launch 归属合计（含 prefix/finish/head）** | 8 | **156.043** |

post-mixer 区间内同时包含 `moe.topk_softmax_swiglu_moe`，故不能把外层
post-mixer kernel 合计与 MoE 合计相加。measured MoE 单独合计为 31.738 ms。
由 correlation 得到的 194-kernel 汇总如下：

| kernel 类 | 次数 | GPU ms | 占 measured GPU span |
|---|---:|---:|---:|
| MAGMA BF16 GEMM | 42 | 109.317 | 70.06% |
| grouped INT MMA（含 wide） | 8 | 25.208 | 16.15% |
| tiled causal attention MMA | 1 | 4.272 | 2.74% |
| 所有 HC kernel | 41 | 3.389 | 2.17% |
| 其余 GDN、路由、PLE、量化、norm 等 | 102 | 13.856 | 8.88% |

measured MoE 子区间合计 31.738 ms，GPU 时间主要来自 grouped INT MMA、
expert activation quantize 和 router/reduction；MoE 外层还有 HC mix、combine
和最终 output head。全部 194 kernels 汇总中 MAGMA BF16 GEMM 是最大的单一类别，
说明该四层、H=2048 工作负载在 SM75 上高度偏向投影 GEMM，而非 HC、PLE 或
GDN recurrent 小 kernel。

这些 kernel 与 launch 有 CUPTI correlation；候选分层则是按 host launch 时间、
NVTX 栈边界和执行顺序得到的估计，194 个 kernel 的总计包含 prefix、finish 和
output head。它可以识别当前瓶颈类别，但不是严格四层区段划分。若要得到严格
逐 NVTX 的 GPU duration，下一轮应在构建中启用 CUPTI/NVTX kernel correlation，
或增加逐算子 GPU 标记；不能用已移除的 CPU range aggregation 替代。后续优化应
从占 70% 的 BF16 GEMM 及其 shape/tiling 开始，再验证 grouped INT MMA。40 层
扩展成本不能按四层结果简单乘以十，因为层类型比例、attention 递增成本与
output head 占比都会变化。

## 证据文件

- `REPORTS/Q4-FORWARD-TIMING/summary.json`：四档 timing 汇总。
- `REPORTS/Q4-FORWARD-TIMING/json/`：prepare、smoke、memcheck、profile 原始 JSON。
- `REPORTS/Q4-FORWARD-TIMING/logs/`：对应的受保护 GPU 命令完整日志。
- `REPORTS/Q4-FORWARD-TIMING/profile/`：`.nsys-rep`、NVTX CPU 汇总、GPU projection
  和 kernel 汇总。
- `tools/qwen4_layer_prefill_bench.py`：公共 API benchmark 和 JSON 输出入口。

## 复现命令

以下 GPU 命令均须通过 `tools/safe_run.sh`，运行前保留 Xid guard：

```bash
tools/safe_run.sh --timeout 1800 "Qwen4 v2 four-layer T128 compute-sanitizer memcheck" \
  /usr/local/cuda-13.0/compute-sanitizer/compute-sanitizer \
  --injection-path /usr/local/cuda-13.0/compute-sanitizer \
  --tool memcheck --force-blocking-launches --error-exitcode 97 \
  python tools/qwen4_layer_prefill_bench.py \
  /tmp/qwen4-4layer-test/qwen4_4l.repacked-ab.shiftr \
  --mode execute-smoke --device 0 --tokens 128 --context 128 --chunk 128 \
  --warmups 1 --repeats 1
```

T=128/512/1024/2048 的正式运行使用相同命令，去掉 sanitizer 并改为
`--warmups 1 --repeats 3`。T=2048 profile 在 `safe_run.sh` 外增加：

```bash
nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
  --output=/tmp/qwen4-v2-nvtx-t2048
```
