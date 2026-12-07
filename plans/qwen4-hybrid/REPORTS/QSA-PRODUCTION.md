# QSA Production 接线审计

状态：**PARTIAL**。配置、权重绑定、持久状态和 keys-only paged cache 已接入并
通过完整 CUDA 构建。新 `qsa_indexer.cu` 尚未达到官方数值、语义和回滚验收门槛，
因此保持未注册；官方 indexer 的执行错误与 sparse attention 生产接线仍未完成。
本报告只更新审计结果，不改 `TASKS.md` 总表。

依据为 Transformers 5.26.0 的 `qwen4_moe` 实现、真实
`models/Qwen4-35B-A3B-FP8/config.json`，以及本仓 CPU references。工作树原有的
HC/PLE/MoE 未提交改动均保留。

## 0. 2026-12-07 收敛实测

在 `components/shifter-runtime/build-sm75` 执行：

```bash
cmake --build . --target shifter_native_ops -- -j2
cmake --build . -- -j2
```

两条命令均退出 0，后者完成模型加载、模型执行、Qwen 配方、`_cuda` 扩展及全部
构建目标。`libshifter_native_ops.so` 为 103,155,136 B，SHA-256
`491a4d04cadb4c1e3f6469fe85cf77a2bd2755c3889d26d8ea595fd2fffccb32`；
`_cuda.cpython-314-x86_64-linux-gnu.so` 为 2,583,008 B，SHA-256
`b52de56732f4dd006ab993f1891cb2b5c9fa63e01e7fff1b7374723c3c03daaa`。
StateImage 编译产生一个已知的类型窄化警告，没有构建错误。

`CUDA_VISIBLE_DEVICES=-1` 下运行下列 CPU 回归：

```bash
python3 -m pytest -q test_qsa_indexer.py test_qsa_consumer.py \
  test_indexer_kv.py test_hybrid_inference.py
```

结果：**113 passed, 6.62 s**。同一环境运行 `test_indexer_cuda.py` 得到
**19 skipped**。本轮没有运行 GPU、数值差分、extent 探针或 memcheck，所以这些
项目均不能计为通过。`tools/safe_run.sh --status` 为 `xid total: 203`、无熔断。

当前新文件的边界：

- `qsa_indexer.cu` 保留为未注册草稿。其 host 同步、持久 frontier、完整候选
  top-k、跨 chunk tail 和 StateImage offset 校验尚未完成生产验收。
- `qsa_indexer.h` 明确标注为 draft，现有运行时不依赖该接口。
- config/state/loading 接线已由完整构建覆盖；它们不意味着 QSA kernel 或
  sparse attention 已运行。
- `TextRun::attention` 仍未调用 QSA；没有生产 caller，也没有稀疏 gather。

## 1. 已完成

- `IndexerConfig` 读取并保留 `indexer_n_heads=4`、`indexer_kv_heads=1`、
  `indexer_head_dim=128`、`indexer_budget=2048`、
  `indexer_compress_ratio=4`，派生 512 个 group 预算、3 个 tail rank 和 2051
  个最大可见位置。
- 每个 full-attention 层绑定 `index_qk_proj [640,2048]`、
  `q_layernorm [128]`、`k_layernorm [128]`。投影 input 使用
  `text/layers/{l}/mixer_input`，policy 为 `A16Only`。
- Decoder state 增加独立 indexer paged cache。StateImage 增加每层、每 slot 的
  BF16 raw tail 和 committed-group frontier，并纳入资源 pinning/复制。
- 新增了最小 op 接口，约定 caller 先完成 `index_qk_proj`，把
  `[512,W]` query 与 `[128,W]` key 的投影结果传给 indexer。这避免了在未确认
  投影兼容性时把错误 combine 固化进 kernel。

## 2. 未注册的 QSA CUDA 草稿

| 位置 | 问题 |
|---|---|
| `qsa_indexer.cu` 的 RoPE 注释 | 有一行以字面量 `+` 开头 |
| `tail.records.backing` | `RecordBatchView` 没有 `backing` 成员 |
| `ops::rope(...)` | 旧草稿把临时 Tensor view 传给 `Tensor&`，该调用无法编译 |
| `qsa_indexer.cu` 来源注册 | 已移出 `softmax_attention/sources.cmake`，不参与构建 |
| `qsa_indexer_workspace_capacity_bytes` | 公式与下面列出的实际分配布局不一致 |

草稿源码已改写并能够独立编译，但尚未达到纳入构建和 production path 的门槛。
完整 CUDA 构建通过只证明现有 config/state/loading 接线可构建，不能证明 QSA
kernel 的官方数值语义或 sparse attention 已完成。

## 3. Indexer 数值语义缺口

官方顺序是：

```text
qk = index_qk_proj(hidden)
q = split(qk)[:512] -> reshape [4,128] -> q_layernorm -> per-token RoPE
k = split(qk)[512:] -> reshape [128]
groups = [mean(k over 4 tokens) -> k_layernorm -> RoPE(group-first cos/sin)]
scores[query,group] = sum_heads(relu(q[query,head] dot k[group])) / sqrt(128)
top-k over complete groups, one selection per query
```

以下列出历史 scaffold 与官方语义的差异，作为未注册草稿仍需验收的清单：

| 项 | 当前行为 | 官方要求 |
|---|---|---|
| projection | 参数存在但 op 内未调用 | caller 必须先执行 `index_qk_proj(hidden)` |
| query norm | 把 `[512,W]` 当作 512 宽的 RMSNorm | 每个 `[128]` head 独立 norm |
| key norm | 对 raw token K 先 norm | 每 4 个 raw token 先 mean，再 norm |
| norm weight | tail kernel 直接乘 weight | BF16 learned RMSNorm 使用 `1 + weight` |
| RoPE | 调用布局错误且未执行有效轮转 | q 每 token；k 使用完整组第一个 token 的 cos/sin |
| RoPE width | config 由 attention `head_dim=256` 派生 64 | indexer 使用同一个 64 宽 M-RoPE，但旋转对象是 128 维 key |
| tail 累积 | 每 token 一个 block，并发读同一状态且无原子/排序 | 跨 chunk 按 token 顺序累积，未满组不提交 |
| complete group | 未生成或写入 indexer cache | mean、norm、RoPE 后写入完整组 |
| score | 未执行 | 4 个 query head、1 个 key head、128 宽 FP32 点积 |
| top-k | 未接到真实 group scores | 完整候选组上每 query 各选 512 组 |

`IndexerConfig` 本身不重复存储派生旋转宽度。生产接线使用主 attention 的
`partial_rotary_factor * head_dim = 0.25 * 256 = 64`，而不从 indexer 的 128
维乘 0.25 得到 32。

## 4. Tail 状态还缺 cos/sin

官方 `prepare_compression_groups` 的 tail 元素实际为：

```text
[raw_k(128), cos(64), sin(64)]
```

新 chunk 填满旧 tail 的未完成组时，官方使用该组首 token 保存的 cos/sin 做
RoPE。当前 StateImage 只保存 BF16 `[128,3]` raw key，没有 tail cos/sin，也没有
组首位置元数据。仅凭新 chunk 的 position 无法重建旧组首 token 的旋转。

需要存储 tail 的 cos/sin，或保存足以精确重建它们的三轴 position metadata。
只保存一个标量文本 position 不足以证明与三轴 M-RoPE 等价。

当前 committed-group frontier 的布局也串层。`plan_state_image_layout` 为 tail
分配 `indexer.layers` 层，但 frontier 调用 `builder.add(..., 1, ...)`，只创建一个
大小为 `[max_concurrency]` 的字段。注释描述的是每层、每 slot，实际结果却是 10 个
full-attention 层共用一份 frontier。该字段必须有 `indexer.layers` 层，访问器也要
接收 layer 参数。

现有 `accumulate_group_tail_kernel` 还有顺序问题。每个 token block 在执行前读取
同一个 `group_offsets[0]`，随后并发写入同一 slot 并并发自增，结果依赖调度顺序。
它不能作为 decode/跨 chunk 的正确 tail 累积实现。

## 5. 选择接口只覆盖一个 query

官方 `scores` 形状为 `[batch, query_length, groups]`，随后对每个 query token
分别执行 group top-k。prefill chunk 中每个 token 的可见集不同。

对 16 个 token、3 个 query、group size 4、budget 8 的官方 helper 实测输出：

```text
query 0: [ 0, 1, 2, 3,  4, 5, 6, 7, 12, 13, -1]
query 1: [ 8, 9,10,11,  4, 5, 6, 7, 12,13,14]
query 2: [12,13,14,15,  8, 9,10,11, -1,-1,-1]
```

当前 `selection` 只有 `[2051]`，仅表达一个 query。即使 B=1，也不能服务
Qwen4 prefill 的 `W>1`。接口和执行路径必须至少增加 query 维：

```text
selection I32 [W, 2051]      或按 W 逐次复用固定 [2051]
```

`select_dense_kernel`/`select_topk_kernel` 也还没有注入
`first_group <= group < complete_groups` 的 packed/causal 候选范围。

当前 `QsaIndexerInputs` 的 `valid_columns [1]`、cache positions 和 RoPE
positions 也不是官方输入。官方选择接收 cumulative `attention_mask`，因为它同时
编码 packed sequence 跳变、padding hole、negative prefix 和 query 的有效计数。
仅凭 cache position 无法可靠重建这些信息，也无法执行最终的 `searchsorted`
映射。下一版接口必须明确传入 admission mask，或限制到这些信息可无损推导的
严格输入域。

## 6. Rank 映射尚未实现

官方先把 group 展开为 up to 2048 token ranks，再加最多 3 个 tail rank，最后：

```text
physical = searchsorted(cumulative_mask, rank, right=True) - 1 + mask[0]
```

`-1` rank 保持 `-1`。packed sequence 的跳变仍用于限制候选 group，负 prefix
仍进入 searchsorted 的最终 offset。

当前 `ranks_to_slot_kernel` 做的是 `rank / committed_groups[0]`，既不是
searchsorted，也不处理 packed prefix。`expand_and_tail_kernel` 有固定宽度，
但没有独立记录真实 non-padding 数，不能把 padding 当成 KV 位置。

## 7. Indexer cache 仍是 K/V 布局

`DecoderState` 用通用 `plan_paged_kv_cache(..., BFloat16)` 创建 indexer cache。
该函数无条件规划 K 和 V 两个 plane，然而 indexer 只需要 128 维 key。

结果有两层问题：

- 当前会为 indexer 多分配一份无用 V plane。
- 旧 `write_indexer_kernel` 仍采用 Hadamard + INT8 + per-row scale 语义，
  与新 BF16 learned-RMSNorm key cache 不兼容。

需要 keys-only 的 paged layout 和独立 BF16 group writer。不能继续复用旧
INT8 indexer writer 后把 score 结果当作官方等价。

## 8. Sparse attention 尚未接入

`TextRun::attention` 仍只调用 dense
`ops::causal_softmax_attention`。没有读取 `selection`，没有把真实选中 token
映射到主 K/V paged cache，也没有处理 prefill 中每 query 不同的选集。

最小 correctness path 应先做朴素稀疏 attention，验证：

- 读取 `cache[selection[q,r]]`，padding/sentinel 的 logit 为 `-inf`。
- 使用真实 BF16/INT8 主 K/V cache、page table 和 packed prefix。
- 短上下文完整候选组不超过 512 且 top-k 选尽全部历史时，与 dense BF16
  attention 等价。
- W>1 时每个 query 使用自己的 selection，保持 causal。

不能把 selection 当成连续 `column_begin + r` 前缀。也不能只验证一个末 query
后宣称 prefill 完成。

## 9. 已运行的 CPU 验证与边界

在禁用 CUDA 的 CPU 环境中已运行：

```text
components/shifter-runtime/tests/test_qsa_consumer.py
components/shifter-runtime/tests/test_qsa_indexer.py
components/shifter-runtime/tests/test_hybrid_inference.py
components/shifter-runtime/tests/test_indexer_kv.py
components/shifter-runtime/tests/test_kv_pool.py
```

结果：**142 passed**。

这些测试覆盖官方 `select_compression_indices` 对拍、2048 token 预算与 512
group 预算、3 tail rank、packed prefix、短上下文 dense 等价锚点和存储几何。
它们没有覆盖真实 indexer cache 数值、W>1 多 query selection、生产 sparse
attention gather 或生产接线。

历史上 `test_qwen4_converter_cpu.py` 曾整体运行得到 **142 passed, 1 failed**。
失败项 `test_qwen4_converter_cli_cpu_resume_and_stale_source` 在恢复时不保留
首次运行的 `--staging-dir`，新 fingerprint 因而判定 staging 设置变化。该记录
只保留为历史状态。QT-03 后续验证已由
`test_qwen4_converter_cpu.py` 的 **10 passed** 和
`test_artifact_resume.py` 的 **23 passed** 关闭，不能把它们描述为当前未修复。

### 2026-12-07 indexer tail probe 补充

新增未接线 probe
`kernels/cuda/softmax_attention/indexer/indexer_tail.cu`。它由测试 fixture
独立编译 kernel translation unit，并链接到测试扩展。源码已列在
`softmax_attention/sources.cmake`，但未加入 native runtime registry，也没有
生产 caller；`ContextDirectory` 接入仍在本阶段边界外。它覆盖 raw key 与 tail
的跨 chunk 合并、每 4 token 的 group mean、learned RMSNorm、消费主 RoPE 的
完整 64 维 BF16 cos/sin、有效前缀输出和 batch slot 隔离。

CPU 侧 `test_indexer_tail.py` 在排除 5 个 native case 后为 **24 passed,
5 deselected**。fixture 先用官方语义计算 32 个 `theta^(-2*pair/64)` 频率，
再把 cos/sin 从 32 复制到 64。该结果既作为 reference，也直接作为 native
当前 chunk 的 `current_rotation` 输入。

进一步收敛把 `IndexerTailInputs` 的 `positions` 改为当前 chunk 的 BF16
cos/sin `[2,R,W,B]`。生产 caller 可把主 RoPE 已生成的旋转表直接传给 tail，
tail 只按 token 拷贝 BF16 值。`IndexerTailGeometry` 的 `rope_theta` 和
`mrope_section` 已删除，kernel 不再调用 `powf` 或 `sincosf`。因为
`current_rotation` 只覆盖当前 chunk，`previous_rotation` 仍是跨 chunk 所需的
持久状态，但不是旋转重算来源。

probe 从官方 `_reference` 使用的同一个 `_sincos` 结果构造输入，并回读
`input_current_rotation`，检查 kernel 未修改该输入。fixture 把
`[B,2,W,R]` 的 logical view 按 native `[2,R,W,B]` 的混合轴顺序布局，并做
双向 round-trip。

最终文件在主机 GPU 上通过 `tools/safe_run.sh` 运行现有 5 个 native case，
结果为 **5 passed, 24 deselected**。严格 rotation 比较全部 bitwise 相等，
probe 回读确认 `current_rotation` 未被修改，Xid 为 `203 -> 203`，新增 0。
keys 的最大绝对差 `0.015625`，对应打印位置的 **1 BF16 ULP**，不表示所有输出
元素均不超过 1 ULP。同一 5 项在 compute-sanitizer
`--tool memcheck --error-exitcode 9` 下为 **0 errors**。

2026-12-07 22:05，主审在外部主机 GPU 上独立复核同一 5 个既有 native
case，使用 `tools/safe_run.sh` 加 compute-sanitizer memcheck。结果为
**5 passed, 24 deselected in 27.68s**，`memcheck 0 errors`，Xid
`203 -> 203`，新增 0。keys 最大绝对差 `0.015625`，打印位置对应
1 BF16 ULP。rotation 严格 bitwise 相等。

此前我运行的最终同源 RoPE 5-case 与 memcheck 输出只保留了命令执行结果，
没有单独保存到 `/tmp/indexer-tail-logs`。该目录现有最新持久化文件仍是
21:42 的旧 `4 passed, 1 failed` 日志，不能用它代表最终结果。最终事实以
22:05 的主审独立复核为准。

## 10. 解锁后的实现顺序

1. 修正 StateImage tail 元数据，加入 cos/sin 或无损 position carry。
2. 将 indexer cache 改成 keys-only BF16 paged layout。
3. 完成 query/key 投影后的 learned norm、完整组 mean/norm/RoPE 和 BF16 cache
   writer。
4. 生成每 query 的 512-group top-k，应用 packed/causal 候选范围。
5. 展开为 2048 ranks + 3 tail ranks，再按官方 searchsorted 映射物理 KV。
6. 接通最小 sparse attention，并先证明短上下文全集与 dense 等价。
7. 增加 B=1、W=1..N、tail 0..3、跨 chunk、packed、slot restore 的 CPU/GPU
   差分测试。
8. 只在 `tools/safe_run.sh` 下运行 GPU 验证，保留 Xid 熔断。

## 11. 结论

本轮把“storage 骨架存在”推进到了“官方语义缺口已逐项定位”，但还没有得到可运行
的 QSA production path。特别是多 query 选择、tail cos/sin、keys-only cache 和
真实 sparse gather 四项属于接口/布局层面的未完成项，不能由填充几个 scaffold
kernel 解决。
