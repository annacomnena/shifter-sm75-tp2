# PERF-05 — MTP MoE 的 TP2 切分与收益边界

日期：2026-12-09
设备：2 × RTX 2080 Ti（sm_75）
产物：`/tmp/qwen4-mtp-real-4l.shiftr`；40L 结论沿用
`/dev/shm/qwen4-mtp-real-40l.shiftr`

## 结论

- Qwen4 MTP 的 MoE 在 TP2 下**按专家切分（EP2）**，不是每个专家内部做
  张量并行：每个 rank 持有 256 个 routed expert 中的 128 个。
- router、shared expert 的 gate/up 以及 stem 等是复制的；rank 1 的
  `shared.down` 被置零，使 shared 项只由 rank 0 贡献。每个 MTP block 在
  MoE 后仍需一次 `p2p_sum_contribution_bf16` 汇总两个 rank 的 routed 专家
  部分。
- 对 MTP 的 `M = k+1` 小窗口，这个切分的**延迟收益接近于零**；它的主要
  收益是显存/权重分片，使 40 层模型能在 2×22 GiB 上运行。
- 4 层实测：同一 MTP draft（k=2，2 个 MTP block）的 TP1 与 TP2 中位耗时
  基本相同，eager 为 4.64 vs 4.63 ms，graph 为 4.78 vs 4.73 ms。MTP
  MoE 的 EP2 没有带来可测的 draft 加速。

## 代码路径

- `native/tp_shard.cpp` 的 `shard_moe_block` 对主模型每层和 `mw.mtp->layer`
  都执行 `partition_range(num_experts, tp_size, tp_rank)`，MTP 只有一层，
  因此每个 rank 拿 128 个 expert。
- 同一函数在 `tp_rank == 1` 时把 MTP `shared.down` 标记为
  `Role::ZeroSharedDown`，避免 shared 项在 EP 求和时重复。
- `native/execution/mtp.cpp` 的 Qwen4 MTP 分支在 `state.tp->enabled()` 时走：
  `regions.routed(..., partial, ...)`，随后
  `p2p_sum_contribution_bf16(*state.tp, 1, columns, block_output, ...)`。
- `native/definition.cpp` 的 `shard_block` 只切 attention/GDN/dense FFN；
  MoE 的 routed expert 由上述 `ExpertBanked` 路径单独切分，router/shared
  不由 `shard_block` 切分。

## 4 层 TP1/TP2 对照

`k=2`、prefill 16、`capacity=1`，丢弃前 2 轮；每轮先 draft 再整窗 target
再 commit：

| 模式 | TP | draft 中位 (ms) | target 中位 (ms) |
| --- | ---: | ---: | ---: |
| eager | 1 | 4.642 | 9.111 |
| eager | 2 | 4.631 | 11.267 |
| graph | 1 | 4.776 | 9.689 |
| graph | 2 | 4.725 | 8.814 |

draft 列对应 2 个 MTP block（`count=2`），是 MTP MoE/attention/QSA/HC 的
直接成本；TP1/T2 差异在噪声内。target 列包含 4 层主模型，TP2 在 eager 下
因 P2P 同步更慢，graph 下才因主模型各层切分而略快；这与 MTP MoE 是否切分
不是同一件事。

40 层 TP1 的权重预算为 25,127,343,104 B（23.40 GiB），超过单卡可用
22,831,955,968 B（21.26 GiB），所以 40L 必须 TP2；MTP 对象约 579 MB，
其中 routed experts 占主要部分，EP2 每 rank 约少存一半 expert bank。
切分的价值首先是“能放下”，其次才是每步少读一部分专家权重。

## 为什么小 M 下延迟收益小

- MTP 每步只验证 `k+1` 个 token（当前 k=2 时 3 行），每 token top-8
  routed expert，两个 rank 各约 4 个 expert；每个 expert 的
  gate/up `512×2048`、down `2048×512`，M=3 时是典型的小 M、权重读取主导
  的 GEMM，kernel 启动、routing、量化和 P2P 同步占比高。
- 把 8 个 expert 分到两个 rank 并不能把固定开销减半，且每个 MTP block
  多一次跨卡 sum；因此 draft 耗时没有下降。
- 主模型 40L 的窗口增量（PERF-03）也显示 M=2..8 每 token 约 1.2–2.5 ms
  主要来自 MoE 与 TP2 `p2p_sync`，而不是专家 GEMM 的算术吞吐。

## 建议

- 保留 EP2 切分：它是 40L 在 22 GiB 卡上运行的显存前提，也与主模型
  MoE 的 EP2 语义一致。
- 若继续优化 MTP 延迟，优先看小 M MoE 的 kernel 启动/量化/routing 与
  `p2p_sync`，而不是取消 MoE 的 TP2 切分；取消切分会增加单 rank 的
  expert 权重读取和显存，通常不会更快。
- 若要验证“单 rank 跑 MTP MoE”是否有收益，应单独做 4L/40L 对照，并把
  shared/router 的复制与跨卡广播成本一起计入。
