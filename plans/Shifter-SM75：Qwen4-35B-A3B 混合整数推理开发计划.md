# Shifter-SM75：Qwen4-35B-A3B 混合整数推理开发计划

> 版本：v1.1 · 2026-12-06（并行策略、权重放置与投机状态修订）  
> 基线：`annacomnena/shifter-sm75-tp2`，Commit `e3d76a2af81e2932d9c83a29a0b79d092f9097f0`  
> 目标平台：双 RTX 2080 Ti 22 GiB，SM75，NVLink；以每卡实际可用显存为硬约束。  
> 文档性质：供开发 Agent 执行的技术设计、任务依赖和验收规范；非已实现功能清单。

## 0. 执行摘要与总体决策

**2026-12-08 优先级更新：先完成 Shifter 原生 40 层文本生成。** SM75 上的 Transformers 参考路径已用真实 Qwen4 权重完成 40 层 prefill 和一次带缓存的 decode，续写 `1 + 1 =` 得到 ` 2`。Shifter 原生路径已验证四层 forward，其中第 3 层使用 dense causal attention。下一里程碑是加载完整模型，经原生公共入口逐步复现同一提示词的两个 token，并对照两步 logits。随后验证更多提示词和长上下文 QSA，再以完整模型实测决定精度与性能优化顺序。

GDN 投影、分组量化和偏置校正实验暂缓。Qwen3.6 SQ4 下载完成后可核对实际张量格式和绑定，作为后续量化选型的参考。复跑命令和验收步骤见[任务清单](qwen4-hybrid/TASKS.md)，已有局部测量见[投影实验记录](qwen4-hybrid/REPORTS/Q4-GDN-PROJECTION.md)。

继续维护 Shifter 分支，不迁移至 vLLM。冻结现有 Dense 路径，发展新的 Qwen4 MoE Recipe 和可复用的原生整数计算后端。借鉴 Definitive 的 QSA、PLE、SM75 模型适配思路以及 vllm-turing 的高性能执行方法，但不将其作为运行时依赖。

**主要设计：Routed Experts 低比特存储、INT8 计算；Shared Expert 和其他适合量化的 Linear 采用 W8A8；保留 FP32/FP16 数值敏感控制运算；Attention/GDN TP2，Routed Experts 按完整专家分片（EP2）。** 两张卡共同持有完整的逻辑残差输入，分别计算本地专家贡献，再通过 NVLink 合并。第一版不引入 CPU 专家换入换出、不强制全模型 INT8、不以更换 KV 格式为前置条件。EP2 是首选实现，不是预定性能结论：保留专家内 TP2 的同源对照与未来 Hybrid 扩展。MTP 优先分片并复用合法共享权重；普通 Token Embedding 支持 CPU/GPU 放置；LM Head 常驻 GPU，词表分片；N-gram PLE 表默认 CPU 单份共享，查表及传输与 GPU 计算解耦。

**量化工具与推理后端必须同步开发。** 允许从现成 Q8/INT8 模型出发，在 CPU 上离线再量化为 W4/W5/W8 混合权重，不进行微调。现有 SQ 格式作为兼容路径；另立明确的 Progressive Integer W4A8 格式作为自主权重生成路径，避免依赖上游发布专用 SQ 模型。不能把普通 GGUF Q4、NVFP4、SQ4 或 Progressive INT4 当作同一种编码。

### 0.0 v1.1 修订摘要（执行时以本版为准）

- 新增 §5.4–5.5：EP2 / MoE TP2 同源对照、量化分组切分约束与可选 Hybrid Expert Placement。
- 新增 §7.5：统一 GPU/CPU 权重放置规划、每 rank 峰值、MTP/Embedding/PLE 独立预算。
- 扩展 §8.3：N-gram CPU 查表、RAM/mmap、Pinned Staging、UVA、跨 Chunk 与投机历史一致性。
- 新增 §8.5–8.7：Token Embedding、Vocabulary TP2 LM Head、原生 MTP 分片/单卡对照、事务状态回滚与配置契约。
- 更新 §10：显存与 MTP 接口设计前置，原生 MTP 在主模型验证后单独启用；DFlash2 不作为原生 MTP 的同义词。并行策略、权重放置均纳入验收；不允许隐式重复加载共享表或投机权重。

### 0.1 优先级与范围

| 优先级 | 任务 |
|---|---|
| P0 | 冻结 Dense 回归；建立显存、正确性、性能和安全基线 |
| P0 | 实现 Q8 来源解析、CPU 离线再量化、整数重建参考实现；验证已有 SQ4/SQ5 MoE 的 SM75 路径 |
| P1 | 物理专家分片、TP2+EP2、混合量化 Artifact、Grouped INT8 MoE；建立 TP2 专家内切分对照 |
| P1 | Qwen4 架构、Hyper-Connections、CPU PLE、QSA Reference、短上下文正确性；Weight Placement、Embedding/LM Head 接口 |
| P2 | QSA SM75 优化、弹性 KV Pool、MoE Microbatch、长上下文验收 |
| P3 | Adaptive Prefill、计算通信重叠、连续批处理、可选专家级混合精度 |
| P0/P2 | P0 先锁定原生 MTP 权重/状态契约；主模型通过后 P2 开发原生 MTP 分片与事务回滚（显存预算允许才启用） |
| P4 | 独立 DFlash2、可选专家缓存、Hybrid Expert Placement、进一步扩展模型生态 |

**暂缓：** Dense PV 混合精度、Dense SHI4 进一步三乘积优化、全模型 W8 驻留、全量新 CUDA JIT 框架、复杂 All-to-All。已归档实验不得默认开启。

### 0.2 信息口径

- **已核实源码**：来自用户提供的 `shifter-sm75-tp2-sm75.zip`，ZIP 注释中的 Commit 与文档基线一致。以下源码路径以仓库根目录为基准；第 2 节另定义简写。
- **用户实测**：来自项目讨论中的测试报告，未在本文生成环境重新运行 GPU。
- **设计/假设**：新增接口、预算、阈值、布局和性能目标；开发时必须实测，不得写成已支持特性。
- **外部参考**：官方模型配置、Definitive、QServe、vllm-turing 等；引入代码前锁定 revision、检查许可证和完整数值语义。
- 官方 Qwen4 `config.json` 在本次访问中未能获取。第 1 节模型参数沿用此前讨论，必须在任务 Q4-00 中由实际目标 Checkpoint 验证；尤其不得硬编码 QSA 预算单位、PLE N-gram 规则或 Hyper-Connections 的具体公式。

## 1. 基线与目标模型

### 1.1 已有 SM75 成果（保留）

| 项目 | 用户报告 |
|---|---|
| Dense SQ8 / SHI4 | TP2 已跑通；INT8 KV 可用 |
| 最新 GDN FP16 MMA | 默认开启；32K GDN 1296.2 → 787.4 ms |
| 32K SQ8 Prefill | 14323.1 → 13821.0 ms，约 2371 tok/s（32768 token），吞吐约 +3.6% |
| 2K SQ8 Prefill | 2980.3 → 3077.7 tok/s |
| PPL | 2.1683 → 2.1671；仅对报告所用测试集和配置成立 |
| PV 分段混合精度 | 局部 FP16 + 长期 FP32 + FP32 H256；生产收益约 0.4%，未稳定复现，归档 |
| 风险记录 | 多次 Xid 31；主机栈指针、错误内存空间的 ldmatrix、nullptr；MMA 微基准曾计数错误 8 倍 |

要求：所有后续提交必须保持已有 Dense TP1/TP2 路径可用，不允许用新模型适配破坏已验证功能。冻结回归基准的权重 SHA、Tokenizer、KV 类型、Chunk、Context、Slots、MTP、编译器、GPU 时钟与测试脚本。

### 1.2 Qwen4 目标结构（需锁定官方配置）

| 参数 | 计划初始值 |
|---|---:|
| 主模型总参数 / 激活参数 | 35B / A3B（名称口径，实际按配置计算） |
| 层数 | 40 |
| Hidden | 2048 |
| Routed Experts / Top-K | 256 / 8 |
| Expert Intermediate | 512 |
| GDN / QSA 层数 | 30 / 10 |
| Query / KV Heads | 16 / 2 |
| Head Dimension | 256 |
| Hyper-Connections | 四路残差流，低秩 256（待配置确认） |
| QSA Indexer | 参考历史讨论：4 heads、D128、group/compression 4；选择预算必须核对单位与局部块规则 |
| PLE | 约 20.5B 额外参数，CPU 驻留优先 |
| Token Embedding / LM Head | 候选 V=248320、H=2048；此前讨论为不绑权重，必须查实际 tensor alias |
| 原生 MTP | 候选 1 个可循环预测层、约 2B 额外参数、复用主 Embedding；具体 MoE/QSA/HC/LM Head 及 PLE 行为由参考实现确认 |
| N-gram PLE | 候选 bigram/trigram 各 8 hash heads、每 head D128、合计 D2048、约 20.5B 参数；注入层、表布局与哈希规则由 Q4-00 确认 |
| 投机解码 | 原生 MTP 优先；DFlash2 独立后续模块，分别验证，不假设可直接替换 |

本计划只在确认真实 Checkpoint 的架构、张量和参考 Forward 后锁定这些值。GDN head 数、归一化、共享专家门控、输出缩放、RoPE、QSA 可见性、Tokenizer 特殊 token 均由配置及参考实现决定。

### 1.3 目标矩阵形状与工作负载

采用逻辑矩阵 W[N,K]、X[M,K]、Y[M,N]，不等于 Shifter 物理布局。

| Projection | N | K | M 扫描 |
|---|---:|---:|---|
| Routed Gate/Up | 1024 | 2048 | 1,2,4,8,16,32,64,128,256,512 |
| Routed Down | 2048 | 512 | 同上 |
| Shared Gate/Up | 1024 | 2048 | 1–8192 |
| Shared Down | 2048 | 512 | 1–8192 |
| Attention/GDN Linear | 从配置推导 | 从配置推导 | Decode、Prefill 分开测试 |

单专家平均 M=C×8/256=C/32；C=2048 时平均 64，C=8192 时平均 256。实际 M 分布可能高度不均匀，不能只用均匀路由跑分，也不能假设每卡恰有 4C 个 assignments。

## 2. 源码审计与复用边界

以下路径简写：`R = components/shifter-runtime/src/shifter/`，`T = components/shifter-runtime/tests/`，`Q = components/shifter-quant/`。

| 已核实位置（相对于 R，另标明 Q/T） | 证据与行动 |
|---|---|
| `recipes/shifter/qwen3_5/native/definition.cpp:172` | 明确拒绝非 Dense 的 TP2；不能仅删除 guard，必须实现完整分片 |
| `recipes/shifter/qwen3_5/native/tp_shard.cpp` | 已有 Dense 行列分片、布局对齐和 GDN Conv 分片；新增 Expert Bank 专家轴切分 |
| `recipes/shifter/qwen3_5/native/load.cpp` | expert bank device 放置和 bind；现有设备放置不等于物理专家切分 |
| `recipes/shifter/qwen3_5/native/expert_weights.cpp` | 可复用专家权重管理，扩展物理本地 Bank |
| `recipes/shared/native/common/moe/weights.cpp:155–185` | Resident bank 有全局 ID 的 offset/mask；Gate/Up、Down 要求共同 plane offset |
| `native/include/shifter_native/ops/moe.h` | 全局 Top-K、Subset、FP32 Write、shared term；不重新归一化局部专家，Graph 生命周期契约已有 |
| `regions/shared/cuda/moe/operands.cpp` | 2048/512/256/8 的低比特组合已注册；全 INT8 Routed 当前仅允许 A16Only；Shared INT8 已注册但实际 A8 Dispatch 仍需验证 |
| `regions/shared/cuda/moe/kernels/cuda/groupwise_int/` | `channel_grouped.cuh`、`channel_quant.cuh`、`channel_a8.cuh`、`grouping.cu`、`grouped_swiglu.cu`、`token_swiglu.cu`、`workspace.h` |
| `Q/include/shifter_quant/cuda/mma.cuh` | SM75 S8 `m8n8k16` 四条拼成较大逻辑 MMA；S4 `m8n8k32`；FP16 fallback 需要核查真实操作数精度 |
| `weights/adapters/native_artifact/formats.py` | Pquant channel 格式 registry，包括 G8 2-bit correction 的 SQ 相关格式与 INT8 channel |
| `weights/adapters/sq/codecs.py` | `pack_sq/unpack_sq` 对既有整数 code/state 进行打包；不是 BF16/Q8 到 SQ 的完整量化器 |
| `weights/adapters/sq/prepare.py` | 既有 mapped weight 重排、Artifact prepare；复用 I/O，不误认成新权重编码器 |
| `weights/adapters/ggml_mapped.py`、`ggml_qwen35.py` | 现有 GGUF/map 读取与适配；Qwen4 map 需扩展 |
| `kernels/cuda/softmax_attention/dense/causal_cache/int8/plan.cpp` | 现有 Dense INT8 Attention 计划；新增 Qwen4 TP2 H8/KV1 几何并验证 |
| `recipes/shifter/qwen3_5/cuda.cpp:564–576,664–668` | Context/slots 预留 KV；TP 双 Slot 按最大 chunk 等分配；补充完整显存预算 |
| `recipes/shifter/qwen3_5/native/program/planning/startup.cpp`、`program/resources.cpp` | Workspace/Arena 规划和分配；扩展多个生命周期和 microbatch |
| `runtime/scheduler.py:433` | `_prefill_budget()` 已有动态预算；mixed 默认最多 512 token；扩展而非重写 |
| `kernels/cuda/elementwise/p2p_allreduce.cu`、`native/include/shifter_native/ops/p2p_allreduce.h` | TP 通信基线；异步多在途时需重审 slot/epoch/stream 契约 |
| `recipes/shifter/qwen3_5/native/load/mtp.cpp:5–15` | 本次修订直接核实：`bind_mtp()` 绑定 `mtp/layers/0/`，`out.token_embedding = target.token_embedding`、`out.output_head = target.output_head`；可借鉴共享对象语义，不能推定 Qwen4 权重同名或同形状 |
| `recipes/shifter/qwen3_5/native/execution/mtp.cpp:77–103,178–323` | 已有 MTP stem、history、forward、propose；stem 接受外部 BF16 input_embeddings，否则调用 `ops::embedding()`；复用接口思想，QSA/HC/事务语义需要新适配 |
| `native/include/shifter_native/ops/embedding.h`、`kernels/cuda/embedding/` | 已有设备端 embedding 接口；Host gather、GPU cache、异步查表是新增设计 |
| `T/test_mtp_transactions.py` | 已有验证不得重复 commit、非法 accepted prefix、batch commit/cancel 的事务回归；扩展 Qwen4 PLE/QSA/HC/GDN 状态与双卡一致性 |
| `T/native/moe_projection_probe.cu`、`T/test_native_moe_projection_cuda.py` | 复用 MoE 测试入口；扩展整数编码、EP2、异常路由与真实生产形状 |

现有 API 的数学契约优先于新设计。新增格式先扩展 schema/registry、容量查询、operand 验证、序列化和测试，再注册 Dispatch。不得通过放宽检查来掩盖尚未实现的 Kernel。

## 3. 混合量化与统一整数后端

### 3.1 两条离线权重路线

**路线 S（复用基线）**：使用现成合法 SQ4/SQ5（Gate/Up SQ4、Down SQ5）及 INT8 channel Shared/Dense。先验证已有低比特 MoE Kernel。若现有 SQ 权重无法合法生成，不阻塞路线 P。G8/A1S1 与 G8/INT2、G16/A2S2 格式必须各自对应真实解码公式。

**路线 P（自主生态主线）**：从已有 Q8_0、合法 channel INT8 或 FP8 来源读取近似浮点权重，必要时重新建立 per-output-channel INT8 表示；压缩 Routed Expert 为可整数重建的 W4/W5，非专家保持 W8；实现自己的版本化 Native Artifact 编码。采用 QServe 式思路，但不宣称与 QServe 文件格式二进制兼容。优先做 CPU 无校准再量化，再添加校准数据和敏感性分析。第一版 P 不使用在线 Hadamard，减少与专家共享输入量化冲突。

| 组件 | 初始目标 | 约束 |
|---|---|---|
| Routed Gate/Up | SQ4 或 Progressive W4A8 | 不在每组切断 INT32 累加 |
| Routed Down | SQ5 或 Progressive W4/W5A8 | 比较 W4 与 W5 精度；现有 SQ profile 不直接接受全 W4 Down |
| Shared Expert | W8A8 | 首先核实 A8 Dispatch，必要时新增 |
| GDN / Attention Linear | W8A8 | per-channel scale + 动态 per-token A8；保留既有 SQ8 路径 |
| Router、HC、Norm | 保留来源精度；关键累加 FP32 | 已量化来源不可凭空恢复原始 BF16 |
| QSA Indexer | Reference FP16/FP32，后续 INT8 | top-k 选择的精度独立验收 |
| GDN Recurrence | 已验证 FP16 MMA + FP32 state | 不改持久 State 契约 |
| KV | 初始 INT8 或 reference 高精度 | QSA correctness 先于 cache 精度优化 |
| PLE | 保留来源编码，CPU RAM/mmap | 按真实 tensor 规模和索引加载 |
| Token Embedding | 保留来源精度，RAM 或 GPU | 查表权重不要求 A8 GEMM；主/Draft 合法共享 |
| LM Head | W8A8 候选，GPU vocab TP2 | 分布式 sampling 正确性优先；必要时保留高精度 |
| 原生 MTP | Routed W4/W5A8、适合的 Linear W8A8；敏感控制保持来源精度 | 先审计，主模型基线不加载；独立启用与质量验证 |
| DFlash2 | 后续独立阶段 | 不与原生 MTP 混用 |

### 3.2 原生整数 GEMM 数值契约

设 X[m,k]≈a_m A8[m,k]，W[n,k]≈s_n R8[n,k]，其中 a_m、s_n 为浮点 scale；R8 为实际参与 MMA 的有符号 INT8。

```text
W8: R8 = stored_int8
W4/5: R8 = integer_decode(code, group_metadata)
I32[m,n] = sum_k A8[m,k] * R8[n,k]
Y[m,n] = a_m * s_n * I32[m,n] + bias（若有）
```

- 组 scale/zero point 只能参与整数重建；per-output-channel 浮点 scale 在主循环外执行。
- INT4×INT8 在 SM75 不是直接硬件指令；W4A8 必须在 MMA 前重建 INT8。不得把 INT4 Tensor Core TOPS 当作 W4A8 的实际算力。
- 验证 INT8 重建范围、整数中间值范围、饱和语义和 INT32 累加上限。保守上界 K×max|A8|×max|R8|，当前 K2048/512 在正常 int8 范围内安全，但新 geometry 必须检查。
- 重建优先在寄存器或短生命周期 Shared Tile，禁止默认将全模型或整个 Expert Bank 扩展 INT8 驻留。可允许受预算控制的临时块/缓存对照实验。
- SQ Protected A8、Flat A8 与 P 格式属于不同激活契约，不得以名称相近假定可互换。
- SM75 无原生 BF16、TF32、FP8 Tensor Core；必要时明确做 FP16 转换，整数路径不得静默回退 A16。SASS 验证 IMMA 及实际运行 Dispatch。

## 4. Q8 → W4/W8 离线转换器（无需微调）

### 4.1 输入、能力与限制

| 输入 | 处理 |
|---|---|
| GGUF Q8_0 | 按真实 block codec 反量化（常见每 32 权重一个 FP16 scale）；重新求 channel scale；不能原样当作 channel W8A8 |
| Per-channel INT8 | 验证 scale、zero point、输入平滑/旋转契约后，可以直接压缩整数代码；不兼容时先解码 |
| SQ8 | 读取其输入/输出 scale 和已有变换；若能保持同一契约可直接压缩，否则解码并重建；不猜测 SQ4 state |
| FP8 | 按实际 E4M3/E5M2 及尺度解码，再建立整数表示；不直接转换比特模式 |
| BF16/FP16 | 作为可选高精度来源和对照，不作为必须下载的前置条件 |

无训练、无反向传播、无 GPU 依赖的权重误差优化可以完成转换；激活校准可使用少量推理样本，不等于微调。Q8 已有的量化误差不可恢复，再量化可能比原始 BF16→目标格式差。若来源已将 Router、PLE、HC 等量化，则“保留”指保留其来源精度或解码后的近似值，不意味着恢复 BF16 checkpoint。

### 4.2 自主 Progressive Integer Codec v1（建议格式，非现有 SQ）

定义对称 channel scale s_n 与 per-group 整数 scale d、零点 z：

```text
q8 = clamp(round(W / s_n), qmin8, qmax8)
q4 ∈ [0,15]
r8 = d * (q4 - z)         # 先使用 int16/int32 参考计算
W_hat = s_n * r8
```

v1 候选 q8 范围 [-127,127]，对称 z=8 或枚举 z=0…15，d 为正整数。零组专门处理（例如 d=1, q4=z）。W5 的码域改为 [0,31] 并定义独立格式 ID。对每个 group，枚举允许的 d、z；计算最接近目标 q8 的 code；排除所有重建超范围的组合；最小化真实浮点权重误差或加权误差。确定固定的 tie-break、round-to-nearest 规则和异常输入处理。若未来采用 QServe 式保护范围及 packed byte 算术，须单独证明乘法、减法等中间步骤不溢出；不得仅证明最终值范围。

```python
# CPU reference pseudocode，先正确、后向量化
for row in matrix_rows:
    s = choose_channel_scale(row)  # 初版 maxabs/127，可搜索 clipping
    if s == 0:
        s = 1.0
    target = round_and_clip(row / s)
    for group in split_k(target, group_size):
        best = None
        for d, z in legal_integer_candidates(bits):
            q = clip(round(group / d + z), 0, 2**bits - 1)
            r = d * (q.astype(int32) - z)
            if not in_int8_range(r):
                continue
            error = weighted_squared_error(group, r)
            best = deterministic_argmin(best, error, d, z, q)
        emit_packed_codes_and_metadata(best)
    emit_channel_scale(s)
```

初版 group size 扫描 32/64/128；若每组用 d、z 各 1 byte，则 group64 额外 0.25 bpw，group32 额外 0.5 bpw（不含 channel scale、padding）。可选对称 z 常量减去零点元数据。编码成本实际由 writer 统计，不硬编码 4.5 bpw。对于既有 SQ 格式，必须用相应 code/state 的精确解码参考，搜索合法编码，或者复用原作者 encoder；不得复用 Progressive 的 q4/d/z 字节作为 SQ。

### 4.3 可选校准与专家级混合精度

1. 无校准：按相对 Frobenius 误差、最大误差、各 channel 误差分布排序，生成 W4/W5/W8 候选。
2. 有校准：在固定模型和 tokenizer 上收集各层实际 routed 输入、专家访问频率、激活异常值；以 `||X(W-W_hat)^T||`、SwiGLU 后 Down 输出误差和全层输出误差评估。
3. Shared input smoothing：同层 Gate/Up 专家与 Shared Expert 尽量共享可兼容输入变换；对 Down 独立校准。先测不平滑 Flat A8，再引入 smoothing；不强制所有专家共享不合适的 scale。
4. 按显存预算分配 W8 敏感专家（例如初次扫描 0/5/10/20%）；优先比较单位额外 byte 的质量收益，并考虑各 rank 容量平衡。
5. 第一版固定模块级精度，专家级混合需增加按格式分桶、不同 plane offset、Grouped Dispatch；未实现时不得生成不可加载的混合 Artifact。

### 4.4 工具目录和 CLI（提案）

```text
tools/quantization/
  convert.py              # CLI: streaming、resume、预算、配置
  readers/gguf_q8.py
  readers/channel_int8.py
  readers/safetensors.py
  codecs/channel_int8.py
  codecs/progressive_int.py
  codecs/sq_reference.py  # 合法格式的 reference encoder/decoder
  calibration.py
  sensitivity.py
  manifest.py
  validate.py
```

Native Artifact reader/writer/schema 保持在 R/weights/adapters/；工具调用同一库，不实现第二套不兼容的 loader。示例 CLI 仅是待实现接口：

```bash
python tools/quantization/convert.py \
  --input /models/qwen4-q8.gguf \
  --output /models/qwen4-hybrid-native \
  --profile progressive-hybrid-v1 \
  --routed-gate-up w4a8 --routed-down w5a8 \
  --group-size 64 --shared-expert w8a8 --linear w8a8 \
  --keep-control-weights --ple preserve --streaming --resume
```

Artifact 必须记录 source checkpoint/revision/hash、tokenizer hash、architecture config、codec version、张量逻辑 shape/stride/layout、expert ID、精度、scale/zero-point 类型、端序、alignment、每个 plane offset/extent、输入变换、实际 bpw、转换命令、校准数据版本（若使用）、输出 hash。原子提交、断点续传、临时文件清理；逐 tensor/专家处理，避免完整模型同时展开。启动前检查可用磁盘及 RAM；不自动下载 113GB 源模型或清除既有模型。输出报告精确区分 GB 与 GiB。

### 4.5 量化工具验收

- 每个支持 codec：小整数穷举、随机合法输入、极端值、零组、非对齐或拒绝、负值、边界 rounding、pack/unpack round-trip。
- 新旧编码 schema 不可误读；未知版本和不完整 tensor 必须 fail closed。
- CPU decoder 和 GPU decoder 对每个整数 code 完全一致；整数 MMA 对 CPU int64 参考完全一致（可证明无溢出时）。
- 从 Q8 同源比较 W8、W4/W5/W8：记录权重误差、矩阵输出误差、PPL、KL 和实际任务表现。若无 BF16 参考，只能称相对 Q8，不可称相对原始模型。

## 5. TP2 + EP2：物理分片与执行契约

### 5.1 初始拓扑

| 模块 | 分布 |
|---|---|
| QSA 主 Q/KV、GDN projections/state | TP2（Q8/KV1 每 rank 为待配置确认的计划值） |
| Routed Experts | 每层 128 个完整专家 / rank；第一版固定 0–127 与 128–255 |
| Router / HC / 残差 | 逻辑复制；控制输出须一致 |
| Shared Expert | 第一版 Rank 0 计算并加入局部贡献；后续改均衡 TP 或其他分布 |
| QSA Indexer | Reference 复制；后续按 Query Rows/Heads 分片 |
| PLE 表 | CPU 共享，GPU 只接收必要的 gather 结果 |

这里 TP2 与 EP2 使用同一对 GPU，不是 TP×EP=4 卡。两个 rank 的 Hidden State 都完整，因此无需首次实现 token All-to-All；只需要在同层 mixer 输出和专家输出边界进行相应规约。若未来引入 token sharding/DCP，需另行设计数据路由。

### 5.2 全局 Router → 本地贡献

```text
replicated x
  → global top-k (logical E=256, K=8)
  → same IDs and coefficients on both ranks
  → rank-local subset mask + physical bank lookup
  → local expert weighted sum (FP32 Write)
  → shared expert term added exactly once
  → AllReduce of contributions
  → residual / HC post-mix exactly once on each replica
```

严禁 rank-local Top-K 或对子集系数重新 softmax；局部无 assignment 时输出零（若本 rank 有 shared 则仅 shared）；边界 tie-break 遵循实际参考实现。原有 `ExpertSubset`、`routed_swiglu` 的 FP32 Write 与共享 overload 是直接可用的执行契约，但 Qwen4 Router 是否完全同一公式必须先核实。不要把 `AddResidual` 放在 AR 前导致残差加倍。FP32 通信作为数值参考；若使用 BF16 通信需有显式转换和误差验证，不能将 FP32 指针交给现有 BF16 P2P kernel。

### 5.3 物理加载和 Offset

`ExpertSubset` 只是执行限制，不减少完整 Bank 占用。实现 load-time 按专家轴切分，避免两个 rank 先各自加载完整 Bank 再丢弃。建议存储 global ID→local index 的 I32 map，未拥有 ID 为 sentinel；Gate/Up 和 Down 保留独立 plane descriptors。现有共同 offset 约束可先通过布局满足，若会产生过大空洞，则扩展 metadata 和所有 reader/kernel（schema 版本更新）。

验收：每卡真实权重 bytes、Global ID 映射及 owned mask 可打印；随机路由、全流量集中某卡、空 rank、重复/非法 ID、padding 和不对齐矩阵；TP1 全专家与 TP2/EP2 参考输出对拍。两卡实际分布与加载清单逐层一致。不得只用 mask 证明显存减半。

### 5.4 MoE TP2 对照路径（必须纳入设计；EP2 先落地）

本项目仅有两张 NVLink GPU，不能直接套用多机 Wide-EP 的优劣结论。两 rank 都持有完整 Hidden State 时，MoE TP2 和 replicated-input EP2 都可用一次 `[M,H]` 输出规约，无需专家 token All-to-All；区别主要为 GEMM 几何、权重解包、负载分布、临时数据和规约顺序。

| 指标（H2048、I512、E256、Ktop8，待配置确认） | MoE EP2 | MoE TP2 |
|---|---|---|
| 本地专家权重 | 128 个完整专家 | 256 个半专家 |
| Gate/Up 合并逻辑 W[N,K] | [1024,2048] | [512,2048]（每支 I/2=256） |
| Down 逻辑 W[N,K] | [2048,512] | [2048,256] |
| 本地 assignment | 平均 4M，最坏 8M | 固定 8M 个半专家 assignment |
| 权重主体容量 | 约半模型 | 约半模型（额外 scale/padding 可能不同） |
| 负载均衡 | 受路由分布影响 | 两 rank 形状一致，理论较均衡 |
| 专家输出规约 | 各 rank 完整专家贡献求和 | 各 rank 半专家 Down 贡献求和 |

TP2 分片必须使 Gate/Up 的同一 intermediate 区间配对；Down 沿 K 轴使用对应区间。SwiGLU 在本地完成，Down partial 乘原 global route coefficient 后汇总；bias/共享专家/残差只能计入一次。W4/W5 分组边界、Scale/Zero Point、旋转块、pack alignment、保护激活及 correction plane 均需审计。优先从同一全尺寸量化 Artifact 作合法物理切片；如果编码的变换跨越分片边界，先证明等价切分或明示不支持。禁止为了对照偷偷对半专家分别重校准；若 A8 Down 的 per-token scale 依赖完整 intermediate，应使用全局一致 scale（可能新增归约）或明示局部 scale 是不同数值契约、单列质量和通信开销。不可把所有 TP2 都宣称只有一次通信而忽略这个条件。

专项实验 EP-03：相同 checkpoint/codec、全局 route IDs/coeff、输入序列，比较低并发 Decode（B=1/2/4/8）、Prefill C=512/2048/8192、真实路由与均匀/集中/极端路由。报告每 rank assignment、有效与执行 MAC、最大 rank critical path、M/N/K、padding、通信 bytes/calls、工作区峰值、P50/P95 TPOT/TTFT、端到端 tok/s、相对误差。必须包括低 M 与路由偏斜。均匀路由的 EP2 上限不等于真实吞吐。优先用 synthetic 和实际路由 trace 验证，不需要再下载整套模型。最终策略通过端到端 Pareto 选择，而非预设 EP 永远优于 TP。

### 5.5 静态专家均衡与 Hybrid（后续）

默认 `ep2`：固定每层 0–127/128–255 做正确性基线；后续基于真实路由 trace 做容量约束的静态专家摆放（同时考虑共激活、Prefill/Decode、多领域负载）。绝不改变模型 Top-K 或权重系数来达到均衡。允许 `tp2` 或 `hybrid` 后端，但第一版不做运行中迁移。Hybrid 可将少数热点专家分片 TP2、其余 EP2；每个专家须有唯一逻辑贡献且物理占用可查，局部 EP 与 TP partial 在相同规约边界汇总。增加 placement manifest、schema、dispatch、量化兼容性及混合空 rank 测试。只有 EP-03 证明负载偏斜是显著瓶颈且收益覆盖额外复杂度才实现。

## 6. SM75 MoE Kernel 实现

### 6.1 基线验证和新增 Dispatch

使用现有 `T/native/moe_projection_probe.cu` 与合成 SQ4/SQ5 合法 code/state。验证 `mma_s8` 分片、`cp.async` 同步替代、BF16→FP16/INT8、scale、shared memory 与 register budget、barrier、global address space。SM75 64 KiB shared/SM、65536 32-bit registers/SM、255 regs/thread、32 warps/SM；具体 per-block 资源及 allocation granularity 以设备查询和编译结果为准。

扩展格式 registry、geometry、capacity、operand validation、load、dispatch。建议先完成 W8A8 Routed 参考（当前 A16Only 限制），便于验证新 P W4/5A8 与展开后 W8A8 的等价性。SQ4/SQ5 原路径并行验证；P codec 用 tile 内整数 decode；不优先做新 SHI4 MoE。

### 6.2 Kernel 选择与流水线

```text
Global Route → Local Filter → Count/Scan → Token/Expert Grouping
 → Gate/Up A8 Quantization → Grouped INT8 MMA
 → SwiGLU → Down A8 Quantization → Grouped INT8 MMA
 → FP32 weighted reduction → TP/EP merge
```

M 小候选 DP4A/GEMV 或小 Tile IMMA；M 中等选小 Tile；M 大选 Grouped MMA。初始阈值 M=8、64 只是搜索点。区分真实有效 M 与 padding M；比较按 expert 分桶、persistent job queue、token dispatch；不使用固定平均 M 预测吞吐。共享 Gate/Up 的 A8 输入仅在量化契约相同且实际 layout 支持时实现；Down 输入不能跨专家共享。

Benchmark 必须包含完整 routing、grouping、quant、decode weights、Gate/Up、SwiGLU、Down、weighted sum；基线含展开的 W8A8、合法 SQ A16、同格式 INT8、可获得的 Marlin W4A16（外部对照，不强制安装）。输出有效/执行 MAC、M/N/K、kernel calls、SASS IMMA/HMMA、shared/reg/spill、DRAM 和 SM 指标、wall time、峰值显存。所有量化格式分别报告误差。

## 7. 显存规划、弹性 KV 与 Chunk

### 7.1 容量预算（先验证 Checkpoint）

按 40×256×3×2048×512 = 32,212,254,720 Routed 参数，正好 30 Gi 参数。EP2 每卡 15 Gi 参数。以下为编码主体，不含 metadata、scale、padding 与其他权重。

| Expert 方案 | 平均 bpw | 每卡 GiB |
|---|---:|---:|
| BF16 | 16 | 30 |
| INT8 | 8 | 15 |
| W4 纯 code | 4 | 7.5 |
| W4 4.5 bpw | 4.5 | 8.4375 |
| SQ4 Gate/Up（4.25）+ SQ5 Down（5.25） | 4.5833 | 8.59375 |
| 80% 4.5 bpw + 20% 8 bpw | 5.2 | 9.75 |

SQ G8 correction 为每 8 个权重 2 bit，即 +0.25 bpw；真实文件额外有输入/输出 scale 等，不把表格当作最终占用。建议开发目标为每卡稳定运行余量 ≥ 2 GiB（非硬件保证，按 cudaMemGetInfo 最小值及服务 SLO 调整）；高并发需更大 KV pool。不要使用双卡总剩余替代单卡最小剩余。

| 项目 | 初始工程预算（每卡） |
|---|---:|
| 专家编码主体 | 8.59 GiB |
| 其他权重、元数据 | 3.0 GiB（待实际 manifest） |
| Workspace、TP buffers | 1.5 GiB（待 planner） |
| KV + Indexer Cache | 4.0 GiB（可调） |
| State、Context、Graph、其他 | 1.5 GiB（待实测） |
| 合计 / 22GiB 余量 | 18.59 / 3.41 GiB（纯预算情景） |

PLE CPU 表约 20.5B 参数的实际 bytes 由存储格式决定，不全部 pin。若系统内存或磁盘不足，先验证 synthetic/小规模张量，不启动全模型转换。

### 7.2 实际分配审计

P0 增加每 rank 的 resident_weights/state/workspace/persistent/output/derived_projection/library_weights/library_workspace/tp_slot_bytes/graph/unattributed 分类，明确子项不重复加总（如 packed scratch 属于 Arena）。记录启动前、load 后、graph 建立后、prefill 峰值、并发 decode；对 cudaMemGetInfo 与 nvidia-smi 差异解释。预算必须包括加载/重排时短暂双份权重、Arena 对齐和 allocator 开销。准入失败应在分配前报错而非 OOM 后重试。

### 7.3 MoE Workspace

现有 `groupwise_int/workspace.h`：A=8C，`grouped_io` BF16 H×A，`grouped_activation` channel 情形 4×I×A bytes（与 routed_sum 取 max），`channel_down` (I+264)×A bytes。H2048、I512 下前三项为 55,360 bytes/token =54.0625 KiB/token。

| C | 三项容量/卡 |
|---:|---:|
| 1024 | 54.06 MiB |
| 2048 | 108.13 MiB |
| 4096 | 216.25 MiB |
| 8192 | 432.50 MiB |

不含 grouping metadata、shared workspace、其他 Arena。EP2 不自动把 A 减半；第一版按本卡最坏 A=8C 分配，再实现 assignment budget 或安全分段。

建议新增独立参数（均为待实现）：`max_prefill_chunk`、`moe_microbatch_size`、`linear_microbatch_size`、`moe_assignment_budget`、`kv_pool_bytes`、`max_context`、`max_sequences`。先串行拆分 MoE/Layer Tail，复用小 Arena；Attention/GDN 保持大 chunk 语义；完整 hidden buffer 与 HC streams 仍按 mixer chunk 规划。后续双缓冲只复制必需的 microbatch scratch，不复制全部 Arena。

### 7.4 KV/Indexer Pool 与调度

主 K/V 若为 INT8，10 层、每 rank 1 KV head、D256，裸 KV 为 5 KiB/token/rank；32K=160 MiB，128K=640 MiB，1M（1048576）=5 GiB。必须另计 Indexer cache、scale、页对齐、GDN State、投机分支；QSA 稀疏计算不意味着历史 KV 自动变小。

把逻辑 max_context 与物理 page pool 分开，统一设备级池、每序列 page table、准入/释放、pin/refcount、prefix sharing、eviction 策略、事务回滚。跨 rank 页分配需要一致逻辑 ID 和生命周期；不能在仍有 CUDA Graph/stream 消费时释放。不得用“每序列只用了 X token”直接推断实际 CUDA allocation 已减少；需要显式缩小物理 pool，或将空闲页用于新增请求。

Adaptive Prefill 利用现有 `_prefill_budget()`：物理最大 chunk 固定在可负担的容量，调度按剩余长度、历史 L、decode 队列、可用 pages、延迟 SLO 选择 C∈{256,512,1024,2048,4096,8192}（候选）。Dense 成本模型可用 aC+bCL+cC²+d，QSA 要单独拟合 indexer/Top-K/gather/sparse 计算，不能直接使用 Dense 的 O(L²) 假设。先实测最新版本各 C 的峰值与 throughput，自动预算不应通过任意扩大预分配实现。

### 7.5 Weight Placement Planner（GPU / CPU / SSD）

以唯一物理 allocation/storage ID 统计 resident bytes，区分逻辑引用、量化元数据、replicated/sharded、共享 Host mapping、mmap RSS、pinned bytes 与 staging。每 rank 独立峰值；不能把 MTP alias、embedding/head 的多个引用当作多份权重，也不能把不同 tensor 因同 shape 误当作 alias。输出可审计 manifest：tensor ID、owner rank、dtype/codec、shape、logical/physical bytes、alignment、alias target、CPU/GPU location、生命周期、加载临时峰值、host pinned 预算。主模型加载之前，预留 CUDA Context、运行时安全余量、KV/Indexer Pool、GDN State、MTP（若启用）以及 workspace；预算不满足则缩小池/Chunk 或关闭可选模块，绝不静默退化成 CPU 专家 offload。

| 组件 | 默认工程策略 | 约束/备选 |
|---|---|---|
| QSA/GDN Linear | GPU TP2 | 保留原生整数线性层 |
| Routed Experts | GPU EP2 | TP2 对照，Hybrid 后续 |
| Shared Expert | 首版 Rank 0，后续 TP2 | 一次逻辑贡献 |
| Router/HC/Norm | GPU 复制 | 小权重，优先正确性 |
| Token Embedding | auto：有 MTP 时优先 GPU、显存紧张用 CPU | GPU replicated/vocab-sharded、CPU Gather、热点缓存分别测 |
| LM Head | GPU vocab TP2 | W8A8 候选；不默认 CPU offload |
| PLE 大表 | CPU 一份共享、RAM/mmap | 有限 pinned staging；SSD 仅可选且需测 |
| PLE 小型 Projection/Gate/Conv | GPU | 按 HC/层级契约复制或分片 |
| 原生 MTP | GPU sharded，单卡对照 | 默认主模型 bring-up 关闭；仅合法 alias 复用 |

容量参考（V248320、H2048、MTP 2B 额外参数，均须真实 manifest 核验）：Token Embedding BF16 完整 970 MiB、INT8 裸表 485 MiB，vocab TP2 各一半；若 CPU 一份替代 GPU 完整复制可释放每卡约 970 MiB（BF16），若原已分片仅约 485 MiB/卡。LM Head 同 shape 的 W8 每卡约 242.5 MiB，不含 scale；主/Draft 如共用不重复计入。MTP 若确为 2B 独立权重，BF16 完整约 3.73 GiB/份、理想均分 1.86 GiB/卡；INT8 约 0.93 GiB/卡；平均 5 bpw 约 0.58 GiB/卡。实际复制控制张量、独立 KV/Indexer、Draft/Verify scratch、状态快照另算，不把理想均分当作保证。第 7.1 的 3 GiB “其他权重”仅为旧预算情景，开启 MTP/新放置时以本节 manifest 重新核算，不盲目叠加或漏算。

## 8. Qwen4 模型架构适配

### 8.1 新 Recipe 与接口隔离

建议新建 `R/recipes/shifter/qwen4_moe/`，含 config/definition/load/execution/state/program 等；复用 `regions/shared/cuda` 和通用 Native Runtime。不复制完整 qwen3_5 实现。Q4-00 先冻结官方 config、张量 manifest、reference 代码 revision 和 license，核对 architecture class、tensor 命名/轴、norm、共享门控、RoPE、QSA、HC、PLE、MTP 与 tokenizer/chat template。

### 8.2 Hyper-Connections

新增明确的 `HyperConnectionState`、pre_mix、post_mix、final_mix；输入输出 stream、动态系数和归一化按参考实现。控制计算先 FP32，持久残差 dtype 按参考确认；TP mixer/EP expert AR 必须发生在正确的 mix 边界。逐层比对 HC 输入、系数、混合后 residual、final hidden。不要直接把现有 `AddResidual` 复用到四流结构。

### 8.3 PLE（CPU 驻留）

独立 `PleStorage`、`PleIndexBuilder`、`PleGather`、`PleRequestState`、必要的 projection。严格按官方 N-gram 索引、token 顺序、边界处理与层级注入公式。CPU 普通 RAM/mmap + 有预算的 pinned staging；先同步正确，再异步 H2D、预取和热点 cache；SSD 为可选，不假定性能足够。跨 chunk 保持历史，prefix restore、取消请求、未来 MTP rollback 必须恢复正确。两 rank 共享逻辑索引，不重复保留全部 GPU 表。

#### 8.3.1 精确查表契约

依据此前讨论，候选结构为 bigram/trigram 各 8 heads，每 head 128 维，总查表输出 2048 维；实际 `n`、hash heads、vocab offsets、table shards、scale、special/BOS/padding、hash seed/multiplier、整数溢出及 modulo 语义、跨序列边界、注入层与顺序必须由 Q4-00 的冻结参考锁定。不得自创 hash 或以自然语言 n-gram 切词代替 token IDs。即使不同 n-gram 发生哈希碰撞，也必须使用模型原本定义的同一行。

```text
Token IDs + per-sequence accepted history
  -> exact N-gram/hash index builder (CPU reference; GPU optional)
  -> (table_id, row_id) × actual heads
  -> bounded CPU gather/dedup + scatter back to original order
  -> packed pinned staging + row scale metadata
  -> asynchronous H2D (or GPU UVA candidate)
  -> GPU decode/dequantize -> projection/gate/short conv -> exact injection
```

大表存储保持来源 FP8/其他合法编码，不在 GPU 或 CPU 无条件展开 BF16 全表。每张表的行字节数、实际 layout、scale、alignment 用 manifest 计算。按候选 16×128、FP8 裸数据估算为 2 KiB/token、C8192 每卡 16 MiB，双缓冲 32 MiB/卡；若传输 BF16 则翻倍，另计元数据、对齐、GPU staging 和双 rank 复制流量。约 20.5B 参数的 FP8 表为 20.5 GB（约 19.1 GiB）量级，不能写成所有模型来源都恰好这个数。CPU 共享一份物理表；两 rank 同 token 时 hash/gather 一次，比较双 H2D 与 H2D+NVLink 转发。按实际 NUMA/PCIe 拓扑选择，不默认把 20.5 GB 全锁页。

#### 8.3.2 查表 Backend 与调度

| Backend | 优先级 | 设计及验收 |
|---|---|---|
| CPU Gather（同步 reference） | P0 | 普通 RAM/mmap，按真实 stride/scale 解码，CPU exact row ID/value 对拍 |
| CPU Gather + pinned 双缓冲 | P1 | 有界工作队列，CPU gather→连续 DMA，copy stream + ready/done event；消费完成才复用 buffer |
| GPU UVA Gather | P2 | 仅访问合法注册/映射 host memory；独立测随机访问 PCIe 与延迟、pin 预算、graph 兼容性 |
| GPU Hot Row Cache | P2 | 以 checkpoint/table/head/row/codec 为 key，精确命中；in-flight pin、evict 防 race |
| SSD/mmap 冷页 | 可选 | 记录 major page fault、I/O stall、P95/P99；不宣称与 RAM 等速；内存不足有显式降级/拒绝 |

Prefill 的输入 IDs 已知时，可在主计算前或第一层计算期间预取；必须按实际 PLE 注入依赖验证可重叠窗口。Decode/MTP 的后续 token 可能只在 GPU 已知，CPU 往返会引入同步；分别测 GPU UVA、CPU gather、热点 cache，不强行采用 Prefill 最优方案。若复制到两卡，主机缓冲必须等两个消费完成才能覆盖。取消/异常/graph replay 均要求正确的 stream event 和 generation ID。测 hash、CPU gather、H2D、wait、GPU decode/inject、wall、host RSS/pinned、NUMA、实际缓存命中率及新增显存。无净收益时同步路径仍可用。

#### 8.3.3 Sequence State 与事务

每请求记录 reference 所需的 n-gram 历史（候选最大阶数 3，则当前 token 前两 token；边界规则待核实）、位置、短卷积历史（若存在）、prefix cache 关联、pending draft/verify generation。主模型和 MTP 是否执行 PLE 由参考明确；不能因为 Draft 不执行 PLE 就忽略 target Verify 对候选 token 的 PLE 状态。Prefix cache 命中要恢复匹配的 PLE history/conv，不得跨请求借用；chunk 边界与单次完整 Forward 同语义。Spec 事务中对 proposal 建立临时分支，只提交接受前缀及 reference 定义的 replacement/bonus token；拒绝后不得残留错误 hash history、conv 或 cache metadata。重复 commit、取消、slot reuse、混合 batch、不同长度均测试。

### 8.4 QSA Reference 与 SM75 Sparse Kernel

Reference 优先：Indexer Q/K、压缩与缓存、score、mask、top-k（确定 tie 与选择预算单位）、块扩展及去重、KV gather、FP32 softmax 累加 reference；主 Attention 与官方逐层对拍。只在所有可见 token 都被选中且 mask/局部块等价时走 Dense reference，不能用 `context<=2048` 硬编码代替。必须添加 H8/KV1/D256 的 SM75 TP2 geometry。

优化顺序：Indexer 的 INT8 dot/scale → 不物化全量 score 的分块 top-k → indexed KV gather 与 reuse → INT8 QK + FP16 PV/FP32 accumulator → 两卡 Query Rows 分摊（可选）。先保留当前 KV 契约，若使用 H256 要保持逆变换；FP8 在 Turing 需要软件转换，不能假定它优于 INT8。PV 分段 FP16 优化已归档，不作为 QSA 适配前置。

验收：随机与真实 KV、重复 block、首末块、causal mask、全选/稀疏、tie、超过选择预算、跨 chunk/长 context。单算子对参考做 selected IDs、scores、attention output 误差；模型 PPL/KL、长上下文 retrieval。32K/128K 实际运行先于 1M 容量声明。不得把启动 max_context=1M 当作完整 1M 性能验证。

### 8.5 Token Embedding 与 LM Head

普通 Embedding 只查所需行，LM Head 则通常需要全词表 logits。两者必须分别规划。候选 V248320、H2048 时，BF16 每 token 输入为 4096 bytes，C8192 每 rank 32 MiB，12 GB/s 连续 PCIe 的理想传输约 2.8 ms（不含查表、同步、并发竞争）。若 source embedding 是 Q8/FP8，则按真实行 codec 和 scale 解码，保留同源值；不强制将行查找改成 W8A8 GEMM。

| 模式 | 实现与取舍 |
|---|---|
| GPU replicated | 优先低延迟 Draft/Decode，完整表每卡一份，主/MTP 合法 alias；容量足够时默认候选 |
| GPU vocab-sharded | Token ID owner rank 查本地行，另一 rank 为零，再规约/广播到完整 hidden；不能把切表当成无通信 |
| CPU Gather | 普通 RAM/mmap + bounded pinned staging，CPU 对已知 token 查表一次、两 rank 共享逻辑结果；Prefill 优先评估 |
| CPU + GPU hot cache | 可选 8192 BF16 rows（H2048，约 32 MiB/卡，不含元数据）；精确 token ID/codec，miss 走合法回退，测真实命中率 |

自动选择以显存、端到端时延、是否 MTP 为依据；启动固定 placement，第一版不在运行中随意迁移。Decode/MTP 每步 GPU token ID 的 D2H 同步可能比传输本身昂贵，必须报告。Embedding 的 CPU 路径不能默认绑住 GPU 多步 Draft；复用现有 `MtpInputs::input_embeddings` 的接口思想并扩展 Qwen4。与 PLE 共用 `EmbeddingTable`/`RowGather`/staging/cache 生命周期基础设施，但两者各自的 index builder 与数值语义独立。

LM Head 常驻 GPU，沿 vocab N 轴做 TP2，保留 global vocab offsets 和 padded/invalid ID mask；W8A8 为候选，先核对同源质量与输出 scale，不可假设比高精度一定快。Reference 可 gather 完整 logits 后 sampling；后续 greedy/local top-k 可用分布式归约，全局 top-p、softmax normalization、温度、logprobs、投机 acceptance 需要严格全局概率语义（不能直接合并任意固定 local top-k 就宣称等价 top-p）。随机数/采样结果在 rank 间一致。根据实际 tensor manifest 决定 token embedding、main head、MTP head 是否 alias，独立权重必须独立存储，不能为了节省空间强行绑权。

### 8.6 原生 MTP：分片、状态与投机执行

当前 Qwen3.5 源码的 `bind_mtp()` 已复用主 Token Embedding 与 Output Head，且有 `test_mtp_transactions.py`，这是接口与事务的复用基础，不证明 Qwen4 MTP 已适配。Q4-00 / MTP-01 必须读取实际 target config、checkpoint manifest 与冻结 reference，确认预测层数量、输入 fusion、MoE/Shared Expert geometry、QSA/HC、独立 head、embedding、PLE 是否执行、draft position/indexer 规则。此前讨论候选为单预测层循环、多步 Draft、共享主 Embedding、QSA+MoE+HC、约 2B 额外参数；均属待锁定值。严禁将 MTP depth=3 当成三份物理权重或三套预测层。DFlash2 是另一种 draft 模型/协议，独立设计与评估。

#### 8.6.1 权重放置

| 组件 | 默认设计 `sharded` | 备选 / 约束 |
|---|---|---|
| MTP Routed Expert Bank | EP2 完整专家，沿用主 MoE codec | TP2 对照条件与 §5.4 相同；实际 expert shape 待确认 |
| MTP QSA / fusion / Shared Linear | 适合的 W8A8、TP2 | 依数学分片轴；敏感控制 FP16/FP32 |
| MTP Router/Norm/HC | 复制 | 权重、系数及状态一致 |
| Token Embedding / LM Head | 按真实 alias 引用主模型资源 | 若独立，则分别计费，不强绑；单卡 MTP 访问 sharded head 的通信计入 |
| MTP KV/Indexer/hidden state | 独立于主模型，按实际 head/rank 分片或必要复制 | 共享逻辑位置不等于共享物理 cache |

默认不完整复制预测层；`single_rank` 是可测备选（仅预算允许）。单卡 MTP 必须显式处理共享权重/hidden/候选 token 的跨卡数据依赖，target verify 仍使用 TP2/EP2；不能假设同请求 draft 和 verify 天然并行。完整复制仅做诊断或确有独立请求并行价值、每卡显存允许时才开放。预加载 MTP 权重与状态预算，主模型 bring-up 默认关闭，启用必须通过独立质量和容量 gate。

#### 8.6.2 状态机及事务

```text
committed prefix (target + draft state, generation epoch)
  -> reserve speculative capacity
  -> draft k tokens (candidate k=1/2/3; tune acceptance)
  -> target verify (exact target logits/positions)
  -> accept prefix / replacement or bonus according to reference
  -> atomic publish accepted states on both ranks
  -> release/rollback rejected state after stream completion
```

建立 `SpecTransaction`（request_id、slot generation、base length/position、draft epoch、reserved pages、accepted prefix、target/draft state handles、events）；事务 begin/verify/commit/abort 有清晰合法转换，禁止重复 commit 或旧 generation 发布。QSA KV/Indexer page table 只截断可安全恢复的 append-only 区域；GDN recurrence、短卷积、PLE history、HC/Draft hidden、RNG/采样及动态索引必须按实际依赖恢复快照或从 committed prefix 重算。不要用单纯修改 KV 长度代替恢复 GDN 状态。MTP 的 HC 中间表示（候选 `[T,HC*H]`）与输出给 LM Head 的 `[T,H]` 分离；QSA index reuse 只有 reference 明确允许且位置/mask/metadata 等价才启用。只为实际需要保存的状态分配有界 scratch；验证多个 in-flight、不同接受长度、batch cancellation、prefix hit、max context 边界、跨 rank 失败和 slot reuse。两 rank 必须对同一接受决策与提交代数达成一致；若失败无法安全恢复，显式中止请求并清理，不能继续使用污染状态。

#### 8.6.3 验收

先原生 MTP k=1，无性能优化，比较与非投机 reference 的 greedy token、logits、逐 token committed state；再 k=2/3/其他候选、真实随机采样分布与 rejection correctness，全部接受/全部拒绝/部分接受/bonus/取消等覆盖。性能同时记录 draft wall、verify wall、accept length（明确是否含 bonus）、实际输出 tok/s、TTFT/TPOT、P95、workspace/KV/GDN snapshot 峰值与显存余量；比较关闭 MTP、sharded、single_rank（可行时），分别用真实 Coding/工具调用与合成输入。不能用 draft 候选 token 数作为最终生成吞吐；PPL 无退化也不等于投机接受率高。若实测无净收益或显存余量不够，默认关闭 MTP，仍保留功能验证记录。DFlash2 后续独立验收，不替代上述任务。

### 8.7 建议的配置与模块边界（全部为拟议接口）

```yaml
parallel:
  attention: tp2
  gdn: tp2
  moe: ep2                 # tp2 对照；hybrid 后续
  expert_placement: static # balanced_trace 后续
  collective: allreduce
  router: replicated
embedding:
  placement: auto          # gpu_replicated | gpu_vocab_tp2 | cpu
  storage_dtype: preserve
  host_backend: cpu_gather
  gpu_hot_cache_rows: 0    # 可选扫描 8192
lm_head:
  placement: gpu
  parallel: vocab_tp2
  quantization: w8a8       # 待质量 gate
ple:
  placement: cpu
  host_storage: ram        # mmap 可选
  storage_dtype: preserve
  shared_host_table: true
  lookup_backend: cpu_gather
  pinned_staging: true
  prefetch_stream: true
  double_buffer: true
  gpu_hot_cache_rows: 0
mtp:
  enabled: false           # bring-up 默认关闭，独立验收后启用
  draft_tokens: 3          # 候选，不等于物理层数
  placement: sharded       # single_rank 对照
  attention: tp2
  routed_experts: ep2
  share_token_embedding: auto # 只依据真实 alias
  share_lm_head: auto
  transactional_state: true
```

建议通用层放在 `R/regions/shared/embedding/`（storage、lookup、cache、staging、prefetch），Recipe 特定 `R/recipes/shifter/qwen4_moe/native/ple/`（hash、injection、history）与 `.../mtp/`（placement、draft、verify、rollback）。Weight Placement Planner 与 existing Startup Planner/Artifact loader 使用同一 manifest；不为每种表另造互不兼容 allocator。配置需经校验，尚未实现的模式明确拒绝；实际目录以现有 repository 组织为准。

## 9. 计算通信重叠（在 MoE 正确性之后）

保留两个不同层级：Scheduler chunk 控制 Forward/Decode 延迟，Layer Tail microbatch 控制线性层/MoE scratch 与通信 pipeline。先实现串行 microbatch + 同精度回归，再进行两 stream 试验。测现有 P2P kernel 与 GEMM 竞争；Copy Engine 只搬运，Reduce 算术仍需单独执行。优先使用 NVLink peer transfer，确认硬件/驱动和 P2P topology。

```text
Compute: Proj(b0) → Proj(b1) → MLP(b0) → …
Comm:             AR(b0)   → AR(b1)   → …
```

示意而非固定合法执行序列。每一 rank collective 顺序必须一致、各块依赖 Event 明确、peer ack 后才能复用 slot；跨 stream Arena 所有 live ranges 不相交；禁止自旋 kernel 占据全部 SM 导致互等；CUDA Graph capture/replay、失败退出、取消请求均测试。以 `serial time - overlapped wall time` 衡量净收益，并检查小 M GEMM 退化及新增显存。若增益低于噪声则默认关闭，不为了 overlap 牺牲稳定性。

## 10. 分阶段任务清单与依赖

每项任务须有独立 commit、实际代码路径、测试命令、日志和结论。状态初始均为 TODO，现有已验证能力属于基线而非新任务完成。

| ID | 工作项 | 依赖 | 验收产物 |
|---|---|---|---|
| Q4-00 | 锁定目标 checkpoint/config/tokenizer/reference revision | 无 | 完整张量/语义 manifest，未确认项清零 |
| BASE-01 | Dense 回归冻结、安全脚本与显存统计 | 无 | 可重跑 TP1/TP2 baseline、每 rank memory JSON |
| WP-01 | Weight Placement manifest 与峰值规划（含 alias/Host/MTP） | BASE-01、Q4-00 | 每 rank GPU、Host RSS/pin、临时峰值、拒绝超预算 |
| MTP-01 | 原生 MTP config/tensor alias/state 语义审计 | Q4-00 | 冻结 reference，独立权重/共享表与状态清单 |
| QT-01 | Q8 Reader + CPU reference decode | BASE-01 | codec fixture、误差与 round-trip |
| QT-02 | Progressive W4/W5 + W8 CPU encoder/decoder | QT-01 | 确定性搜索、range 检查、真实 bpw |
| QT-03 | Streaming Native Artifact writer/schema | QT-02、Q4-00 | 可恢复转换、manifest、loader dry-run |
| MOE-01 | 现有 SQ4/SQ5 SM75 synthetic 验证 | BASE-01 | SASS IMMA、整数/FP32 reference、sanitizer |
| MOE-02 | W8A8 Routed + Shared A8 验证 | MOE-01 | 无 A16Only fallback，production shapes |
| MOE-03 | P codec tile decode + Grouped INT8 | MOE-02、QT-02 | 与展开 R8 的整数输出对拍、profile |
| EP-01 | 物理 Bank 分片/双 offset/owned mask | MOE-01 | 两卡仅本地专家、容量审计 |
| EP-02 | Global Route + FP32 local sum + AR | EP-01、MOE-02 | TP1/EP2 对拍、空 rank/偏斜 routing |
| EP-03 | 专家内 TP2 切分 reference 与 EP2 同源对照 | EP-02、MOE-03 | 合法 codec slice、Down A8 scale 契约、真实偏斜/低 M/Prefill、每 rank peak |
| EP-04 | 可选 trace-balanced EP / Hybrid 热点 TP | EP-03、Q4-04 | 仅瓶颈证实后实现；不改变 Router 语义 |
| Q4-01 | Qwen4 Recipe + loader + HC | Q4-00、QT-03 | 逐层 HC/张量对拍 |
| EMB-01 | Token Embedding GPU baseline 与 CPU Gather | Q4-01、WP-01 | 同源 row、alias、Host/Device 路径、Prefill/Decode 对拍 |
| EMB-02 | GPU vocab TP2 LM Head + reference sampling | Q4-01、MOE-02、WP-01 | 全词表 logits/采样正确、padding mask、W8A8 质量 |
| PLE-01 | 官方 N-gram hash 与行布局 reference | Q4-00 | hash IDs、边界、table offsets、scale fixture |
| PLE-02 | CPU 一份表、RAM/mmap + 同步 Gather | PLE-01、WP-01 | 精确 row、Host budget、双 rank 共享 |
| PLE-03 | Pinned staging、异步预取与 cache 对照 | PLE-02、Q4-02 | stream 依赖、CPU/H2D/等待 wall、峰值；可回退 |
| Q4-02 | PLE injection & per-sequence history | Q4-01、PLE-02 | injection、conv/history、跨 Chunk、prefix 恢复 |
| Q4-03 | QSA Reference + H8/KV1 | Q4-00、Q4-01 | indexer/attention correctness |
| Q4-04 | 完整 hybrid short-context inference | EP-02、MOE-03、Q4-02、Q4-03、EMB-01/02 | 真实 tokenizer、PPL/KL、生成与 memory |
| MEM-01 | MoE/Linear 串行 microbatch & planner | EP-02 | 低峰值、正确性不退化 |
| MEM-02 | 弹性 KV/Indexer Pool | Q4-03 | 多请求准入、release/prefix/rollback |
| QSA-01 | SM75 sparse attention optimized | Q4-04 | 32K/128K A/B、误差与吞吐 |
| PERF-01 | Grouped Tile/共享 A8/融合优化 | Q4-04 | 完整 MoE 关键路径 A/B |
| PERF-02 | 通信 overlap & adaptive scheduler | MEM-01、MEM-02、Q4-04 | timeline、显存、TPOT/TTFT A/B |
| QT-04 | 校准、敏感专家混合精度 | Q4-04 | 质量—显存 Pareto 曲线 |
| SERVE-01 | Continuous batching、长期稳定性 | MEM-02、Q4-04 | 多并发实测、显存不泄漏 |
| MTP-02 | 原生 MTP sharded 权重与 Draft/Verify reference | MTP-01、Q4-04、WP-01 | 独立预测层与合法 alias、QSA/HC/Draft logits、k=1 |
| MTP-03 | Target/Draft 事务、回滚与 batch/cancel | MTP-02、MEM-02、Q4-02 | 全/零/部分接受、GDN/PLE/HC/QSA/Indexer 恢复、rank epoch 一致 |
| MTP-04 | k 扫描、单卡对照、GPU hot embedding/graph | MTP-03、SERVE-01 | 真实接受率、输出 tok/s/TPOT、每卡峰值、默认开关决策 |
| SPEC-01 | 独立 DFlash2 适配与对照（可选） | MTP-03、SERVE-01 | 独立 draft 权重/协议、acceptance、真实性能与回滚 |
| CACHE-01 | 可选压缩专家缓存 | SERVE-01 | 命中率/PCIe 传输成本、受益后才上线 |

### 10.1 里程碑与停止条件

- **M0**：BASE-01 完成，Q4-00/WP-01/MTP-01 的配置、放置与状态设计锁定，现有 Dense 未退化；没有 GPU 资源时完成静态和 CPU 测试，GPU 状态标注 BLOCKED。
- **M1**：QT-02 + MOE-01/02 + EP-02；合成权重证明原生整数和双卡语义。未过门槛不得大规模下载或 Qwen4 性能优化。
- **M2**：QT-03、MOE-03、EMB-01/02、PLE-01/02、Q4-04；完整主模型真实生成，权重格式可自主产生，无静默回退。MTP 先关闭，测清每卡余量；先不追求跑分。EP-03 对照可独立并行，不阻塞 EP2 正确性。
- **M3**：MEM-01/02、QSA-01、PLE-03；32K/128K 真实长上下文并发稳定，预算满足。MTP-02/03 在主模型验证后并行推进，单独验收，不改变默认。
- **M4**：PERF-01/02、SERVE-01、QT-04；有质量约束的吞吐提升；MTP-04 单独决定是否默认启用，SPEC-01 与 EP-04 为可选扩展。

每阶段若遇到无法解决的 codec 精度、硬件限制、内存不足、不可用上游参考，提交 BLOCKED 报告和可验证备选方案；不得绕过正确性门槛。S 路线可以先行验证，P 路线失败不强制放弃 SQ；S encoder 不可获得时优先 P。

## 11. 验收规范、事故预防与性能口径

### 11.1 GPU 安全门槛（强制）

复用 `tools/safe_run.sh`，每次 probe 前后记录 Xid 基线、CUDA API error、GPU health、测试参数。出现新增 Xid 或非法访问立即停止后续 GPU 测试，不自动重启/重置设备；先检查驱动和 Context，人工确认恢复。温度正常不等于设备健康。

- Host/Device/Shared/Global 地址空间严格区分：host stack 不传给 GPU 解引用，`ldmatrix` 使用合法 shared 地址及转换，nullptr 必须显式拒绝或合法分支。
- 检查分配、memcpy、launch、event、sync 返回值；Probe 使用 RAII，初始化所有 memory，防止越界与错误 stride。
- 先运行 `compute-sanitizer --tool memcheck`，涉及共享和同步的再做 `racecheck`、`synccheck`；工具通过不等同于所有跨 GPU race 已排除，仍须做通信压力回归。
- MMA 单 warp one-hot/identity/逐 K/小整数参考先通过，再测真实性能；精度失败的跑分标记 INVALID，不作为优化收益。
- 每个 GPU 优化默认关闭直到通过 gate；对既有 e3d76a2 默认 GDN 保持回归，不无故关闭。

### 11.2 正确性与模型质量

| 层级 | 参考与指标 |
|---|---|
| Codec | byte/code round-trip、合法范围、CPU/GPU exact integer |
| Integer MMA | int64 reference、边界和无溢出时 exact |
| FP16/FP32 GEMM | 先按相同量化操作数 reference 对拍，再对原权重参考；分别归因量化与实现误差 |
| EP2 / TP2 | global route IDs/coeff、局部 contribution、shared term、最终合并；同源切分与 A8 scale 语义 |
| Weight Placement | 唯一 storage ID/alias、GPU 每 rank / Host RSS / pinned、加载峰值与超预算拒绝 |
| Embedding / Head | exact row、CPU/GPU/跨 rank 一致、全局 logits/采样、主/Draft 合法共享 |
| PLE | exact hash/row、跨 Chunk、prefix/cancel/rollback、stream/slot 生命周期 |
| MTP | 与非投机 reference 的接受后状态、采样、target/draft 独立 cache、rank 事务一致 |
| 架构 | 逐层 hidden/HC/PLE/GDN/QSA，真实 chunk/cache continuity |
| 端到端 | PPL、相对同源 Q8 的 KL、长上下文 retrieval、Coding/工具调用和文本生成 |

数学等价重排尽可能 bit-identical；不同浮点规约顺序或主动降低精度时定义 tolerance，不能要求虚假的逐位一致。初始质量门槛提案：同 tokenizer/同测试数据的 PPL 相对同源 Q8 增幅 ≤2% 作为目标，2–5% 为审查区间，>5% 不默认上线；Coding 等任务用配对评估，用户最终确认阈值。该数字是工程目标，不是 Qwen4 已有实测。不得直接使用 Dense PPL=2.1683 作为 Qwen4 门槛。Calibration/validation 分离，不能用校准集宣称泛化提升。

### 11.3 性能与统计

每次报告：commit、artifact hash、GPU/driver/CUDA、TP/EP、NVLink、量化契约、activation dtype、KV/PLE placement、Embedding/LM Head/MTP placement、unique weights/alias、Host RSS/pinned/PCIe、chunk、context、batch、prefix cache、speculative 及实际 accept length、warmup、重复次数、clock/温度、wall time、peak memory。Prefill 至少 2K/8K/20K/32K/128K，Chunk 512/1024/2048/4096/8192 受显存限制扫描；Decode concurrency 1/2/4/8（容量允许时扩展），真实 Agent 输入与合成任务分开。

- 真实 `tok/s = processed_tokens / wall_seconds`；吞吐提升 T_old/T_new−1 与耗时下降 1−T_new/T_old 分开。
- MMA 有效 MAC 与执行 MAC 计数按 shape、tile、padding、实际调用验证；一次 MAC=2 ops 的口径注明；不能把 GEMM 次数当作等尺寸计算量。
- Profile 单 rank、双 rank、kernel sum 与 wall time 分开；同步等待不能重复计作两卡可回收收益；计算与通信重叠不等于 kernel sum 减少。
- 至少 5 次配对或交错 A/B，报告 median、范围；必要时 bootstrap CI；符号不稳定/噪声内变化不默认开启。
- 端到端至少分别报告 prefill-only、TTFT、TPOT、decode-only、aggregate throughput、request P50/P95、峰值每卡显存。DFlash2 的高接受率合成测试不能当作真实 Coding 吞吐。

## 12. 第一轮 Agent 指令与交付物

立即开始 Q4-00、BASE-01、QT-01/02、MOE-01，并并行完成 WP-01/MTP-01 的 manifest 和接口设计；先做 PLE-01 的 CPU reference fixture，不需完整大表即可验证索引规则。资源受限时优先 CPU codec 和合成专家 probe；不要下载全量模型，不要同时改变 GDN/Attention 已验证默认行为。下一次报告必须给出实际源码中的 QType/LinearPolicy/Dispatch、专家权重布局以及 Q8 来源清单，避免泛泛的技术可行性陈述。

```text
建议持久化（新增目录）
plans/qwen4-hybrid/PLAN.md          # 本文
plans/qwen4-hybrid/TASKS.md         # ID、依赖、owner、状态、commit
plans/qwen4-hybrid/DECISIONS.md     # 数值契约、格式、已否方案
plans/qwen4-hybrid/REPORTS/         # 每阶段记录、JSON/CSV 日志索引
plans/qwen4-hybrid/ARTIFACTS.md     # checkpoint/codec/hash/真实容量
```

每个任务的报告模板：

```markdown
## [TASK-ID] 简述
- 状态：TODO / IN_PROGRESS / PASS / FAIL / BLOCKED
- 基线 commit、修改 commit：
- 实际修改文件与接口：
- 假设与已核实事实：
- 正确性参考、命令、结果、误差：
- GPU sanitizer / Xid before-after：
- 性能（真实 shape、wall、重复、波动）：
- 显存（每 rank、峰值、分类）：
- 未解决问题、回退方式、下一任务：
```

`plans/` 应入库或纳入可审计的项目知识，不应把验收要求仅留在对话里。日志过大可外置，但需保留 hash、生成命令、摘要和定位路径。禁止在状态未验证时宣称完成；代码和可复现测试才是任务事实来源。

## 13. 外部参考与本次限制

1. 用户提供的源码 ZIP：`shifter-sm75-tp2-sm75.zip`，e3d76a2af81e2932d9c83a29a0b79d092f9097f0。本文重新解压，核对了第 2 节的关键源码。
2. [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)：目标模型与配置入口。本次 `raw/main/config.json` 访问失败，Q4-00 必须补齐真实配置和语义，不把本计划中的历史参数当作最终事实。
3. [vLLM-2080Ti-Definitive](https://github.com/weicj/vLLM-2080Ti-Definitive)：本次重新核实公开 README 为 0.3.x / v0.3.4-post1，SM75 patch/FlashQLA 等参考。未逐行审计其 QSA/PLE CUDA 源码；跑分不作为保证。
4. [vllm-turing](https://github.com/cookjohn/vllm-turing) / [优化记录](https://github.com/cookjohn/vllm-turing/blob/main/docs/IMPROVEMENTS.md)：GEMM、GDN、Attention、Copy Engine、Layer Tail 重叠参考；本次未重新核实所有细节。
5. [QServe / QoQ（MLSys 2025）](https://proceedings.mlsys.org/paper_files/paper/2025/hash/fbe2b2f74a2ece8070d8fb073717bda6-Abstract-Conference.html) / [项目主页](https://hanlab.mit.edu/projects/qserve)：Progressive Quantization 与整数重建思路。本文 P codec 是拟议的独立格式，不宣称复现完整论文或其算子性能。
6. [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/) / [Turing Tuning Guide](https://docs.nvidia.com/cuda/turing-tuning-guide/)：SM75 指令、片段映射、资源约束与内存空间规范。
7. [LMDeploy](https://github.com/InternLM/lmdeploy)：Chunk 调度及 TurboMind 实现参考，本文未重新审计完整调度器。

v1.1 本次修订重新读取原 v1.0 文档和 ZIP 中现有 MTP loader/execution、embedding 接口、事务测试。新增模型参数沿用最近讨论，未重新联网独立验证 Qwen4 Checkpoint，仍由 Q4-00/MTP-01 锁定，不应硬编码。本文没有修改源码、编译 CUDA 或运行 GPU；预算是条件计算，新增配置、格式及任务阈值均为工程建议。第一轮 Agent 需以真实 checkpoint、实际构建与受控测试修订本文。所有外部代码复用必须保留对应许可证、版权声明及 attribution。

**最终原则：继续 Shifter，先打通可自主生成权重的混合原生整数后端，再完成 Qwen4 架构；EP2 与 TP2 由同源端到端结果决定，稀疏访问的大表优先主机放置，密集计算权重 GPU 常驻，MTP 共享合法权重并独立维护事务状态。以正确性、每卡显存、真实并发和端到端吞吐为验收，而不是追求孤立的 Tensor Core 峰值。**
