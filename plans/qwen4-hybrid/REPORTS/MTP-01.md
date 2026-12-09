# MTP-01 — 原生 MTP config/tensor alias/state 审计

状态：**AUDIT PASS（语义与 header 审计）**

本文记录初始审计。原生实现及验证进展见第 13 节。

本任务只冻结真实 checkpoint 的 MTP 契约，并审计现有 qwen3.5 运行时接口能否承载
Qwen4 MTP。没有实现 MTP loader/kernel/state，也没有把已有 DFlash 或 qwen3.5
MTP 路径视为 Qwen4 等价实现。本轮主审对 `plans/qwen4-hybrid/TASKS.md` 的状态
同步另记于该文件末尾。

## 1. 范围、方法与边界

依据为本地真实 FP8 checkpoint、Python 3.14.7 与 Transformers 5.26.0
官方安装代码。审计脚本只读取每个 safetensors 的 8 字节长度和 JSON header。
它不打开 tensor payload，不调用 `safe_open(...).get_tensor()`，不实例化模型，
不下载文件，也不运行 GPU。

结论覆盖：

- config 与 MTP 层类型解析。
- 64,361 个 checkpoint tensor 和 1,565 个 `mtp.*` tensor 的名称、dtype、shape、
  shard 与字节。
- 主 embedding/head 的 checkpoint 存储，以及官方 MTP 运行时对象 alias。
- 官方 `MtpLayerHC`、QSA indexer、MoE、HC、`MtpCache` 的权重与状态依赖。
- 现有 qwen3.5 MTP 加载、stem、attention、cache 和 transaction 接口差异。

没有比较 embedding/head 的约 2 x 1,017,118,720 字节 payload 是否数值相等。
本轮只审计所有权、metadata 与配置。报告中的“alias”专指官方运行时引用，
“独立存储”专指 checkpoint 中互不重叠的数据 span。

## 2. 冻结 reference

运行环境：

```text
Python 3.14.7
transformers 5.26.0
```

真实普通文件：

| 文件 | 字节 | SHA256 |
|---|---:|---|
| `config.json` | 62,190 | `fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f` |
| `model.safetensors.index.json` | 7,340,981 | `2b2c439ee21216b63d9fb49fe214c37f527077f4b40454a34c6e87ced12c0d28` |

官方安装代码：

| 文件 | 字节 | SHA256 |
|---|---:|---|
| `transformers/models/qwen4_moe/modeling_qwen4_moe.py` | 128,521 | `c9631783e2a1ed9719a325a7a681f19b4e53b3763eaf943bc18d40e5ee0ed164` |
| `transformers/models/qwen4_moe/modular_qwen4_moe.py` | 7,821 | `54fbb694745434bb0245852188d113eaf741ac17ee1e93593bdc911222e6c827` |
| `transformers/models/qwen4_moe/configuration_qwen4_moe.py` | 16,872 | `5d714f2a1eed524da9b0d74daf425641733fb5028efb2868760b60660fd7334a` |
| `transformers/modeling_layers.py` | 37,968 | `4c1e5d80842595ad8bc0758f382fc97a4dbfcf0bbe071defc385dc7b307e656f` |
| `transformers/conversion_mapping.py` | 170,263 | `7136eae806a12b8df3994890fa6fe5978455c36f13bee203569766d6144852cf` |

33 个 shard 的 JSON header：

```text
JSON header 总字节   9,215,016
组合 SHA256          c06d0e05442b9631124df6bc656b901e53d4f0e0fe6b3dc7ab4a1417699d7060
```

组合算法固定为按文件名排序，对每个原始 JSON header 计算 SHA256，将十六进制摘要
无分隔拼接后再整体计算 SHA256。

MTP shard header：

| shard | header 字节 | SHA256 |
|---|---:|---|
| `model-00031-of-00033.safetensors` | 439,328 | `eceb0362a04bc1550f023289b54a75bd075b2aadff20c9db000ec76022559ef1` |
| `model-00032-of-00033.safetensors` | 60,944 | `305331a49f32ad94965e615501a8fe148f6642e0f514a1f9d00731603524187e` |
| `model-00033-of-00033.safetensors` | 83,864 | `a1585e0a1f3eca8badb36a8188ffe7cce4902ff43a28918d5902abcd691e7406` |

## 3. 配置解析

| 项 | 实测值 |
|---|---|
| 顶层 architecture | `Qwen4MoeForConditionalGeneration` |
| 顶层 / text `model_type` | `qwen4_moe` / `qwen4_moe_text` |
| 顶层 / text `tie_word_embeddings` | `false` / `false` |
| hidden / vocab | 2,048 / 248,320 |
| 主层 / QSA 层 | 40 / 10，QSA 为 0-based 3,7,...,39 |
| PLE | `ple_layer_ids=[2]`，官方一索引，对应 0-based layer 1 |
| HC | 4 条 2,048 宽流，rank 256 |
| QSA indexer | 4 query heads / 1 KV head / D128 / token budget 2048 / group 4 |
| 主 attention | 16 Q heads / 2 KV heads / D256 / partial RoPE 0.25 |
| MTP | `mtp_num_hidden_layers=1` |
| MTP 原始层类型 | `mtp.layer_types=["full_attention"]` |
| MTP 解析后层类型 | `num_mtp_layers=1`，`mtp_layer_types=["indexed_attention"]` |
| `get_mtp_config()` | `num_hidden_layers=1`，`layer_types=["indexed_attention"]` |
| dedicated embedding 字段 | `mtp_use_dedicated_embeddings=false` |

`configuration_qwen4_moe.py` 将 MTP 的 `full_attention` 正规化为
`indexed_attention`。因此“MTP 是一层 full attention”只是原始字段字面值，
实际构造的是带 QSA indexer 的 indexed-attention decoder block。

真实 config 中存在 `mtp_use_dedicated_embeddings`，但冻结的 5.26.0 官方模型代码没有
读取它。`MtpModel.tie_with_main_model()` 无条件引用主输入 embedding 和主
`lm_head`，checkpoint 也没有 MTP 自有 token table/head。当前字段不能证明或启用
专用 MTP embedding。

此外，`get_mtp_config()` 会复制 text 的 `ple_layer_ids=[2]`，但 MTP facade 的公共
layer index 是 0。官方 `Qwen4MoeTextDecoderLayer` 只在 `layer_idx + 1 == 2`
时创建 PLE，即 public layer 1。一层 MTP 只有 public layer 0，无法命中该条件。
MTP checkpoint 也没有 `mtp.*ple*` 权重。因此解析后的 facade config 仍含 id 2，
实际 MTP block 不实例化 PLE。

## 4. 真实 MTP 张量

checkpoint 共 64,361 个 tensor，MTP 命名空间 1,565 个：

| 类别 | tensor | 字节 | MiB |
|---|---:|---:|---:|
| stem | 4 | 16,797,696 | 16.02 |
| top HC mixer | 3 | 8,404,992 | 8.02 |
| layer HC mixer | 8 | 16,941,056 | 16.16 |
| QSA attention | 6 | 54,526,976 | 52.00 |
| QSA indexer | 3 | 2,621,952 | 2.50 |
| router / shared expert | 5 | 7,344,128 | 7.00 |
| routed experts | 1,536 | 805,502,976 | 768.19 |
| **MTP 总计** | **1,565** | **912,139,776** | **869.88** |

1,536 个 routed expert tensor 由 256 个专家、每个 6 张量组成：

```text
768 张 F8_E4M3 expert weight   805,306,368 B
768 张 F32 weight_scale_inv        196,608 B
                               805,502,976 B
```

按 dtype 的 MTP 独立字节：

```text
F8_E4M3  805,306,368 B
BF16     106,636,800 B
F32          196,608 B
总计     912,139,776 B
```

BF16 部分是 29 张 stem、HC、QSA、router/shared 张量。不能把 `weight_scale_inv`
的 4 x 16 等分块 scale shape 当 expert 权重 shape。

按 shard：

| shard | MTP tensor | MTP payload | shard 总 payload |
|---|---:|---:|---:|
| `model-00031` | 1,542 | 827,523,072 B | 2,380,438,848 B |
| `model-00032` | 9 | 57,282,560 B | 3,983,512,448 B |
| `model-00033` | 14 | 27,334,144 B | 1,775,730,584 B |

MTP 只有一个物理预测层，public layer index 只有 0，256 个专家集合完整。MTP depth
是同一层权重的循环调用次数，不是三份物理权重。

## 5. 主 embedding 与 head 的所有权/alias

checkpoint 中只有一个 embedding 名称和一个 head 名称：

| 名称 | dtype | shape | shard / data span |
|---|---|---|---|
| `lm_head.weight` | BF16 | `[248320,2048]` | `00032` `[0,1017118720)` |
| `model.language_model.embed_tokens.weight` | BF16 | `[248320,2048]` | `00032` `[1017118720,2034237440)` |

两者同 shard，但 span 不同且不重叠，配置也是 untied。它们不是同一份 checkpoint
存储。

官方 `MtpModel.tie_with_main_model()` 的运行时行为是：

```python
self.embed_tokens = main_model.get_input_embeddings()
self.shared_head = main_model.lm_head
```

所以 MTP 合法引用主输入 embedding 和主输出 head 两个对象。checkpoint 不需要
重复的行数据或在 MTP 下再存一份 token table/head。以下名称在 MTP 命名空间均不存在：

```text
mtp.*embed_tokens*
mtp.*lm_head*
mtp.*shared_head*
```

`fc_embedding` / `fc_hidden` 容易被误当 token embedding。两者实际各为
BF16 `[2048,2048]`、8,388,608 字节，是请求输入与上一 hidden 条件的投影矩阵。
`pre_fc_norm_embedding` 是 `[2048]`，`pre_fc_norm_hidden` 是 `[8192]`。

存储独立性与运行时 alias 必须分开记账。权重放置不能因官方对象 alias 给主
embedding/head 计两份检索或存储，也不能因二者 shape 相同就宣称 checkpoint 共享。

## 6. 官方 MTP 映射与数据流

`conversion_mapping.py` 的 `MtpModel` 映射固定为：

```text
mtp.pre_fc_norm_embedding -> layers.0.enorm
mtp.pre_fc_norm_hidden    -> layers.0.hnorm
mtp.fc_embedding          -> layers.0.e_proj
mtp.fc_hidden             -> layers.0.h_proj
mtp.hyper_connection_mixer -> layers.0.hyper_connection_mixer
mtp.layers.0.*            -> layers.0.mtp_block.*
```

主 embedding/head 是官方允许缺失的 tie 项。真实 MTP block 内是 QSA、MoE 和两个
block HC mixer，没有 PLE 张量。

官方 `MtpLayerHC.forward()` 的 fan-in/fan-out 是：

| 名称 | 实测 shape |
|---|---|
| `enorm` | `[2048]` |
| `hnorm` | `[8192]` |
| `e_proj` | `[2048,2048]` |
| `h_proj` | `[2048,2048]` |
| top HC `hc_norm` | `[8192]` |
| top HC down / up | `[256,8192]` / `[8192,256]` |

stem 与 tail 的官方语义：

```text
embeds = e_proj(enorm(inputs_embeds))                 # [T,H]
hidden = hnorm(previous_hidden_state)                # [T,4H]
hidden = reshape(hidden, [T,4,H])                    # 4 streams
hidden = h_proj(hidden) + embeds[:,None,:]           # embeds broadcast to 4 streams
hidden = flatten(hidden, [T,4H])
hidden = mtp_block(hidden)                           # QSA + MoE, HC state preserved internally
hidden = top_hyper_connection_mixer(hidden)          # [T,4H] -> [T,H]
```

`MtpLayerHC` 没有 MTP-owned `final_norm`。之后由共享主 `lm_head` 生成 proposal
logits，并对公共词表取 argmax/sample。top HC mixer 是 MTP tail 的混流，
不能在输出前只留一个标量 RMSNorm。

官方 generation candidate generator 对 `MtpLayerHC` 设置
`tie_last_hidden_states=False`，保留主模型最后一层 top HC mixer 之前的四路 hidden。
因此传给 `previous_hidden_state` 的条件宽度是 8192，而主模型普通
`last_hidden_state` 已经是 top mixer 后的 2048。运行时不能把这两个同一逻辑位置
但不同宽度的表示当作可互换张量。

## 7. QSA、HC、MoE 与 cache 语义

MTP block 使用 `Qwen4MoeTextAttention`，其运行结构为：

```text
QSA indexer -> selected groups/ranks/mask
main QSA dense K/V attention -> QK + selected causal mask -> PV
attn HC block injection -> hyper 4-stream state
MoE routed + shared -> MLP HC block injection -> hyper 4-stream state
```

关键权重和状态：

| 组件 | MTP contract |
|---|---|
| QSA q / k / v / o | `[8192,2048]` / `[512,2048]` / `[512,2048]` / `[2048,4096]` |
| QSA q/k norm | 各 `[256]` |
| indexer qk projection | `[640,2048]` |
| indexer q/k norm | 各 `[128]` |
| attn HC | norm / down / up 为 `[8192]` / `[256,8192]` / `[8192,256]`，并有 inject `[4,8192]` |
| mlp HC | 同 attn HC 形状，并有 inject `[4,8192]` |
| top HC | norm / down / up，无 inject |
| router | `[256,2048]` |
| routed experts | 256 个专家，每专家 gate/up/down 均为 `[512,2048]`、`[512,2048]`、`[2048,512]` |
| shared expert | gate/up/down 与 routed expert 同几何，共享门控 `[1,2048]` |

QSA indexer 的真实压缩流不是“一个普通 KV cache”。它保留：

```text
compressed BF16 key groups
raw D128 key tail
group-first cos(64) / sin(64) M-RoPE tail
attention mask / packed boundaries
committed-group frontier
raw-group history when speculative crop is enabled
```

`Qwen4MoeTextQSAIndexer.forward()` 的压缩顺序是完整组
`mean -> k_layernorm -> group-first M-RoPE`，score 为 4-head FP32
`relu(sum(dot))/sqrt(128)`，token budget 2048 按 group 4 选 512 组，再加最多
3 个 tail token rank。

官方 cache 仍是 `DynamicCache` 的多层接口，主 QSA 与 MTP block 各由不同 layer
slot 持有 dense K/V。`MtpCache` 为 depth `layer_idx + 1` 调整 query offset 和
mask size，但别名的是 cache facade/逻辑偏移，不是把主 layer cache 合并到 MTP
layer 0。MTP 的 layer 0 必须有自己的 dense K/V、compressed K、tail 和 frontier。

HC 的资源生命周期需要按角色分开。已提交 target prefix 对应的四路
`[T,8192]` residual/hidden 是持久状态。主模型最后一层 top mixer 之前的四路
hidden 是 MTP `previous_hidden_state` 的持久条件。每次 attn/MLP mixer 的
pre/post 候选、injection 权重、block 贡献 `[T,2048]`，以及一个 draft round 内的
top mixer 输出和 MoE hidden/HC scratch，都是单次前向或 draft 轮次的临时
scratch。proposal 或 publication 只接收本轮结果。若事务实现 pending branch，
它只保留该分支实际需要的候选结果和恢复 handle。

## 8. 事务状态清单

下表先列必须跨前向保持并随事务提交或回滚的状态。清单中的 “restore” 并不
等于只把 KV length 减回去。单次前向 scratch 另列，不能把它们都当作持久状态。

### 8.1 必须持久或提交的状态

| 状态 | 必须保持/回滚的内容 |
|---|---|
| 主 QSA dense K/V | 10 层 K/V、每 slot page table、logical position |
| 主 QSA indexer | compressed K groups、raw D128 tail、cos/sin tail、packed mask、committed groups |
| 主 HC | committed prefix 对应的四路 2,048 宽 residual/hidden |
| 主 GDN | 30 层 recurrent matrix、BF16 depthwise-conv history |
| 主 PLE | 官方 layer 1 PLE；conv state 1 的九列膨胀卷积历史、state 2 的两个 token n-gram 历史 |
| target 逻辑位置 | 已提交 prefix 的 next token、slots、generation epoch、rank 一致决策 |
| MTP dense K/V | 独立一层池，不占用 target 10 层 |
| MTP QSA indexer | 独立 compressed groups、D128 tail、cos/sin tail、group frontier、mask/history |
| MTP cache depth | `MtpCache` 的 query/mask depth offset 与层 0 分离 |
| MTP PLE | 无 `mtp.*ple*` 张量，MTP draft 不执行 target layer 1 PLE |
| MTP 条件 hidden | target 最后一层 top mixer 之前的四路 `[T,8192]`，作为 `previous_hidden_state` |
| proposal | proposal ids/logits、base length、draft depth/epoch |
| verify | target 可见 token 窗口、逐 token logits/probability 和 acceptance decisions |
| publication | accepted prefix、replacement/bonus token、RNG/sampling 结果 |
| atomic boundary | target/draft 的 page/cache/state/RNG/rank epoch 同批 publish 或显式中止 |

以下内容是 draft-round 临时 scratch，不要求跨轮持久保存。pending transaction
只保留分支恢复所需的 handle。

### 8.2 单次 draft/verify 临时候选

| 单次前向/draft scratch | 生命周期 |
|---|---|
| MTP attn HC | attn 前/后的 `[T,8192]` 候选、injection 权重和 block `[T,2048]` |
| MTP MLP HC | MLP 前/后的 `[T,8192]` 候选、injection 权重和 block `[T,2048]` |
| MTP top HC | top mixer 输出 `[T,2048]`，在 proposal 消费后释放 |
| MTP MoE | routed/shared expert 无持久 recurrence；hidden/HC scratch 随 draft round 释放 |

官方 PLE cache 的三个 `state_idx` 是：

| state_idx | 用途 | 实测维度/长度 |
|---|---|---|
| 0 | GDN depthwise convolution | 默认 kernel/state，GDN linear 层使用 |
| 1 | PLE short depthwise convolution | PLE 卷积输入的状态窗口；`kernel=4, dilation=3`，有效 history 9 |
| 2 | PLE n-gram token context | `ngram_size-1=2` 个 token |

PLE table 与 0-based layer 1 绑定。主模型的 layer 1 是第 2 个 linear-attention
层，注入发生在它的 attention/HC 之前。ID 2 是一索引配置值，不是零基层号。

## 9. 当前 qwen3.5 runtime 接口差异

当前 loader/scheduler 已暴露 `mtp` artifact 域和一个 MTP layer slot，但实际期望
的是另一套 qwen3.5 权重布局：

```text
mtp/input_projection        [H,2H]
mtp/embedding_norm          [H]
mtp/hidden_norm             [H]
mtp/final_norm              [H]
```

Qwen4 真实布局则是两个 `[H,H]` 投影、`[H]` embedding norm、`[4H]` hidden norm、
top HC 三个张量，并且 checkpoint 没有 MTP final norm。现有 `MtpWeights` 只有一个
`BlockWeights layer`，顶层 HC 虽能由通用 type 表示，MTP 执行结构没有相应成员。

| 接口点 | 现有 qwen3.5 行为 | Qwen4 冻结要求 | 结论 |
|---|---|---|---|
| stem norm | embedding/hidden 都按单流 `H` norm | embedding `H`，previous hidden `4H` group norm | 不兼容 |
| stem projection | concat `[e,h]` 后单个 `[H,2H]` linear | 独立 `[H,H]` `e_proj` / `[H,H]` `h_proj` | 不兼容 |
| embedding broadcast | 无四流广播 | `e_proj` 结果加进 4 stream 的每流 | 不兼容 |
| post-stem norm | `[H]` input norm | 无该 norm；直接进入 Qwen4 decoder block 的 HC mix | 不兼容 |
| attention | 硬编码 dense causal attention | QSA indexer selection+mask、2048/512 group、tail rank | 不兼容 |
| MTP QSA indexer | `MtpWeights` 没有专用 indexer 参数/调度 | 3 张 BF16 indexer 权重与压缩 cache | 缺失 |
| layer HC | `BlockWeights` 可表示 8 张量，MTP execution 不调用 | attn/mlp 各 mixer + inject + hyper residual state | 缺失数学与状态 |
| top HC | 无顶层 MTP mixer 执行 | `[4H]->[H]` final mix | 缺失 |
| final norm | 要求 `mtp/final_norm [H]` | checkpoint 无此权重；结尾是 top HC | 错期望 |
| MTP cache | 一个普通 `PagedKVCache` | dense K/V + compressed K + D128/tail/rotation/frontier | 不完整 |
| MTP PLE | generic `bind_block` 可误带 PLE 域 | 实际 no MTP PLE tensor/data path | 不应接入 |
| token embedding/head | 复用 `target.token_embedding` / `output_head` | 官方同样引用主对象 | 可保留 alias，存储独立 |
| MTP proposal | full/optimized head 路径已有 | 只压 MTP 后作为主 head 的 proposal | 协议可延续 |
| layer count | startup 固定 `mtp_layers=1` | `num_mtp_layers=1` | 一致 |
| target indexer | `target.indexer.layers=10` | 主 QSA 10 层 | 主层数一致，但仍缺 tail/rotation state |
| converted artifact | `qwen4_convert.py` 建 `components={"text":...}` | MTP component/weights 需完整映射 | 转换器缺口 |

此外，现有 MTP stem 仍从 `inputs.conditioning` 读单流 `H`，使用
`rmsnorm(..., [H])` 后 concat 到 `[2H]`，再乘一个 projection。Qwen4 的真实
previous hidden 是四路 `8192`，必须按 group 2048 norm 后分成四流。把
`inputs.conditioning` 的宽度改成 8192 仍不够，因为后续单投影与 residual 形状
会一起错。

现有 `MtpWeights` 注释和 `bind_block(..., "mtp/layers/0", ..., 0)` 已避免把 MTP
layer 0 误绑到主 layer 0，但其内部没有 Qwen4 MTP 的专用 HC facade。因此这条
“MTP 有自己的 layer 0”只证明了索引隔离，不证明 state 在
`MtpCache`/`DynamicCache` 下能按官方压缩与 HC 恢复。

## 10. 可复用协议与不可复用数学

### 10.1 可复用的 transaction 外形

`test_mtp_transactions.py` 覆盖了：

- draft -> verify -> commit/abort 的合法转换。
- 重复 commit 拒绝。
- 非法 accepted prefix 不进入 native commit。
- cancel 丢弃 pending verification。
- batch 校验在所有行发布之前完成。
- partial/joint batch 的每个 slot 独立决策。
- combined native handoff 不重复 verify。

这些可复用为 Qwen4 MTP 的外围状态机，但只能证明 token/prefix/publication
接口的形状。CUDA transaction adapter 已有 draft/verify/commit/abort、partial accept、
bonus/fallback、batch validation、GDN replay record/fold、PXA/RNG 的基础，都可作为
后续 MTP-03 的起点。

### 10.2 不能直接复用的数学

以下不是换权重名、加一个 cache handler 或打开已有 MTP flag 就能修好的：

1. Qwen4 MTP stem 是 normalization -> separate projection -> 4-stream broadcast，
   不是现存 concat single projection。
2. MTP decoder block 是 QSA indexed attention，不是现有 dense causal attention。
3. MTP indexer 有 compressed key、raw/M-RoPE tail 和 mask frontier，现有主/索引
   state 布局没有 MTP 的第 11 层空间。
4. attn/MLP 的 HC injection 与 top HC final mix 改变 residual 维度和 downstream
   hidden，不能由现有 AddResidual/单流 hidden 替换。
5. 目标 GDN 与 PLE 有不可由 KV length 截断恢复的 recurrence/history。
6. MTP 没有自己的 PLE 子路径。target verify 的候选 token 必须推进 target PLE 状态，
   MTP draft 不应凭空查 MTP PLE 表。
7. `qwen4_convert.py` 当前只生成 text component；现有 qwen3.5 MTP artifact 的 shape
   契约与真实 Qwen4 不符，因此没有能直接加载的真实 MTP 组件。

## 11. 复现与断言结果

在仓库根目录运行：

```bash
python3 tools/quantization/qwen4_mtp_inventory.py --assert
```

本次实际结果：

```text
PASS all frozen references and MTP header assertions
```

脚本断言包括：

- Python 安装的 config/index/code reference SHA256 与文件大小。
- 33 个 shard 的 header 总字节和组合摘要。
- 64,361 个全局 tensor、1,565 个 MTP tensor。
- MTP 9 类张量的 shape/span、256 个专家集合、1 个 public layer index。
- MTP 总量 912,139,776 字节及 BF16/FP8/F32 独立字节。
- 主 embedding/head 两个不重叠 span、untied 配置，以及无 MTP-owned table/head。
- stem、layer 0、QSA、HC、router/shared 的关键映射 shape。
- MTP 不含 PLE 张量。

固定断言全部来自本轮本地落实的 reference。若未来 config、checkpoint 或安装的
Transformers 改变，脚本会拒绝继续，而不会静默沿用旧结论。

查看只读 header、仅 CPU 的审计输出：

```bash
python3 tools/quantization/qwen4_mtp_inventory.py
```

## 12. 剩余实现缺口

MTP-01 交付了可复现的审计和冻结契约。后续 MTP 工作至少需要：

1. 建立 Qwen4 `mtp` artifact component，分别映射 `e_proj`/`h_proj`、norm、QSA
   attention/indexer、routed/shared MoE、两层 block HC、top HC 与主 embedding/head
   alias。
2. 为 MTP 第 0 层建立独立 QSA dense K/V、compressed K、raw D128、cos/sin tail、
   mask 和 committed frontier，不能复用 target 的 10 层 key cache。
3. 实现四流 HC 的 Qwen4 MTP stem/block injection/top mixer，维护
   `[T,8192]` 与 `[T,2048]` 之间的显式边界。
4. 为 target verify 正确快照/分叉/恢复 GDN recurrence、conv history、PLE state 1
   和 state 2，以及 target/main QSA indexer 状态。
5. 将 proposal/acceptance 与 target/draft cache、RNG、sampling、rank epoch 原子发布。
6. 覆盖全接受、全拒绝、部分接受、replacement/bonus、重复 commit、取消、slot
   reuse、rank epoch 不一致与 max-context 边界。
7. 在先在 CPU/reference 上对拍 Qwen4 MTP 和 target verify，再在主模型通过后做
   GPU 路径；不能把当前 transaction 测试当作 MTP 数学或真实状态恢复的通过证据。

## 13. 原生适配进展（2026-12-08）

转换器的 `--include-mtp` 导出一个物理 MTP 层，复用主 embedding 与 LM head。CUDA
执行四流 stem、QSA、两次 block HC 注入、MoE 和 top HC mixer。独立 MTP
索引缓存维护压缩 K、tail、旋转状态和 frontier。Draft 结束时恢复索引状态。

Verify 最初尝试整窗执行。早期因整窗与逐 token decode 的最大 logits
绝对差 `0.03125` 而退回逐 token；2026-12-09 的因果探针与逐层残差对照确认
这是 BF16 reduction order（以及 MoE 路由翻转），并非跨 token 污染或越界，
且整窗 verify 与普通 rectangular width=k+1 target pass 逐元素相等，因此
重新启用单窗口 `M=k+1` verify。部分接受时恢复 `verification_image` 后按
接受前缀 fold GDN、extract PLE、重放 QSA records 和 MTP history；取消时恢复
原镜像。详见 [PERF-04-MTP-WINDOW-VERIFY.md](PERF-04-MTP-WINDOW-VERIFY.md)。

通过 `tools/safe_run.sh` 在 RTX 2080 Ti 上验证四层目标产物。产物复用已量化的前
四层目标权重，并使用 checkpoint 的 MTP 直接张量和单独量化的 256 个真实 MTP
路由专家（W4 gate/up、W5 down，`iterations=0`）。`k=2` 时，TP1 eager 和 TP2
CUDA Graph 均通过目标逐 token logits 对照（`rtol=1e-5`、`atol=1e-5`），覆盖取消、
部分提交、完整提交、批内不同提交长度、slot 复用和跨四 token QSA 压缩分组。
`test_qwen4_mtp_cuda.py` 共通过 2 项（36.28 秒），无新增 Xid（`203 → 203`）。
2026-12-09 整窗 verify 复跑 4 层 2 项（29.25 秒）、40 层 TP2 1 项（49.8 秒），
均无新增 Xid；测试同时用逐元素探针确认整窗 verify 与普通 width-3 target 相等。
完整 40 层验收产物复用原 W4/W5 主模型和上述 MTP 张量，组装过程不涉及量化。
产物临时存放在 `/dev/shm/qwen4-mtp-real-40l.shiftr`，其中 MTP 对象共
579,075,584 字节（约 552 MiB）。同一回归在 40 层 TP2 CUDA Graph、`k=2`
配置下通过（1 项，51.55 秒），无新增 Xid（`203 → 203`）。Draft 与官方
reference 的数值对照仍待验收。

通过 `prepare_profiles` 和 `InferenceService.complete` 验证完整 40 层生成。
同一产物、TP2 CUDA Graph、context 256、单请求贪心解码，每条生成 24 个 token。
关闭 MTP 与 `k=1` 至 `k=5` 的输出 token 序列逐项一致，所有运行均无新增 Xid。

提示词分别为 `Count from one to ten in English:` 和 `Explain why the sky appears blue in one paragraph.`。

| Draft 深度 | 数数（token/s） | 接受 / 提议 | 天空（token/s） | 接受 / 提议 |
| --- | ---: | ---: | ---: | ---: |
| 关闭 | 43.82 | — | 54.02 | — |
| 1 | 24.22 | 10 / 12 | 30.86 | 10 / 12 |
| 2 | 21.38 | 11 / 22 | 26.68 | 12 / 20 |
| 3 | 18.99 | 11 / 32 | 22.44 | 12 / 29 |
| 4 | 17.06 | 11 / 42 | 19.45 | 12 / 38 |
| 5 | 14.08 | 11 / 51 | 17.19 | 12 / 46 |

上表采集于 Commit 重算接受前缀的版本，指标为 `decode_tokens_per_second`。
这两条短请求中，`k=1` 的 MTP
吞吐最高，为普通解码的 55% 和 57%。`k=2` 至 `k=5` 接受的 token 数相同，提议
数量和验证开销随深度增加。

优化后的 Verify 保存各候选前缀的 StateImage。Commit 恢复接受前缀对应的镜像，
更新 host PLE token 历史与 frontier，复用验证期间写入的 KV。额外设备内存按
每个 slot 的 `k + 1` 份 StateImage 计入预算。40 层 TP2 Graph 事务回归再次
通过（52.31 秒，无新增 Xid）。同一 `k=2` 对照中，吞吐分别达到 35.36 和
47.86 token/s，接受率与输出 token 序列一致。关闭 CUDA Graph 后，同一 TP2
配置分别为 28.31 和 33.68 token/s，接受率和输出 token 序列保持一致，
`tools/safe_run.sh` 记录无新增 Xid。该版本 Verify 仍执行逐 token 目标解码；2026-12-09 已改为整窗 `M=k+1` verify，见 PERF-04。
同一 40 层 W4/W5 产物在单张 RTX 2080 Ti（22 GiB）、`k=2`、context 256、
单请求配置下，模型权重预算要求 25,127,343,104 字节（23.40 GiB），可用
22,831,955,968 字节（21.26 GiB）。加载在预算检查处退出，未进入生成；
`tools/safe_run.sh` 记录无新增 Xid。优化后其余深度、hot embedding 对照和
INT8/FP16 Draft 未测。

使用真实四层产物在 TP1 eager 下对照同一序列的逐 token 和整窗前向。窗口固定
为三个 token，起点分别为 4、5、6、7。四个窗口的第一行已有 logits 差异，
全窗口最大绝对误差为 0.046875，12 行的 top-1 相同。第一行差异说明仅修复
部分提交的前缀状态不足以通过逐 token 数值回归，还需定位随执行形状变化的
算子差异。`tools/safe_run.sh` 记录无新增 Xid。

保持三个 token 的主模型前向，只请求第一列 logits，使 LM head 单列执行。
相对逐 token 基线，四个窗口首列的最大绝对误差仍分别为 0.03125、0.0390625、
0.046875 和 0.02734375。单列和三列 LM head 的首列结果最多相差 0.0078125。
因此主模型隐藏状态也需要逐层对照，单独统一 LM head 执行形状不足以消除偏差。
`tools/safe_run.sh` 记录无新增 Xid（`203 → 203`）。

### 40 层短窗口前向延迟

使用完整 W4/W5 产物、双 RTX 2080 Ti、TP2 eager。每次先 prefill 16 个 token，
再用同一序列执行宽度 1–8 的连续窗口。每个宽度和输出模式取五次 CUDA event
计时的中位数，首轮丢弃。此处测量普通 `execute`，用于诊断整窗前向的成本。

| 窗口 token 数 | 不计算 LM head（ms） | 首列 LM head（ms） | 全列 LM head（ms） |
| ---: | ---: | ---: | ---: |
| 1 | 13.70 | 20.88 | 18.43 |
| 2 | 125.51 | 128.74 | 134.80 |
| 3 | 128.83 | 130.58 | 138.64 |
| 4 | 132.29 | 132.84 | 139.89 |
| 5 | 133.84 | 134.79 | 139.65 |
| 6 | 131.88 | 136.08 | 140.81 |
| 7 | 134.68 | 138.83 | 142.29 |
| 8 | 136.85 | 136.83 | 143.80 |

跳变在 LM head 前已出现。宽度 2 的主模型前向是宽度 1 的 9.16 倍。
宽度 3 的前向为 128.83 ms，约为三次宽度 1 的 3.13 倍。
宽度 1 的两组 LM head 请求等价，其测量差异反映了组间波动。
测试复用现有权重，无新增 Xid（`203 → 203`）。

后续 kernel 归因确认跳变 100% 来自 SM75 的 BF16 GEMM 退化：`M=1` 走
`gemvx`，`M>=2` 落到无 split-K 的 `magma_sgemmEx_kernel`，HC 的
`N=4/256, K=8192` 在整个窗口只开 1–4 个 CTA。修复见
[PERF-03-SMALL-M.md](PERF-03-SMALL-M.md)：`T<=8` 的 HC 与 2048 宽投影（含
TP2 分片 `4096×2048`、`256×2048`）改用 weight-reuse SIMT，窗口内 MAGMA
降到 0：

| 窗口 token 数 | 修复前 no-head (ms) | 修复后 no-head (ms) |
| ---: | ---: | ---: |
| 1 | 13.70 | 11.11 |
| 2 | 125.51 | 12.00 |
| 3 | 128.83 | 13.40 |
| 4 | 132.29 | 14.95 |
| 8 | 136.85 | 20.29 |

上文第 13 节的两张 MTP 端到端吞吐表采集于 PERF-03 之前。窗口修复后 target
verify 前向从 128.83 ms 降到 13.40 ms（那时仍是逐行 verify）；改用整窗
`M=k+1` 后，TP2 40 层 `k=2` 的 target pass 进一步降到约 19.5 ms。`tools/qwen4_mtp_bench.py`
在 TP2 graph、24 token、3 轮中位数下重测（详见
[PERF-03-MTP-THROUGHPUT.md](PERF-03-MTP-THROUGHPUT.md) 与
[PERF-04-MTP-WINDOW-VERIFY.md](PERF-04-MTP-WINDOW-VERIFY.md)）：

| 深度 | PERF-03 逐行 Count/Sky | PERF-04 整窗 Count/Sky |
| ---: | ---: | ---: |
| 1 | 58.00 / 64.05 | **60.73 / 78.74** |
| 2 | 49.79 / 51.27 | **63.33 / 73.75** |
| 3 | 40.05 / 44.09 | **60.40 / 59.84** |
| 4 | 34.27 / 36.26 | **54.28 / 52.74** |
| 5 | 29.44 / 30.98 | **52.44 / 46.34** |

关闭 MTP 基线为 64.50/78.01。整窗后 `k=1`/`k=2` 已基本与基线持平（Count
94%–98%，Sky 95%–101%）；64-token 复核中 `k=2` 为 73.97/74.05 tok/s，
与关闭 MTP 的 73.18/77.28 基本持平。
