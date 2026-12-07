# FUSE-02d 前置 —— HC 让残差流变 4 流的连锁影响

状态：**结构性分析完成**（不实现 kernel）
依赖：FUSE-02c

## 1. ★ 官方语义（已读全，非推断）

`modeling_qwen4_moe.py`：

```
text model（:1667, :1675）
  hidden = embed_tokens[2048,T]
  hidden = hidden.repeat(1,1,hc_count)      → [8192,T]     ★ 展开一次
  for layer: hidden = decoder_layer(hidden)
  hidden = hyper_connection_mixer(hidden)   → [2048,T]     ★ 最后压回

decoder layer（:1555-1571，hidden 进出都是 [8192,T]）
  if ple:            hidden = hidden + ple(hidden)
  (mixed,hyper,inj) = attn_hyper_connection(hidden)
  mixed             = attn_or_gdn(mixed)      ← 块在 [2048,T] 上跑
  hidden            = hyper + (mixed ⊗ inj).flatten(-2)
  (mixed,hyper,inj) = mlp_hyper_connection(hidden)
  mixed             = mlp(mixed)
  hidden            = hyper + (mixed ⊗ inj).flatten(-2)
```

## 2. 核心结论

**residual 在全 40 层都是 `[8192,T]`，只有两处是 `[2048,T]`**：

| 位置 | 宽度 |
|---|---|
| `prefix` 之后（repeat **一次**）| 8192 |
| 每层 `attn_hc` 的 `mixed` 输出 | 2048 |
| 每层 `mlp_hc` 的 `mixed` 输出 | 2048 |
| `finish` 的 `hyper_connection_mixer`（`use_combine=False`）| 2048 |

**所以 HC 不是"每层加两次计算"，而是"残差流的宽度从 2048 变 8192"。**

## 3. ★ 这个发现解释了 FUSE-02c 的宽度不对称

```python
if self.ple is not None:
    hidden_states = hidden_states + self.ple(hidden_states, ...)
```

**PLE 的加法发生在 `[8192,T]` 上** —— 所以 `key_proj` 必须写 `hc_count*hidden`。
这不是设计选择，是**位置决定的**：PLE 在 4 流残差上加，它就必须产出 4 流。

`value_proj` 写 `hidden` 是因为它先被 `sigmoid(gate)` 加权再展平 —— 单流足够。

## 4. `use_combine=False` 的确切含义

```python
self.block_inject_weight = nn.Linear(hc_hidden, hc_count, bias=False) if use_combine else None
...
if self.block_inject_weight is None:
    return mixed_input          # 只返回 2048 的混合
return mixed_input, hyper_input, injection_weights   # 返回三件套
```

**顶端 mixer 没有 `block_inject`，所以只返回 `mixed_input`** ——
它**不做残差回写**，因为它后面没有块了。这印证 FUSE-02/FUSE-02c 的
"`block_inject` 缺失 = 无块可注入"。

## 5. 7 处受影响的现有代码（精确清单）

| # | 位置 | 现状 | 需改为 |
|---|---|---|---|
| 1 | `text.cpp:112` `residual_ = alloc({channels, columns})` | `[2048,T]` | `[8192,T]` |
| 2 | `prefix()` | embedding 直接拷贝 | **expand** 到 4 流 |
| 3 | `mixer(layer)` | `rmsnorm→mixer→out+residual` | `hc_mix` 前夹 + `hc_combine` 后夹 |
| 4 | `post_mixer(layer)` | 同上 | 同上 |
| 5 | `finish()` | `rmsnorm(residual, final_norm)` | 先 `hc_mix`（`use_combine=False`）再 norm |
| 6 | TP allreduce（`text.cpp:283`）| 在 `residual` 上 | **在 4 流上还是 2048 上？** 需核实 |
| 7 | `hidden_` 输出 | `[2048,T]` | 保持 2048（LM head 输入）|

## 6. 每个 scope 的缓冲区成本（`Scope` 是 RAII 复用）

| chunk | 4 流 residual | normalized | mix 下 | mix 上 | 合计 |
|---|---|---|---|---|---|
| 2048 | 32.0 MiB | 32.0 MiB | 1.0 MiB | 32.0 MiB | **96 MiB** |
| 512 | 8.0 | 8.0 | 0.25 | 8.0 | **24 MiB** |
| 128 | 2.0 | 2.0 | 0.06 | 2.0 | **6 MiB** |

**`Scope` 在每层释放并复用，所以只需一份**，不是 ×40。

## 7. 为什么这是结构性而非接线

`residual_` 的**类型不变**（仍是 `Tensor`），但**语义变了**：
- 之前：`residual` = 累积隐藏状态
- 之后：`residual` = 4 条并行残差流

**所有读写 `residual_` 的代码都要重新审视**，共 7 处，其中 TP allreduce
（第 6 项）**语义未定**。

## 8. 三个关键点：两个已定，一个待定

### 8.1 ✅ TP allreduce 的宽度 —— 硬约束决定必须在 2048 上

`p2p_allreduce.cu:114`：

```cpp
if (residual.dtype != DType::BF16 || residual.ne[0] != tp.hidden_size || ...)
    throw std::invalid_argument("p2p_allreduce_residual_bf16: invalid residual shape or dtype");
```

`TpP2pState::hidden_size`（`p2p_allreduce.h:17`）**构造时固定**，
`local_slot_tensor` 也按 `{hidden_size, tokens}` 建。

**结论：allreduce 只能在 `[2048,T]` 上。在 4 流上会直接抛校验失败。**

**这不是设计偏好，是硬约束**。所以 HC 的 TP 放置只能是：

```
hc_mix → mixed[2048] → 块 → allreduce(mixed) → hc_combine → residual[8192]
```

**通信量不变**（2048，与现有 Qwen3.5 完全一致）。

### 8.2 ✅ 4 流残差在 TP2 下是复制的

证据链：allreduce 的**目标**是 `residual.ne[0] == 2048` 的完整张量，
所以 `residual_` 在 TP2 下**每卡一份完整拷贝**（这是现状，不是新变化）。

4 流则每卡 8192 宽，**未分片**：
| chunk | 4 流 residual/卡 | 若分片本可 |
|---|---|---|
| 2048 | 32.0 MiB | 16.0 |
| 512 | 8.0 MiB | 4.0 |

**chunk=2048 时 32 MiB 占 22 GiB 预算的 0.14%** —— 可接受但需记账。

### 8.3 ❌ feature sink 捕获宽度 —— 仍未定

每层 `capture_features(layer)` 捕获的是 `residual_`（改后为 8192）
还是块输出（2048）？**官方 `_can_record_outputs` 记 `Qwen4MoeTextDecoderLayer`**，
其输出是 `hidden`（8192）。**但我方 Q4-04 的 feature 机制是为 Qwen3.5 的
2048 设计的**，宽度变化会影响下游所有 feature 消费者。

**这一项需要先读我方 feature 的消费者代码，本任务未做。**

## 9. 实测依据

| 项 | 值 |
|---|---|
| 官方源码行 | `:1667` repeat、`:1675` finish mixer、`:1555-1571` layer、`:1511` `use_combine` |
| `hc_count` | 4 |
| `hidden_size` | 2048 |
| 4 流宽度 | 8192 |
| 每 scope（chunk 2048）| 96 MiB |
| 新增 Xid | **0** |
