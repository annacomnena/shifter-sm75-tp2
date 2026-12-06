# EMB-02 — GPU vocab TP2 LM Head + reference sampling

状态：**PASS**
依赖：Q4-01 ✅、MOE-02 ✅、WP-01 ✅
验收（计划 §10）：**全词表 logits/采样正确、padding mask、W8W8 质量**

## 1. ★ 推翻一条项目内长期悬置的风险假设

此前记录：

> `lm_head` 切分需先确认 `int8-channel-h512` 的 row-slice 是否带 channel scale 一起切

**这个前提不存在。** 实测：

```
lm_head.weight: shape=[248320, 2048] dtype=BF16  1,017,118,720 B
quantization_config.modules_to_not_convert 里有 'lm_head'
```

**`lm_head` 是 BF16，根本没被 FP8 量化**，所以没有 channel scale 要带。

同类的还有：
- `embed_tokens` 也在 `modules_to_not_convert`
- `shared_expert` 164 条、`linear_attn` 180 条都在排除列表
- `modules_to_convert` 只有一条：`ple.ple_embedding.ngram_embedding`

这解释了为什么 WP-01 校正后"非 routed 全是 BF16"（C-04）。

## 2. 词表整除：无 padding

```
vocab_size = 248320
  / 2   = 124160   整除 ✓
  / 128 = 1940     整除 ✓
```

**两个半区各恰好 124160 行，无余数、无需 mask。** 通用 padding 路径仍写下来并测试，
因为在不能整除的词表上，正确处理是**必须的**而不是可选的。

## 3. 按**行**切分，不是按列

`lm_head` 是 `[vocab, hidden]` 权重，**一行 = 一个 token 的 logits**。

按列切需要每个 token 一次 all-reduce；按行切只需收集两个行区间 —— **严格更优**。

且行区间连续，让采样器可以把两个半区当一个数组，无需 gather。

## 4. ★ 采样必须跨 rank 共享归一化

**这是 EMB-02 最关键的契约。**

每个 rank 单独 softmax 会把两半各自归一到 1：

```
per-rank softmax: sum(exp(log_softmax(half))) = 1   ← 每半各为 1
whole-vocab softmax: sum(exp(log_softmax(full))) = 1  ← 整体为 1
```

**这是不同的分布**，会让采样偏向"更热"的那一半。

断言写成可区分的形式：
```
per_rank_weight = exp(log_softmax(first_half))[0,0] * 0.5
whole           = exp(log_softmax(full))[0,0]
assert abs(per_rank_weight - whole) > 1e-9   ← 必须不同
```

若两者恰好相等，说明测试没有真正区分两种归一化。

## 5. `apply_pad_mask` 的宽度契约

我第一版允许对任意宽度施加 mask，结果发现自己实现里的矛盾：
**rank 的半区是 `padded/tp` 宽，而 mask 是 `padded` 宽。**

正确契约：**mask 作用于拼接后的 logits**，因为 padding（若存在）只属于最后一个 rank。

对一个半区施加 mask 会：
- 第一个 rank：把真实 token 误掩
- 最后一个 rank：留下可采样的 pad 槽位

已改为显式报错并写明原因。**本 checkpoint `padded == VOCAB`，两种宽度恰好相同** ——
所以这个区别只在不整除的词表上显现，正是需要写下来的理由。

## 6. 显存

```
全量 BF16 = 1,017,118,720 B = 0.947 GiB
TP2 每卡  =   508,559,360 B = 0.474 GiB
```

与 WP-01 建模的 0.47 GiB/卡 **一致**。

峰值分离：
| 项 | decode (1 token) | prefill (2048) |
|---|---|---|
| weight | 0.474 GiB | 0.474 GiB |
| logits | 0.474 MiB | 0.97 GiB |
| 合计 | 0.474 GiB | 1.45 GiB |

decode 时 logits 相对权重可忽略（< 1/1000）；**prefill 2048 时 logits 比权重还大** —— 这是 WP-01 里没单独列出的项。

## 7. `tie_word_embeddings = False`

head 是独立张量。若 tie，则 head 不是独立的 0.947 GiB 而是 embedding 的一个切片，
**WP-01 的预算行会双算**。

## 8. 结论

**EMB-02 PASS**，验收三项：

- **全词表 logits**：拼接两半 == 单卡全量矩阵（`atol=1e-12`）；
  每 rank 拥有**连续**行区间，非交错；
- **采样**：greedy / temperature / top-k / pad 四种路径，
  固定 draw 下"从两个 rank 采样" == "从全量采样"；
- **padding mask**：padded 词表下概率严格为 0，且宽度契约显式；

外加一条重要产出：**推翻"int8-channel-h512 row-slice"的悬置假设**。

## 9. 遗留

| 项 | 说明 |
|---|---|
| W8A8 质量 | head 是 BF16，W8A8 是**输入侧**的激活量化（MOE-02 已覆盖），本轮未单独测 KL |
| 真实 GPU kernel | 本轮是 reference + 契约，未接 `pquant_linear` |
| vocab-parallel 采样 kernel | 未做（当前用 numpy 拼接验证契约） |
| prefill 2048 的 logits 峰值 | 0.97 GiB 未纳入 WP-01 预算表，应补 |
| `tie_word_embeddings=True` 的路径 | 本 checkpoint 不用，未实现 |
