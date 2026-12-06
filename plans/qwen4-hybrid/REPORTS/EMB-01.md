# EMB-01 — Token Embedding GPU baseline + CPU Gather

状态：**PASS**
依赖：Q4-01 ✅、WP-01 ✅
验收（计划 §10）：**同源 row、alias、Host/Device 路径、Prefill/Decode 对拍**

## 1. ★ 推翻"6 次 Xid 后不建议碰"的适用范围

此前记录：

> `embedding` 放 host 需改 `pquant_embedding` 的 int8 解包路径读 host 指针，6 次 Xid 后明确不建议立即碰

**这条风险对 Qwen4 不适用。** 证据链：

```
1. config.json modules_to_not_convert 含 'model.language_model.embed_tokens'
   → embedding 未被 FP8 量化
2. 实测 embed_tokens.weight dtype = BF16, shape = [248320, 2048]
3. embedding.cu:132  int8 分支 → detail::pquant_embedding（只服务 PQ_INT8_CHANNEL_BF16）
4. int8 dispatch 在 switch (table.qtype) 之前，BF16 走 case QType::BF16
   → launch_bf16_scalar / select_bf16（纯 device gather kernel）
```

**BF16 路径完全不碰 host 指针。** 那条风险在 `pquant_embedding`，是**本模型永不进入的路径**。

三项证据都写成可执行断言（dtype、分支隔离、dispatch 顺序）。

## 2. ★ 我的 alias 断言错了一次

第一版用 **shard 文件名不同**证明"两个张量独立"：
```
assert weight_map[embed] != weight_map[lm_head]
```
**失败** —— 两者都在 `model-00032-of-00033.safetensors`。

**同文件 ≠ 共享存储。** 正确的判据是 **`data_offsets` 字节区间**：

```
embedding_span = [a, b),  head_span = [c, d)
断言: span 不等 且 两区间不重叠（b <= c 或 d <= a）
且两者字节数都 == 1,017,118,720 (E.table_bytes())
```

`tie_word_embeddings = False` → head 是**独立缓冲区**；若 tie，checkpoint 里**根本不会有** `lm_head.weight` 这个条目。

**这正是"从分配代码读，不从变量名/文件名推断"纪律的又一次应用。**

## 3. 四项验收

### 3.1 同源 row（逐位）

gather 是**纯拷贝**不是计算，所以比较用 **`== 0.0`**：

```python
for token in (0, 1, 12345, 248319):
    assert np.array_equal(gather(table,[token])[0], table[token])
```

重复 id 必须产生**重复行**（不得去重）：
```
gather([5,5,5]) -> 三行完全相同
```

### 3.2 alias

`check_not_aliased(embedding, head)` 用 `np.shares_memory`：

| 场景 | 结果 |
|---|---|
| 两个独立表 | PASS |
| 同一 buffer | **报错** "share storage" |
| 一个 slice | **视为 aliased**（slice 共享存储） |

第三项是关键：去重产生 **view** 仍然是 bug。

### 3.3 Host/Device

- host 路径写成**显式逐行拷贝**（`for position, token in enumerate(ids): out[position] = table[token]`），
  **不用** `np.take` —— 否则两条路径共享代码，比较变成空断言
- 逐位相等
- **两者的输出都必须是拷贝**：写入 `out[0,0]=12345` 后 `table[9,0]` 不得变

### 3.4 Prefill/Decode

```python
ids = arange(13)*7
baseline = gather(ids)
for chunk in (1,2,3,5,7,13,100):
    assert array_equal(gather_prefill(ids,chunk), baseline)
```
**7 种 chunk 尺寸全部逐位相同**，含不整除的切分（13/3、13/5、13/7）。

并显式用差值断言：
```python
difference = gather_prefill(ids, chunk=2) - gather(ids)
assert abs(difference).max() == 0.0
```

## 4. 显存

```
table  = 1,017,118,720 B = 0.947 GiB     （持久，与 WP-01 一致）
row    = 4,096 B  (2048 × BF16)
prefill 2048 rows = 8.0 MiB              （比表小 100 倍以上）
```

decode 时 gathered rows **完全可忽略**；prefill 也只有 8 MiB。**embedding 的 0.947 GiB 几乎全是表**。

## 5. 输入校验

| 输入 | 行为 |
|---|---|
| id ≥ vocab | 报错（否则 gather 到表外） |
| id < 0 | 报错（numpy 负索引会**静默回绕到末尾行**） |
| 浮点 id | 报错 |
| 表行数不足 | 报错 |
| chunk ≤ 0 | 报错 |

**负 id 那条尤其重要**：numpy 会静默取末尾行，不报错、数值有限。

## 6. 结论

**EMB-01 PASS**，四项验收全过：

- 同源 row：`== 0.0` 逐位，含重复 id 不去重
- alias：`shares_memory` 判据，view 也算 aliased；checkpoint 用 `data_offsets` 取证
- Host/Device：逐位相等，且都返回拷贝
- Prefill/Decode：7 种 chunk 尺寸逐位相同

外加一条范围纠正：**6 次 Xid 的风险不覆盖 Qwen4 的 BF16 embedding**。

## 7. 遗留

| 项 | 说明 |
|---|---|
| 真实 GPU kernel 调用 | 本轮是 reference + 契约；未接 `embedding()` C++ 入口 |
| **embedding 真正放 host** | 本轮只验证 host-path **语义**，未实现 host-resident 表 |
| `--embedding-device cpu` 开关 | 未实现 |
| recovery.h 的 alias 去重 | 读到机制（`add_alias`/`first_alias`），未做 Qwen4 单测 |
| INT8 embedding 路径 | 本模型不用；仍受 6 次 Xid 风险约束 |
| Prefill 2048 + decode 混合 | 未测
