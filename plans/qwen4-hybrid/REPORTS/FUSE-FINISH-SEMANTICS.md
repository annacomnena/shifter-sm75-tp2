# Qwen4 的 finish 语义 —— 无 final_norm

状态：**判定完成**（推翻一条前提 + 修正一处预算）
依赖：FUSE-FEATURE-SINK

## 1. ★ 最重要：Qwen4 根本没有 final_norm

上一份报告把 `finish()` 记为"同类宽度冲突（8192 vs 2048）"。
**实际是语义完全不同 —— Qwen4 没有 final_norm。**

checkpoint 实测（`model.safetensors.index.json` 全量扫描）：

```
是否有 final_norm : False
是否有 model.norm : False
文本侧唯一非层 norm: hyper_connection_mixer.hc_norm.weight  ([8192])
```

（其余全是 `model.visual.*` 的视觉塔，与文本无关。）

## 2. 官方 finish 路径

```python
# modeling_qwen4_moe.py:1675 + :2494
hidden_states = self.hyper_connection_mixer(hidden_states)   # [8192] -> [2048]
return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)

# Qwen4MoeForCausalLM:
self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
```

**`last_hidden_state` 直接喂 `lm_head`，中间没有任何 norm。**

## 3. 两种 finish 的对比

| | Qwen3.5 | Qwen4 |
|---|---|---|
| 残差宽度 | `[2048,T]` 全程 | `[8192,T]` 直到末尾 |
| 末尾操作 | `rmsnorm(residual, final_norm)` | `hc_mix(normalized)` → `[2048,T]` |
| `final_norm` | **有**，`[2048]` | **无** |
| 输出 | `[2048,T]` | `[2048,T]`（经 hc_mix 压回）|

**两者输出宽度相同，路径完全不同。**

## 4. ★ 这推翻了 CommonContext / WP-01 的一处记账

WP-01 的 `final_norm` 记账（Qwen3.5 的 2048 × 2 B = 4 KiB）在 Qwen4 上**不存在**。

**但净值可忽略**：−4 KiB。真正的变化在**调用路径**，不在字节数。

**真正的预算问题是另一处**（见第 5 节）。

## 5. ★ 自洽验算第 4 次抓 bug：HC 参数漏了顶端 mixer

FUSE-03 记录 `338,821,120` 参数 = **仅层内 80 套**（40 层 × attn/mlp × 4,235,264）。

**漏了顶端 `hyper_connection_mixer` 的 3 张量**：

```
hc_norm  [8192]            =     8,192
down     [256, 8192]       = 2,097,152
up       [8192, 256]       = 2,097,152
                             -----------
                             4,202,496
```

**修正后**：

| 范围 | 参数 | 大小 |
|---|---|---|
| 文本 80 套 + 顶端 mixer | **343,023,616** | **0.639 GiB** |
| MTP（2 套 + 自己 mixer）| 12,673,024 | 24.17 MiB |
| **全量** | **355,696,640** | **0.663 GiB** |

**FUSE-03 的 338,821,120 少 4,202,496（0.0078 GiB）。**
差异很小，但**记账口径错了**：那份报告说"80 sets"，而实际是 82 套（80 层内 + 1 文本顶端 + 1 MTP 顶端）。

## 6. `hc_mix` 对 Qwen4 几何通用（已核实）

| 检查项 | 结果 |
|---|---|
| 尺寸来源 | `LinearProfile{n,k,policy}` → `w.n = profile.n`（**从权重推导**）|
| 是否硬编码 2560/10240/324/320 | **否**（grep 零命中，只在文档注释里举例）|
| workspace 查询 | `hc_mix_workspace_capacity_bytes(HcMixProfile...)` 提供 |
| Qwen4 几何 | down `[256,8192]`、up `[8192,256]` → **可支持** |

**`hc_mix` 不需要改。**

## 7. finish() 的正确实现（供 FUSE-02d）

```cpp
void TextRun::finish() {
    if (config.hyper_connection) {
        // Qwen4: hc_mix(normalized[8192]) -> sample_hidden[2048]
        //       hc_norm 已在 hc_mix 内部使用
        //       无 final_norm
        hc_mix(normalized, HcFinalMixWeights{down,up}, workspace, hidden_, ...);
    } else {
        // Qwen3.5: 原样
        rmsnorm(residual_, text.final_norm, eps, true, hidden_);
    }
}
```

**`use_combine=False` 对应 `HcFinalMixWeights`**（只有 down/up，无 `block_inject`），
正是 FUSE-02/02c 说的"无块可注入"。

## 8. 结果

| 项 | 值 |
|---|---|
| 全套 | **1314 passed, 26 skipped, 0 failed**（本任务仅文档）|
| `final_norm` 在 Qwen4 | **不存在**（checkpoint 实测）|
| HC 参数修正 | 338,821,120 → **343,023,616**（文本）|
| `hc_mix` 几何 | **通用**，无需改 |
| 新增 Xid | **0** |

## 9. 已补（本任务续）

- `TextWeights::hyper_connection_mixer`（optional）
- `TextParameters::hyper_connection_mixer`（optional）
- `bind_text`：`final_norm` 与 mixer **二选一**（非先后）
- `RegionBindings::hc_final_mix`（`HcFinalMix` 显式类型，因重载）

## 10. 遗留

| 项 | 说明 |
|---|---|
| **FUSE-03 报告的原始数字** | 未回改那份报告本体，修正记在 TASKS 与本报告 |
| **`finish()` 的实现** | 语义已定，代码未写（FUSE-02d）|
| `hc_mix` 的 workspace 容量 | `hc_mix_workspace_capacity_bytes` 存在，未接入 workspace 规划 |
| 顶端 mixer 的 4 流 → 2048 | `finish` 需 `normalized[8192]` 的输入，即层末的 combine 输出 |
