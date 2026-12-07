# Qwen4 的 finish 语义 —— 无 final_norm

状态：**final mix 已实现并通过 SM75 算子对拍**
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
差异很小，但**记账口径错了**：那份报告说"80 sets"，另有 1 套文本顶端 mixer。MTP 自有 2 套层内 mixer 和 1 套顶端 mixer。

## 6. SM75 执行

通用 profile 接口仍会进入 `mix/operands.cpp` 的固定几何校验。现有 `hc_mix` 只接受 hidden 2560、4 流、rank 320。Qwen4 的两组矩阵形状也超出了 `linear` 的 BF16 注册表。

`qwen4_final_mix` 复用 `bf16_matrix_product` 完成两次投影。它先对原始四流残差执行分组 offset RMSNorm，再执行 down、除以流数、SiLU、up、sigmoid 和流间均值，保留官方算子之间的 BF16 舍入。`finish()` 将 2048 宽的混合结果直接写入 hidden 输出。现有单流路径仍调用原有 RMSNorm。

顶端 mixer 的三个 BF16 权重来自文本参数装填。运行时和 workspace 规划使用同一缓冲区布局。2048 token 时，normalized 和 gate 各占 32 MiB，down 占 1 MiB，合计 65 MiB，四流残差和输出另计。

## 7. 验证与剩余工作

- `_cuda` 完整构建通过。
- SM75 上用 checkpoint 几何和合成 BF16 权重跑 1 token 与 33 token，两个结果均通过 PyTorch 数值对拍。完整 runtime 回归为 1324 项通过、26 项跳过。GPU 测试由 `safe_run.sh` 执行，新增 Xid 为 0。
- 当前 `TextRun` 在四流残差未就位时提前报错。FUSE-02d 仍需完成 prefix 展开、逐层 HC 注入、PLE 状态与执行，以及相应的常驻 workspace 规划。完整 Qwen4 prefill、decode 和 PPL/KL 尚未验证。
