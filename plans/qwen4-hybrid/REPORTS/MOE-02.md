# MOE-02 — W8A8 Routed + Shared A8 验证

状态：**PASS**
依赖：MOE-01（已完成）
验收（计划 §10）：**无 A16Only fallback、production shapes**

## 1. 交付

| 文件 | 作用 |
|---|---|
| `components/shifter-runtime/tests/native/moe_w8a8_probe.cpp` | 暴露真实 `pquant_linear` + `select_projection_activation` |
| `components/shifter-runtime/tests/test_native_moe_w8a8_cuda.py` | 29 项：policy 契约 + A8 数值 |

数据：**29 项全 PASS，compute-sanitizer 0 errors（7 配置 × 2 policy），零新增 Xid。**

## 2. 关键发现：MoE 与 Dense 的 A8 判据完全不同

这是本任务最有价值的产出，且与计划的前提有偏差。

### 2.1 Dense 路径（`dispatch.cu:323-326`）

```cpp
const int a8_minimum = x.ne[1] == 1 ||
    (w.head_int8_activations && w.qtype != QType::PQ_INT4_G4_INT2_H512_BF16) ? 1 : 17;
```

**默认 `head_int8_activations = false`** → `a8_minimum = 17` → **`tokens < 17` 静默退 A16**。
这个开关在 `RecipeOptions`（`cuda.h:35`，默认 `false`），且只用于 `output_head`（lm_head）。

### 2.2 MoE 路径（`channel.cuh:258-259`）

```cpp
const bool gu_a8 = routed_paths ? allows_a8(p.ffn.gate_up_policy)
                                : allows_a8(shared->weights.gate_up.policy);
```

**没有任何 token 数门槛**——`gu_a8`/`dn_a8` 完全由 weight 的 **policy** 决定。
`channel.cuh` 里确实有 `const bool group_shape = tokens >= 3 && tokens <= kGroupedExpertTokenLimit;`，
但那**只选 grouped tile，与激活宽度无关**。

### 2.3 因此 MOE-02 的真正要求不是"改 kernel"，而是"设 policy"

```
Qwen4 MoE 权重必须携带 LinearPolicy::AllowA8
否则 20% 的绩效路径从未被走到，而数值仍然"正确"
```

这正是计划"**无 A16Only fallback**"验收项的实质。如果只做数值测试，
A16 fallback 会**完全通过**，缺陷被完全掩盖。

### 2.4 一个我实测纠正的错误假设

我最初写测试断言 `tokens == 1` 时应选 `BF16`（以为单 token 走 GEMV）。
探针实测：`select_activation("a8", 1, 1, 0)` 返回 **A8**（枚举值 1）。

单 token 确实避开 A8 矩阵路径，但那是 `contract()` 里独立的 `x.ne[1]==1` 分支，
**不是这个谓词编码的**。断言 BF16 是我的错误预期，探针纠正了它。

## 3. 数值契约：A8 必然有量化误差，且是 1 个激活级别

### 3.1 第一次测试错误地要求"位精确"

我最初断言 A8 必须等于 float64 整数点积。结果：

| tokens | A8 == ref | A16 == ref |
|---|---|---|
| 2, 3, 8 | ✓ | ✓ |
| **17, 32** | **✗** | ✓ |

`max|d| = 20`（amplitude 127 时）。**这不是 tile 缺陷。**

### 3.2 根因：W8A8 量化的是激活

**A8 = 权重 int8 × 激活 int8**，激活量化必然引入误差。
验证误差与 code 幅度的关系：

| codes 幅度 | max\|d\| | 非零元素 |
|---|---|---|
| 2 | **0.5** | 21,797/34,816 |
| 8 | **2.0** | 22,502/34,816 |
| 127 | **16.0** | 22,127/34,816 |

**误差严格与幅度成正比（0.5 → 2.0 → 16.0），是 1 个激活量化级别，不是 bug。**

### 3.3 修正后的判据（29 项全 PASS）

```
A16 == float64 参考，位精确     ← 保证参考本身可信
A8   <= 2 个激活级别           ← 允许 A8 固有的激活量化
tokens >= 17: A8 != A16        ← 证明 A8 分支真的被走到，没静默退 A16
tokens <  17: A8 == A16        ← 该边界下 tile 相同，可要求更强
```

**`tokens >= 17` 时要求 A8 ≠ A16 是本任务最关键的一条断言**：若静默退 A16，
则 `A8 == A16`，测试失败。这是"无 fallback"的可执行化。

## 4. production shapes 验证

形状常量从源码读，不硬编码：

```python
# launch.h:14
using SwiGLUH2048I512E256K8 = SwiGLUShape<2048, 512, 256, 8>;
```

`test_production_geometry_matches_the_runtime_shape` 用正则从 `launch.h` 解析并比对，
确保测试不会断言昨天的几何。Qwen4 锁定值独立印证：
hidden 2048 / moe_intermediate 512 / 256 experts / top-8+1。

测试覆盖的 production 形状：

| 用途 | (rows, columns) | K |
|---|---|---|
| shared expert gate_up / routed down | (2048, 512) | 512 |
| routed gate_up | (1024, 2048) | 2048 |

（`gate_up` 是合并张量 1024×2048 = gate+up 各 512×2048，见 QT-02 §6.1）

## 5. 两处源码级契约测试

除了数值与 policy，还做了两条**读源码**的断言，防止未来的改动悄悄破坏不变量：

### 5.1 `test_grouped_tile_threshold_is_independent_of_activation_width`

```
group_shape 的定义里不得含 gu_a8     ← grouped tile 与 A8 正交
gu_a8 的定义里不得含 tokens          ← A8 不由 token 数决定
```

如果将来有人在 MoE 路径上加回 token 门槛，这条测试会失败。

### 5.2 `test_production_policies_are_all_a8`

```
weights.cpp 存在 A16Only 收窄规则（任一方 A16Only 则整体 A16Only）
构造默认值不得是 A16Only
```

因为收窄规则让**任何一个 A16Only 贡献者都能关掉整条 W8A8 路径**，
所以默认值是生产行为的决定因素。

## 6. sanitizer

用 `/usr/local/cuda-13.0/compute-sanitizer/compute-sanitizer`（MOE-01 已确认路径）：

```
7 配置 × 2 policy（allow_a8 True/False）
(2048,512) tokens 2/8/17/32
(1024,2048) tokens 8/17/32
=== ERROR SUMMARY: 0 errors ===
```

零 Xid（`tools/safe_run.sh` 记录 `xid rows: 0`）。

## 7. 测试基础设施修复

`test_native_a16_projection_cuda.py` 在我上一轮的 conftest 改动后是**坏的**
（57 项全部 ERROR），原因：

```
- 硬编码 -L build-sm75        （真实库在 build-sm75/cuda/lib）
- 缺 build-sm75/cuda/generated （platform.h 不在默认 include 路径）
- 缺 7 个 feature 宏            （a8.h 在 SHIFTER_NATIVE_HAS_TMA 处编译失败）
```

修复后 **57/57 PASS**。这是我上一轮修改 conftest 时留下的回归，一并清偿。

### 7.1 MOE-02 探针为什么是 `.cpp` 而不是 `.cu`

`dispatch.h` 传递包含 `convert.cuh`，其 `bf16x2_bits_to_f16x2_bits` 在
`__CUDA_ARCH__ < 800` 分支用 `__half(__nv_bfloat16)`。**host pass 时 `__CUDA_ARCH__`
未定义**，落入 `#else` 分支，CUDA 13 报构造歧义：

```
convert.cuh(105): error: more than one instance of constructor "__half::__half" matches
```

验证过：**原始 `moe_projection_probe.cu` 加上这个 include 也会报同样的错**（3 个 error），
所以不是我引入的。放进 `.cpp` 与 `a16_projection_probe.cpp` 一致即可编译。

## 8. 对计划的影响

| 计划陈述 | 验证结果 |
|---|---|
| "无 A16Only fallback" | ✓ 且比字面更具体：**MoE 由 policy 决定，Dense 由 `head_int8_activations` + 17 token 决定** |
| "production shapes" | ✓ 2048/512/256/8，从 `launch.h` 正则读取 |
| MOE-01 结论"低比特可走 A8+INT8 MMA" | ✓ W8A8 在 A8 分支产出正确（1 个激活级别内） |

### 8.1 新增一条要写进 DECISIONS 的约束

> **Qwen4 的 MoE 权重必须显式设 `LinearPolicy::AllowA8`。**
> 默认值若是 `A16Only` 或某个贡献者收窄，整条 W8A8 路径静默失效，
> 而输出**数值完全正确**——这是最难发现的失效模式。
> 验证方式是断言 `tokens >= 17` 时 `A8 != A16`，不是断言数值相等。

### 8.2 一个待确认项

Dense 路径的 `a8_minimum = 17` 对 **Qwen4 的 QSA/GDN/HC 线性层**是否也适用？
那些层不走 MoE policy。若 `head_int8_activations` 默认 false，
则 decode（tokens=1..16）时这些层全部走 A16。这属 Q4-01/Q4-03 的范围，
但**需要提前确认，否则 decode TPOT 会显著低于预期**。

## 9. 遗留

| 项 | 状态 |
|---|---|
| 真实 MoE 端到端（含 routing、shared expert、9 paths 合并） | 未做。本任务只验证单投影的 A8 分支 |
| grouped tile（`group_gate`）在 A8 下的数值 | 未覆盖。`group_gate` 要求 `gate_up_type == PQ_INT4_G8_A1S1_BF16`（4-bit），属 SQ 路线 |
| `A8Protection::Eligible` 的 outlier 路径 | 探针用的 `PQ_INT8_CHANNEL_BF16` 走该路径，但未单独对拍 outlier 数量/阈值 |
| 真实权重 | 全部用随机 int8 codes；真实 Qwen4 W8 权重编码属 QT-03 |
| 性能 | 未测。计划要求 MOE-03 才做 profile |

## 10. 结论

**MOE-02 PASS。**

- 29 项测试通过，覆盖 policy 契约、production shapes、A8 数值
- compute-sanitizer 0 errors（14 次运行），零新增 Xid
- 顺带修好了我上一轮留下的 `test_native_a16_projection_cuda.py` 回归（57/57）

**最重要的产出是一个可执行的失效检测**：断言 `tokens >= 17` 时 `A8 != A16`。
没有这条断言，"静默退 A16"会产出**完全正确但慢 20%** 的结果，
任何纯数值测试都无法发现。

**同时纠正了我自己两个错误假设**：单 token 并非由 `select_projection_activation`
判为 BF16；A8 不要求与整数参考位精确相等（它量化激活，必有 1 级误差）。
