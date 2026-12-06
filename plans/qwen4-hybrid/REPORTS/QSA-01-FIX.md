# QSA-01 修复 — INT8 KV grouped 的零余量 arena

状态：**PASS**（14 个失败测试全修，全套 1180 passed）
依赖：QSA-01-BLOCKER（几何分析）

## 1. ★ 真凶与 QSA-01-BLOCKER 的判断不同

阻塞分析报告说 tiled kernel 的 `Br=64,Bc=32` 是问题，实测是 **55296 B、余 10240**。
本报告找到**真正零余量的地方**：

```cpp
// schedule.cuh:17  Int8KvGroupedMmaSchedule
static constexpr int kArenaBytes = 4 * KeyTile * 256;
```

| KeyTile | kArenaBytes |
|---|---|
| 32 | 32,768 B |
| **64** | **65,536 B** ← **正好等于 optin 上限，零余量** |

而 kernel 自己还有 static shared storage，所以 `KeyTile=64` 时**必然**在
`cudaFuncSetAttribute` 失败。

## 2. 何时选 KeyTile=64

```cpp
// instances.h  Int8KvGroupedInstance
kRowTiles = (Tokens * GroupSize + 15) / 16;
kWideKeys = GroupSize == 8 && kRowTiles >= 3;     // ← 这里
KeyTile   = kWideKeys ? 64 : 32;
```

| GroupSize | Tokens | kRowTiles | wide | KeyTile | arena |
|---|---|---|---|---|---|
| 8 | 1 | 1 | no | 32 | 32768 |
| 8 | 4 | 2 | no | 32 | 32768 |
| **8** | **6** | **3** | **YES** | **64** | **65536 ★** |
| 4 | any | ≤2 | no | 32 | 32768 |

**`GroupSize=8` 就是 Qwen4 的 H8**（`QHeads=16 / KVHeads=2 = 8`）。
**`p.width >= 6` 就触发** —— 这是 decode 之后的普通宽度，不是长上下文专属。

## 3. 为什么 `write.cu:129` 报了错

`write.cu:129` 是：

```cpp
storage_dispatch<...>(...);
CUDA_CHECK(cudaGetLastError());   // ← 在 dispatch 之后无条件调用
```

KV write 内核请求 **0 dynamic shared memory**，不可能因共享内存失败。
它捕获的是**前一个 attention kernel 失败留下的 sticky error**。

**这正是纪律里"不要用 `cudaGetLastError()` 当探测手段"的实例** ——
错误信息指向了错误的文件。

同一组测试里 `[16-2]` 报 `launch.h:36`、`[24-4]` 报 `write.cu:129`，
**同一根因，两个不同报错点**，因为前者先执行到失败的 launch。

## 4. 修复

```cpp
// instances.h
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
inline constexpr bool kInt8KvGroupedWidenFits = true;
#else
inline constexpr bool kInt8KvGroupedWidenFits = false;
#endif

static constexpr bool kWideKeys = G::GroupSize == 8 && kRowTiles >= 3 &&
                                  kInt8KvGroupedWidenFits;
```

**为什么编译期而非运行时**：`kArenaBytes` 喂模板参数，`kWideKeys` 决定 `Schedule` 类型，
必须在编译期确定。

**为什么 `__CUDA_ARCH__ >= 800`**：
- SM75 device pass：`__CUDA_ARCH__ = 750` → false，不用 wide
- SM75 host pass：`__CUDA_ARCH__` 未定义 → false，一致
- **两个 pass 都得到 false**，不会出现 host/device 不一致
- SM80+ device pass：≥800 → true，保留原优化

SM80+ 的 optin 上限是 163840+，`65536` 有余量；SM75 是 65536，零余量。

**这是唯一正确的分界**：不是"SM75 不好"，而是"这个 arena 尺寸在那个上限下没有余量"。

## 5. 顺手清偿一处基础设施债

`test_native_int8_value_decode_cuda.py` 用 `Path(native.__file__).parent` 找库，
但库在 `cuda/lib` —— 与 Q4-01 修过的是同一个债，**此处漏修**。

改用已有的 `native_lib_dir` fixture：
```
before: 1 failed（nvcc 链接失败）
after:  1 passed
```

## 6. 结果

| 项 | 修复前 | 修复后 |
|---|---|---|
| `test_native_int8_vector_kv_cuda.py` | **14 failed**, 23 passed | **37 passed** |
| 全套 runtime 测试 | — | **1180 passed, 26 skipped, 0 failed** |
| 新增 Xid | — | **0**（基线 931 条历史）|

## 7. 遗留

| 项 | 说明 |
|---|---|
| wide-key 在 SM80+ 的真实收益 | 未测（本机无 SM80）|
| `write.cu:129` 的错误归属 | 建议改为在 dispatch **前**清 `cudaGetLastError()`，让报错指向真实失败点（未做，超出本任务）|
| `kArenaBytes` 的 4× 倍数 | `4 * KeyTile * 256` 的来源未追（可能含 stage 双缓冲）|
| QSA-01 本体（sparse attention）| 仍未实现 |
| 融合 kernel | 仍未存在 |
