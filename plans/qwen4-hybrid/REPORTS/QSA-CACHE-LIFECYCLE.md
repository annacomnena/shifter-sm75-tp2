# QSA Indexer Cache Lifecycle — 收敛审计

状态：**PARTIAL**

本报告只记录当前 checkout 的 host 侧构建、planner 几何和 CPU 回归结果。QSA
production 仍未完成。Indexer cache 的 planner 描述已经独立出来，但 prefix snapshot、
history binding、scheduler position scale、COW、release 和 slot restore 尚未在生产
路径接通。

## 1. Host 构建实测

在仓库根目录执行：

```bash
cmake --build build-sm75/cuda -j2
```

命令退出 0。最后一次增量构建重新编译了以下对象：

```text
models/CMakeFiles/shifter_native_model_execution.dir/
  __/__/shifter/qwen3_5/native/planning.cpp.o
models/CMakeFiles/shifter_native_model_execution.dir/
  __/__/shifter/qwen3_5/native/state/decoder_state.cpp.o
```

随后重新链接 `models/libshifter_native_model_execution.a`，并完成
`shifter_native_model_execution` target。构建没有 GPU 执行、数值对拍、memcheck 或
生产 session run。

测试 probe 使用上述根构建树中新生成的 archive 和 object，而不是
`components/shifter-runtime/build-sm75` 下的旧 archive。Host probe 直接调用
`plan_decoder_state()`，只读取 planner 输出。链接时使用
`-Wl,--exclude-libs,ALL -Wl,-Bsymbolic-functions`，避免 test extension 与
`_cuda.so` 之间的符号插值。

## 2. CPU 回归实测

执行：

```bash
python -m pytest -q \
  components/shifter-runtime/tests/test_indexer_cache_lifecycle.py \
  components/shifter-runtime/tests/test_indexer_kv.py \
  components/shifter-runtime/tests/test_indexer_state_layout.py
```

结果：**33 passed in 18.51s**。其中
`test_indexer_cache_lifecycle.py` 为 **3 passed**，覆盖下面三项 planner 行为。
主审独立重跑该文件的结果为 **3 passed in 9.02s**。

这不是 end-to-end lifecycle 测试。当前 checkout 的 CMake 明确只保留 mathematical
resources 和 sizing support，没有可执行的 native session、request program 或
ContextDirectory lifecycle 入口，因此不能在本 checkout 构造真实的 checkpoint、
prefix restore 或 slot migration 测试。

## 3. Host 已验证的 planner 几何

测试 fixture 使用 512 source token capacity、10 个 indexer layer 和压缩比 4。

| 检查 | 实测或断言 |
|---|---|
| Text cache 类型 | 每层 K/V 两个 plane，共 20 个 plane |
| Indexer cache 类型 | 每层仅一个 BF16 key plane，共 10 个 plane |
| 页地址单位 | `kPagedKVPageSize == 64` |
| Indexer source scale | `source_tokens_per_position == 4` |
| Indexer context | `ceil(512 / 4) == 128` compressed groups |
| Indexer logical pages | `ceil(128 / 64) == 2` |
| 与 text 对比 | text 的 logical page capacity 大于 indexer |
| Dense compatibility | indexer layer 和压缩比为 0 时，text 仍是 20 个 plane，indexer plane 与 position 均为 0 |

Indexer plane 的 probe 同时检查了 BF16 dtype、128 维 key 和单 key head。对应实现把
indexer page geometry 与通用 K/V layout 分开，不再为 indexer 规划无用 V plane。

## 4. 已加入的 planning metadata

当前修改增加了以下描述层信息：

- `PagedKeyCacheLayout::source_tokens_per_position` 记录 indexer 压缩比。
- `KvPoolPositionUnit` 区分 `Token` 与 `CompressedGroup`。
- `KvPoolDescriptor::source_tokens_per_unit` 记录每个语义 position 覆盖的 source token 数。
- `kIndexerKvPool` 使用独立 pool ID 2。
- `ResourceLayout::context_records()` 将 indexer page record 加入 resource geometry。
- `ContextDirectorySpec` 为 indexer 使用独立 pool record 和 page capacity。
- `SessionPlan::kv_pools` 为 indexer 生成 `indexer`、`CompressedGroup`、scale 4 的 descriptor。

`plan_decoder_state()` 的 indexer geometry 已由上述 host probe 验证。`SessionPlan`
descriptor 和 `ContextDirectorySpec` 的新增分支经过 host 编译，但没有运行测试证明
descriptor 已到达 scheduler 或由 `ContextDirectory` 消费。

## 5. Prefix lookup 修正

`CheckpointState` 原来按 vector 长度和位置推断 backend prefix。增加独立 indexer
pool 后，这种推断会把 pool 的选择绑定到 prefix 数量。

当前实现改为按 pool ID 查找：

| 用途 | Pool |
|---|---|
| text prefix | `kTextKvPool` |
| backend prefix | `kBackendKvPool` |
| indexer prefix | `kIndexerKvPool` |

`ContextSnapshot::prefix_for_pool()` 直接使用 `find_if` 返回 pointer。没有增加
中间 optional index API。该修正经过 host 编译，但当前 checkout 没有可执行的
checkpoint lifecycle，因此未运行 snapshot restore 测试。

## 6. 未生产接通的边界

以下路径仍为 **PARTIAL**，不能按完成处理：

- Indexer history 尚未进入真实 request 的 prefix binding。
- `KvPoolDescriptor` 的 `position_unit` 和 `source_tokens_per_unit` 尚无 scheduler
  consumer。当前搜索到的引用只有 descriptor 定义和 `SessionPlan` 构造。
- Snapshot prefix capture 尚未保证包含 pool 2 的 indexer history。
- COW、page release 和 slot restore 尚未覆盖 indexer pool。
- `KVHistoryView` 仍只携带 text 与 backend history，没有 indexer membership。
- `ContextSnapshot::restore_requirements()` 仍按既有 per-position paging 单位计算，
  没有读取 `source_tokens_per_unit` 来描述 indexer source-token scale。
- 当前 CMake 没有包含 native session 和 request program 的 executable
  implementation，不能证明 checkpoint/prefix/COW/release 的运行时行为。

因此，本次收敛只能确认 planner 的 keys-only geometry、压缩 position scale 和旧 dense
兼容路径。Indexer prefix 到 runtime 的端到端生命周期仍未接通。

## 7. 仓库检查

最终执行：

```bash
git diff --check
```

结果无输出，退出 0。工作树中的 MoE oracle/report/reference 修改属于另一项任务，
本报告和 QSA cache 修改没有触碰这些文件。
