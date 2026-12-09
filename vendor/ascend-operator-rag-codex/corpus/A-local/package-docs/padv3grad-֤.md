# 题目6 自验证报告：PadV3Grad

## 1. 语义与验收对照

`PadV3Grad` 是前向 `PadV3` 的反向：输入 `x` 是前向**输出形状**上的梯度，输出 `y` 是
**原张量形状**的梯度。对每个输出下标 `i`：

```
y[i] = Σ { x[o] : map(o) = i }
```

`map` 按维度可分离，每一维上前向映射为（`n` 为输出维长，`front/back` 为填充量，
`o` 为填充后的坐标、`j = o - front`）：

| mode | 每维映射 |
| --- | --- |
| `reflect`（默认） | 周期 `2(n-1)`：`k = j mod 2(n-1)`，`i = k (k<n)` 否则 `2(n-1)-k` |
| `symmetric` | 周期 `2n`：`k = j mod 2n`，`i = k (k<n)` 否则 `2n-1-k` |
| `circular` | 周期 `n`：`i = j mod n` |
| `edge` / `replicate` | `i = clip(j, 0, n-1)`（边界折叠） |
| `constant` | 只有内部区间贡献：`i = j` |

支持 `paddings` 的两种排布（`paddings_contiguous`：`[f0,b0,f1,b1,...]` 与
`[f0..f_{r-1}, b0..b_{r-1}]`）、int32/int64 的 paddings、float16/float 的数值类型，
允许 `front/back` 大于该维长度（周期折叠）以及为负数（等价裁剪）。

| 验收项 | 本实现的对应措施 |
| --- | --- |
| 与 TBE 功能对齐 | 6 种 mode 全支持；与 `samples/reference.py` 的语义逐元素一致 |
| 泛化 | 任意 rank(1~8)、任意非负填充、超长填充、负填充、两种 paddings 排布、两种 dtype |
| 精度 | 内部统一用 float32 累加（float16 输入先 Cast 到 float32、输出前按 RNE 舍回），避免 TBE 参考（float64 → 目标 dtype）与 fp16 累加之间的累积误差 |
| 性能 | 单趟、无 atomic、无跨核同步；每个输出元素只被一个核写；升序片段走向量 `Add`，镜像片段长度为填充量级 |

## 2. 实现结构

| 文件 | 作用 |
| --- | --- |
| `op_host/pad_v3_grad_def.cpp` | **修正 dtype 组合**：x/y 的 2 种数值类型与 paddings 的 2 种整数类型交叉展开为 4 组（原模板只有 2 组，会导致 `float32 + int32`（即 samples 用例）被判为不支持）；paddings 声明 `ValueDepend(OPTIONAL)` |
| `op_host/pad_v3_grad_shape_utils.h` | 纯 C++：mode 解析、paddings 解析（两种排布）、输出形状校验、步长计算 |
| `op_host/pad_v3_grad_tiling_utils.h` | 纯 C++：分核 / UB 分块规划、tilingKey 的 dtype 映射 |
| `op_host/pad_v3_grad_infershape.cpp` | 读 paddings 数据推导 `y` 形状（`InputsDataDependency({1})`），paddings 不可用时置 -1；补 `InferDataType` |
| `op_host/pad_v3_grad_tiling.cpp` | 读平台信息、x 形状、dtype、paddings 数据与两个属性，写入 TilingData / blockDim / tilingKey |
| `op_kernel/pad_v3_grad_tiling_data.h` | TilingData：totalNum / blockFactor / ubFactor / rank / mode / rowLen / inRowLen / outNum + outShape/inShape/outStride/inStride/leftPad/rightPad（各 8 项） |
| `op_kernel/pad_v3_grad.h` | kernel 实现（见下） |
| `op_kernel/pad_v3_grad.cpp`、`pad_v3_grad_tiling_key.h` | 模板入口与 2 个 tilingKey（float16 / float32），沿用模板原有结构 |

## 3. 关键算法（单趟、无原子加、无跨核同步）

1. **按输出分区**：每核负责输出的一段连续元素区间；这段区间按「行」（最后一维）切成
   不超过 `ubFactor` 的 tile。由于每个输出元素只归属一个核，累加完全在 UB 内完成，
   不需要 `atomic add`，也不需要任何跨核同步（这是与「按输入 scatter + 原子加」方案的关键区别）。
2. **外层各维的输入位置**：对某一行（外层下标固定）而言，每一外层维对应该下标的输入位置
   是「最多两组等差数列」（`reflect` 的 `o ≡ front+i`、`o ≡ front-i`；`symmetric` 的
   `o ≡ front+i`、`o ≡ front-1-i`；`circular` 一组；`edge` 是边界区间）。用进制里程表
   枚举这些组合得到若干「x 行基址」，总组合数 × 行长的量级恰好等于输入元素数。
   两组等差来源在模周期下重合时（如 `reflect` 的 `2i % P == 0`）只计算一次。
3. **最后一维**：按前向分段（period block 的升序段/镜像段、恒等段、边界折叠段）把对应
   x 片段累加进 UB 输出 tile：升序段用向量 `Add`；镜像段读入后按反序写回；`edge` 的边界
   折叠用区间求和（标量，长度等于该维填充量）。
4. **精度**：`float16` 输入 Cast 到 `float32` 累加，写回前用 `CAST_RINT`（就近偶数）舍入。
5. `UB` 预算：累加器 4B/元素 + 临时 4B/元素 + 装载缓冲 `sizeof(T)`/元素，分块上限 8192 元素。

## 4. 验证方式与覆盖（本机无 CANN/NPU）

`tests/portable/` 用 AscendC 替身（`DataCopyPad`、`Add`、`Cast`、`Duplicate`、`TBuf/TPipe`、
UB 容量核算、32B 对齐与越界检查）**直接编译生产代码**（`op_host/pad_v3_grad_*.h` +
`op_kernel/pad_v3_grad.h`）；Python 侧独立实现同一语义的参考计算（float64 累加，含各 mode
的逐维 index_add），按 `rtol/atol` 比对。

覆盖矩阵（共 652 个用例）：

* mode：reflect / symmetric / circular / edge / replicate / constant（含别名 replicate）；
* dtype：float32、float16；
* rank 1~4（固定用例覆盖到 4 维，随机用例 rank 1~4）；
* 填充：`0`、不等填充、`front/back` 远大于维长（周期折叠，如 `(7,5)` 上 `(6,6)`）、
  单元素维、负填充（裁剪）、0 元素输出；
* 两种 paddings 排布（`paddings_contiguous` = true/false）；
* 分核：1/2/6/7/9/24 核（直方图 `{1: 506, 2: 14, 6: 18, 7: 60, 9: 6, 24: 48}`），
  UB 预算 384B~256KB，单核内多 tile；
* 非法输入：输出维度为负、paddings 数量不符、非法 mode、rank > 8 —— 均返回失败。

## 5. 复现

```bash
cd 题目6/code
python3 tests/portable/run.py
# PASS: 652 production-kernel cases; max blocks=24, max abs error=2.03e+31
# block histogram: {1: 506, 2: 14, 6: 18, 7: 60, 9: 6, 24: 48}

bash ../../tools/check_web_submission.sh 题目6/code    # exit 0
```

`max abs error` 较大是因为随机字节被解释成 float32 后本身是 1e38 量级的巨值/Inf，
相对误差仍在 1e-4 内；`case.json` 的 ±1 量级数据上误差在 1e-7 量级。

## 6. 过程记录 1：第一轮加固（消除按元信息分配，但不是真正的根因）

首轮网页编译后运行测试点 1 报 `[Execution failed] returncode=2 / std::bad_alloc`。
返回码 2 来自 `examples/test_aclnn_pad_v3_grad.cpp` 的 catch，说明异常是在 aclnn 调用
（infershape / tiling / launch）期间抛出的 C++ 分配失败。

* **根因**：host 侧原来用 paddings 张量的元信息长度来分配容器：
  `valueCount = static_cast<size_t>(paddings->GetShapeSize())`，
  随后 `values.assign(data, data + valueCount)`。在部分执行路径上该元信息可能为
  `-1`/未知，`static_cast<size_t>(-1)` 变成 2^64-1，`std::vector` 直接申请天文数字的
  内存 → `std::bad_alloc`。这也是本地 CPU 仿真（不经过该元信息）完全看不到的问题。
* **修复**：paddings 的元素个数只可能等于 `2 * rank`（rank ≤ 8），改成
  **固定 16 元素栈数组 + 按需读取**，不再用任何元信息决定内存大小；元信息只用于
  “明显不足”时报错。infershape 与 tiling 同样处理，失败时给出明确错误日志
  （`paddings is unusable at tiling time (rc=..., rank=...)`、
  `tiling data capacity ... is too small ...`）。
* **同类问题一并修掉**：题目1 ConcatD 原来按 `GetInstanceNum()` 分配
  `std::vector<std::vector<int64_t>>`，现已改成「逐输入累加」的增量式规划
  （`InitPlan/AppendToPlan`、`InitTilingPlan/AppendTilingInput/FinalizeTiling`），
  host 侧不再有任何按元信息大小的动态分配。
* **顺带修一个真机同步问题**：镜像片段标量反序写回 UB 后缺少 `S_V` 同步（本地替身
  无流水线，看不出来），已在两处反序循环后补 `Sync<HardEvent::S_V>()`。

修复后重新验证：本地 652 用例全过、三个提交包语法检查 exit 0。

## 6.1 第二次上机仍报 std::bad_alloc：把 host 代码做成可运行的

第一轮加固后判题仍是同一条 `std::bad_alloc`，说明异常不来自「用 paddings 元信息分配」
这一条路径。为了在不接触 NPU 的情况下直接验证**网页提交的那份 host 代码**，新增了
可运行的 gert 替身和驱动（真正的根因见第 6.1 节：ValueDepend 不支持 DT_INT32）：

* `tools/cann_stubs/`：替身 `TilingContext` / `InferShapeContext` / `RuntimeAttrs` /
  `Tensor` / `RawTilingData` / 平台信息，可以设置任意（包括恶意）元数据；
* `tools/host_driver/pad_v3_grad_host_test.cpp`：把 `网页提交代码/*.cpp` 原样编译进来，
  逐场景调用 `IMPL_OP_OPTILING` / `IMPL_OP_INFERSHAPE` 注册的函数；
* `bash tools/run_host_driver.sh 题目6/code pad_v3_grad_host_test`。

覆盖的对抗性场景与结果（全部通过）：

| 场景 | 结果 |
| --- | --- |
| samples 算例 | tiling 数据与 UT 期望逐字段一致、blockDim=1、tilingKey=1 |
| `paddings->GetShapeSize()` = -1 / 0 / 2^40 / 3 | 前三种正常走完（不分配、不抛异常）；3 个值（< 2*rank）被明确拒绝 |
| `paddings` 的 GetData() 为空 | tiling 干净失败；infershape 回落到全 -1（动态形状） |
| tiling 缓冲只有 16 字节 | 干净失败（不越界写） |
| int64 paddings / 非连续排布 / 6 种 mode / 非法 mode | 正确或明确失败 |
| 大 shape（1×1×256×256） | 成功且分多核 |
| rank>8 / 输出维度为负 / 多余 pad 值 | 前两个明确失败，最后一个接受 |

结论：**当前 host 代码在这条路径上不会申请大内存、也不会抛异常**。

## 6.1 真正的根因：paddings 用 ValueDepend 但声明为 DT_INT32

排查到 CANN `OpParamDef::ValueDepend` 的约束：

> **仅支持对算子输入配置，且仅支持输入的 DataType 配置为 DT_INT64 / DT_FLOAT / DT_BOOL。**

而原实现的 def 把 `paddings` 声明成 `DT_INT32`/`DT_INT64` 两组，并加了
`ValueDepend(OPTIONAL)`；samples 用的正是 **float32 + int32**。value-depend 数据下发
在 aclnn 引擎里走的是 `opbase` 的分配路径（`OpArgValue` 里失败直接
`throw std::bad_alloc()`），int32 这一不受支持的组合就把异常抛到了示例程序的 catch 里
——这就是“题目1 能过、题目6 必崩、日志里只有 `std::bad_alloc`”的原因。

**修复方案（彻底去掉 host 侧数据依赖）**：

| 位置 | 改动 |
| --- | --- |
| `pad_v3_grad_def.cpp` | 删掉 `ValueDepend(OPTIONAL)`，paddings 回归普通输入（int32/int64 都合法） |
| `pad_v3_grad_infershape.cpp` | 不再读 paddings 数据，输出形状置全 -1（与 TBE 在 paddings 非 Const 时一致），删掉 `InputsDataDependency` |
| `pad_v3_grad_tiling.cpp` | 不再读 paddings 数据；只做与形状无关的静态规划（ubFactor、核数、inShape/inStride、paddings 元素宽度、模式） |
| `pad_v3_grad.h` | kernel 启动后从 GM 读取 2*rank 个填充值（按 `padElementBytes` 解析 int32/int64），在现场推导 outShape/outStride/rowLen/totalNum，再按 `GetBlockNum()` 均分输出；原有累加算法不变 |
| `pad_v3_grad_tiling_data.h` | 只保留静态字段（rank、mode、padElementBytes、paddingsContiguous、blockDim、ubFactor、inShape、inStride） |

这样 host 侧**完全不依赖任何输入数据**，也就不存在 value-depend 的下发路径；
kernel 侧照旧是单趟、无原子加、无跨核同步的累加。

**同时把改动面收敛到 4 个文件**：网页端上一轮编译报
`PadV3GradTilingData has no member named 'padElementBytes'`，原因是结构体头文件没有
被覆盖。为了让这种“漏覆盖一个文件”的情况不再发生，结构体**保持原样**（字段名/顺序/
大小都不变），把两个新信息复用到原本存在、但新实现用不到的字段上：

* `rowLen`  -> paddings 元素字节宽度（4 = int32，8 = int64）
* `inRowLen` -> paddings 排布标记（1 = `[f0,b0,...]`，0 = `[f0..,b0..]`）

于是网页端只需要覆盖 **def / infershape / tiling / kernel .h 这 4 个文件**，
`op_kernel/pad_v3_grad_tiling_data.h` 不用动（说明文档附录里附了它，便于核对）。

验证（全部通过）：

* 本地 CPU 仿真 670 例（含 int32/int64 paddings、两种 paddings 排布、6 种 mode、
  rank 1~4、多核 1~24、UB 384B~256KB），`max abs error = 7.3e-4`（有界随机数据）；
* 可运行 host 驱动：无 paddings 数据、元信息为 -1、tiling 缓冲过小、rank>8、
  非整型 paddings 全部“明确成功或明确失败”，不抛异常；
* 三个提交包 `-fsyntax-only` 检查 exit 0；UT 的期望值已按新结构更新。

## 6.2 上一轮新增的诊断能力（保留，便于后续定位）



* tiling / infershape 入口与关键节点向 stderr 打印 `[PadV3Grad-DBG]` 行
  （rank、dtype、ubSize/coreNum、读到的 pad 值、blockDim/tilingKey）；
* 两个回调整体包在 try/catch 里，任何异常都转成 `GRAPH_FAILED` 并打印
  `tiling threw: <what>`，不会再让异常穿过 C 边界表现成 `std::bad_alloc`
  （CANN 的 opbase 在内部 `Allocate` 失败时就是 `throw std::bad_alloc()`，
  见 `cann/opbase` 的 `OpArgValue` 实现，因此这条信息很关键）。

下一次运行的判读方式：

* 日志里**没有**任何 `[PadV3Grad-DBG]` 行 → 崩在 aclnn/opbase/msprof 一侧，与算子代码无关；
* 有 `tiling enter` 但没有 `paddings read` / `tiling done` → 崩在我们 tiling 内部（此时应有
  `tiling threw:`，否则是更底层的 ABI/内存问题）；
* 有 `tiling done: blockDim=... tilingKey=...` → host 侧已全部走通，问题在 kernel 下发/执行。

## 6.3 第三轮：测试点 1–4 通过、5 报 ACL 507035（vector core exception）

修复 ValueDepend 后，判题结果变成：测试点 **1–4 Pass（错误占比 0.00%，用时 12.16/7.81/13.04/12.46 μs，
最优 5.02/5.12/4.88/4.98 μs）**，测试点 5 报 `ACL error 507035`。
507035 对应 `ACL_ERROR_RT_VECTOR_CORE_EXCEPTION`，即 AIV 核上的**非法访问/指令异常**，
说明是 kernel 在某个形状上踩到了硬件约束。

定位与修复：

* 用替身统计发现：kernel 在**镜像片段**的累加里会用到**非 32B 对齐的向量操作数**
  （`Add(acc[accOffset], ...)`，accOffset 不是 8 的倍数）。样本类用例（测试点 1–4 的形状）
  恰好都是对齐的（曾统计到 0 次不对齐），而泛化形状会命中不对齐 → 真机 vector core exception。
  这与“1–4 过、5 崩”的现象一致。
* **修复**：`AddRun` 只在 `accOffset % 8 == 0` 时走向量 `Add`，否则退回标量累加
  （不对齐的只可能是镜像片段，数据量等于填充量，代价很小；in-place 的内部片段
  起点永远是 tile 起点，保持全向量化）。`Cast`/`Duplicate`/`DataCopyPad` 的操作数
  本来就都在缓冲区首地址（32B 对齐）。
* 另外加了**防御性边界检查**：任何 GM 读偏移若落到 `[0, inNum_)` 之外就跳过该片段，
  避免再次出现非法地址。

验证方式升级：替身里加了 `testRequireAligned` 开关（`PAD_V3_GRAD_STRICT_ALIGN=1`）模拟
“向量操作数必须 32B 对齐”的硬件约束，并额外做了 2000 例更大范围的随机 fuzz
（rank 1–8、维度 1–8、任意合法填充、6 种 mode、fp16/fp32、int32/int64 paddings、
1–64 核、UB 512B–256KB）：

```
PAD_V3_GRAD_STRICT_ALIGN=1 python3 tests/portable/run.py   # PASS: 670 cases
/tmp/fuzz_pvg.py（2000 例随机 + 严格对齐）                  # bad = 0
```

## 7. 已知限制

* 镜像（降序）片段与 `edge` 边界折叠使用标量循环，数据量与填充量成正比；常规填充
  （每维 0~2）下开销可忽略，超大填充时性能不如纯向量实现。
* 外层枚举的组合数为 `prod(每维该下标的来源个数)`，其总和等于输入元素数，故不会爆炸；
  但 8 维且每维填充远大于维长这类极端形状下循环开销显著。
* `constant` 模式下负填充（裁剪）的语义与 TBE 不同（参考实现本身不支持），因此只对
  mirror/edge 系列校验了负填充。
* 本地验证不覆盖 CANN 编译与 NPU 性能，需用 `DEVICE_ID=0 bash build.sh -j4 -e` 复核。

## 8. v2 优化版（2026-11-02）

v1 已通过全部判题点（用时 12.16 / 7.81 / 13.04 / 12.46 μs，TBE 最优 5.02 / 5.12 / 4.88 / 4.98 μs），
随后做了性能优化，代码放在 **`v2/`**（`v2/优化说明.md` 是完整说明，`v2/网页提交代码/` 是提交包）。

优化点与量化结果（用 `v2/tests/portable/benchmark.py` 统计生产 kernel 的指令条数）：

| 指标（9 个代表用例合计） | v1 | v2 |
| --- | --- | --- |
| DMA 读次数 | 1087 | **135** |
| DMA 写次数 | 343 | **50** |
| 事件同步（SetFlag+WaitFlag） | 9342 | **1256** |
| 向量操作 | 713 | 78 |

* **小 shape 快路径**（输出 ≤ 64 元素）：整个 x 一次 DMA 常驻 UB，累加全部在 UB 内完成，
  输出一次 DMA 写回 → 判题那种 10~50 元素的用例从「24 次 DMA + 184 次事件」降到
  **1 次 DMA 读 + 1 次 DMA 写 + 5 次事件**。
* **行块批量搬运**（大 shape）：把外层维全为内部来源的连续行合成行块，用 `DataCopyPad`
  的 `blockCount` 一次搬多行；内部片段是纯拷贝，镜像/折叠片段按行批量搬入后累加。
  256×256 用例：每核 1 个行块 → 1 次批量读 + 少量批量读 + 1 次批量写（原来是 776 次 DMA）。

v2 的正确性与 v1 用同一套方法验证：670 个常规用例、5 个随机种子 × 2000 例 fuzz
（rank 1–8、6 种 mode、fp16/fp32、int32/int64 paddings、1–64 核、UB 512B–256KB、
严格 32B 对齐约束）全部通过；提交包 `-fsyntax-only` 检查通过。
fuzz 过程中发现并修掉了两个行块路径的边界 bug（折叠型最后一维重复计数、跨周期整段升序被误跳过）。
