# 题目 4：LayerNormV3（problem F，Fixed v4 包）

> 环境基线：Ascend 910B（OpDef 中 `AddConfig("ascend910b")`），CANN 9.1.0。
> 背景数据：本题在判题平台的通过率是十道题中最低的（66%）——大量提交死在构建（opbuild）与边界语义上，而非性能。本文的 Fixed v4 包已在 **CPU/host 侧验证**（合并后 host 文件在判题式 staging 条件下可干净预处理、三段与 v3 逐字节一致；v2 阶段 CPU 参考校验 19/19），但 **v4 未经判题验证、未在 910B 上构建或计时**，其合并方案本身带有一个明确的未决风险（见第 6 节）。

## 1. 算子定义与数学语义

LayerNormV3 对输入 `x` 从 `begin_norm_axis` 起的尾部维度做层归一化，并用从 `begin_params_axis` 起的参数 `gamma`/`beta` 做仿射变换。

- 输入：`x`（REQUIRED），`gamma`（REQUIRED），`beta`（REQUIRED）。dtype 组合共 5 组：x 为 FLOAT 时 gamma/beta 为 FLOAT；x 为 FLOAT16 时 gamma/beta 可为 FLOAT 或 FLOAT16（两组）；x 为 BF16 时 gamma/beta 可为 FLOAT 或 BF16（两组）。
- 输出：`y`（REQUIRED，与 x 同形同 dtype）；`mean`、`rstd`（OPTIONAL，dtype 与 gamma/beta 一致）。
- 属性：`begin_norm_axis`（Int，默认 0，支持负数，按 rank 归一化）；`begin_params_axis`（Int，默认 0，支持负数）；`epsilon`（Float，默认 1e-5）。
- 设归一化维度集合的大小为 $R$（x 在 `begin_norm_axis` 之后所有维度的乘积），逐行（共 $N$ 行，为 axis 之前维度的乘积）：

$$\mu = \frac{1}{R}\sum_{j=1}^{R} x_j, \qquad \sigma^2 = \frac{1}{R}\sum_{j=1}^{R}(x_j - \mu)^2 \quad(\text{有偏方差})$$

$$\text{rstd} = \frac{1}{\sqrt{\sigma^2 + \epsilon}}, \qquad y_j = (x_j - \mu)\cdot \text{rstd} \cdot \gamma_{p(j)} + \beta_{p(j)}$$

- `mean`/`rstd` 的 shape：`begin_norm_axis` 之前的维度与 x 相同，之后的维度全部置 1。
- 参数索引：参数大小 $P$ 为 x 在 `begin_params_axis` 之后维度的乘积；当 $P < R$ 时参数沿归一化范围**周期重复**（内核以 `(base + pos) % paramSize` 取参）；$P = 1$ 时 gamma/beta 为标量。

## 2. 参考实现与边界情况

- 参考语义即标准 LayerNorm（如 PyTorch `F.layer_norm` 在尾部维度上的等价形式），但有几处必须与内置实现对齐的细节：
  - **低精度辅助输出的舍入（roundAux）**：当 mean/rstd 输出存在、参数非 float 且 x 非 float 时，mean 与 rstd 要先按 x 的低精度类型舍入一轮（float → half/bf16（bf16 用 CAST_RINT）→ float）再输出——这是内置实现的"纯低精度辅助值"语义，漏掉它会在 fp16/bf16 + float 参数的组合上逐位对不上。
  - **epsilon = 0 必须保留**：tiling 对 epsilon 的处理是 `eps >= 0 ? eps : 1e-5`，即显式 0 与 +Inf 都原样保留，只有负值才回退默认。擅自把 0 改成 1e-5 会改变结果。
  - **未知 rank**：x 为未知 rank（单维 {-2} 表示）时，三个输出全部置为未知 rank。infershape 中此逻辑必须写成局部操作——独立编译的 codegen DSO 不链接 libops_base，不能调用 `Ops::Base::IsUnknownRank/SetUnknownRank` 这类 out-of-line 助手。
  - **均值精修（CorrectMean）**：当 $\mu^2 > 65536\cdot(\sigma^2+\epsilon)$（均值远大于方差、病态条件）时，fp32 求和的均值误差会被放大，内核会用中心化偏差重算一轮均值与方差。这是与参考实现对齐的精度策略，不是冗余。
  - **二进制缩放统计**：tiling 预先算好 `statScale = 1/2^k`（$2^k$ 为不小于 R 的最小 2 的幂）与 `statCorrection = 2^k / R`，内核以缩放后的和乘 correction 得到均值/方差——二进制缩放对正规输入精确，并减少在 fp16/bf16 中点均值附近反复做 1/R 的舍入误差（注释注明为官方 TwoPassPerf 策略）。
  - **rstd 的计算方式**：内核用 `exp(-0.5 * ln(var + eps))` 而非直接开方求逆，改动它会引入逐位差异。

## 3. 实现结构

### 3.1 Host（Fixed v4：三合一单文件）

`code/op_host/layer_norm_v3_host.cpp` 把原 def / infershape / tiling 三个源文件**逐字合并**为一个翻译单元（三个注册均为静态初始化，分别位于 ops / Ops::Nn + ops / optiling 命名空间，无名字冲突），两个 CMakeLists 改为指向该单文件。合并的来由与风险见第 6 节。

- **InferShape**：y 与 x 同形；mean/rstd 按 `begin_norm_axis` 生成（axis 前同 x、axis 起置 1）；`begin_norm_axis` 合法性用 `IsDimValid`（范围 [-rank, rank)）校验。
- **Tiling**：先做完整的一致性校验（gamma 与 beta 同形、y 与 x 同形、参数 shape 须等于 x 从 `begin_params_axis` 起的尾部、mean/rstd 须同形且 dtype 等于参数 dtype、乘积溢出检查），再算出行数 $N$、归约长 $R$、参数大小 $P$，按核数切分行（`blockRows = rows / usedCores`，`tailRows = rows % usedCores`，`usedCores = min(cores, rows)`）。
- **计划选择**：先试 resident——$R \le$ `MAX_TILE`（8192）且 UB 预算（`SetPlan` 给出精确的 InitBuffer 总和 `ubBytes`，另留 `RESERVE = 2048`）装得下；不行则从 tile=8192 起以 64 为步长向下试 streaming 计划；都装不下则 tiling 失败。resident 选中后再逐个试探放大 `rowBatch`（上限见 5.2），第一个装不下的即停。
- **Tiling ABI**：`LayerNormV3TilingData` 共 192 B（24 个 8 B 槽位，`static_assert(sizeof == 192)` 锁定），含 22 个 int64 字段（totalRows、reduceSize、paramSize、tileLen、tileNum、blockRows、tailRows、usedCores、typeSize、paramTypeSize、isBf16、paramIsFloat、hasAux、auxGroup、rowBatch、rowPitch、paramCapacity、cacheParams、resident、reduceTmpBytes、auxStrideBytes、ubBytes）与 4 个 float 字段（epsilon、epsilonPad、statScale、statCorrection）。host/kernel/数据必须同版部署。

### 3.2 Tiling key

`ASCENDC_TPL` 模板参数 schMode 只有两位一值：

- **key 0（schMode 0）：16 位类型**——FP16 与 BF16 共用此 key，入口模板实例化为 half，`Process` 内先按 tiling 的 `isBf16` 分派：isBf16=1 走 `LayerNormKernel<bfloat16_t>`，否则走 `LayerNormKernel<half>`。**绝不能把 BF16 当 FP16 重解释，也不能建两个 TPipe**（入口注释明示）。
- **key 1（schMode 1）：FP32**。

### 3.3 内核数据流

- 缓冲：xQueue / yQueue 各以 `InitBuffer(..., 2, ...)` 做**双缓冲**（深度参数为 1 的 TQue + 2 个物理槽）；paramQueue 单槽；非 float 类型另有 xFloatBuf 做 fp32 转换；workBuf 切分为 acc / dev（中心化偏差）/ g（gamma）/ b（beta）/ tmp / svc（归约与标量暂存）等视图；auxBuf + auxQueue 负责 mean/rstd 的成组写出。
- **Resident 路径**（`rowBatch` 行一次 DMA 入 UB）：整批载入 → 逐行 `RowStats`（在 UB 内用缩放和算 mean、中心化、平方和算 var、必要时精修、算 rstd）→ `NormalizeResident` 直接复用已中心化的 `dev_` 做仿射 → 整批一次写出。参数若 `cacheParams`（一个完整周期装得下，P ≤ R 且 P ≤ tileLen）只加载一次；P=1 时 gamma/beta 取为标量缓存。
- **Streaming 路径**（大 R）：逐行处理，每行对 x 做多趟 GM 读取——`Statistics` 第一趟算 mean、第二趟算 var（病态时再加精修两趟）、`NormalizeStream` 再载一趟做归一化；每趟内部以双缓冲队列逐 tile 预取。
- **参数分段（split_）**：当 $P < R$、$P \ne 1$ 且 $P \bmod (32/\text{sizeof}(T)) \ne 0$ 时，周期边界不对齐，归一化按参数周期分段，短段经 `PartialX` 重新暂存到对齐地址再算（注释明示：绝不能在未对齐的 `dev_[6]`/`dev_[12]` 视图上发向量指令，也不能 cast 到未对齐的输出 UB 切片）。
- **辅助输出**：mean/rstd 先在 UB 内按 `auxGroup = 32` 行攒组（标量 `SetValue`），满组或收尾时经 auxQueue 一次写出两列。

## 4. 性能瓶颈分析

1. **逐行标量统计同步（resident 路径，小行/多行点的主要成本）**：`Sum()` 每次归约后都要 `Scalar()` 取值，即一对 V_S + S_V 硬同步；`RowStats` 每行至少两次（mean、var），rstd 的 `Rstd()` 再来一次，外加 roundAux 的往返 cast 与同步。行数多、R 小时，内核时间被"归约→同步→取标量"的串行节拍主导，DMA 与向量计算都喂不满。
2. **Streaming 路径的多趟 GM 重读**：大 R 行每行至少读 x 两趟（统计两趟）+ 写前再读一趟（归一化），病态行再加两趟。带宽被同一数据反复占用。
3. **参数重复加载**：`cacheParams` 不成立时（P > tileLen 等），`Affine` 对每个分段都 `LoadParams` 一次，段数随 R/P 增长。
4. **aux 写出的标量攒组**：mean/rstd 用标量 SetValue 逐个写入组缓冲，32 行一组虽摊薄了 DMA 次数，但标量写本身在关键路径上。
5. **构建层面的"零性能"瓶颈**：本题 66% 的最低通过率说明，多数失败发生在跑起来之前（opbuild 失败、UT 期望过期、边界语义不符）。对本包而言，先保证判题构建与语义正确，收益大于任何内核微调。

## 5. 专业优化方法

### 5.1 先修构建：opbuild 与 staging 约束（已在 v4 处理，判题未验证）

- 原始缺陷：`layer_norm_v3_infershape.cpp` include 了工程本地头 `op_util.h`；而 `npu_op_code_gen` 在 opbuild 阶段把 def/infershape/tiling **各自独立 staging 编译、只有 CANN 的 include 路径**，工程本地头不可见，于是 `fatal error: op_util.h: No such file or directory`，在运行之前就被判失败。
- 通则（对所有题目适用）：host 三件套中被独立编译的文件**不得 include 工程本地头**；需要的助手函数要么内联进该文件本身（v3 路线：把 `IsDimValid`、`GenInvalidDimMsg` 及依赖内联进 infershape.cpp 并删掉 `op_util.h`），要么合并为单一翻译单元（v4 路线）。
- v4 的合并假设是"codegen 逐个编译所列源文件、三种注册是同一 TU 内的静态初始化即可"。**风险**：若 codegen 按 `*_def` / `*_infershape` / `*_tiling` 文件名分派，v4 会在另一个阶段失败——届时回退到保持三文件形态的 v3（仅内联助手）并附新日志再改。在判题返回结果之前，v4 的构建正确性只能算 host 侧预演通过（合并文件在"仅 CANN include + 独立 staging"条件下预处理干净、三段与 v3 逐字节一致）。

### 5.2 resident rowBatch 上限 32 → 128（已在 v2 起包含）

- 改动：resident 计划放大 `rowBatch` 的上限由 32 抬到 128（split_ 情形仍强制 1；实际上限为 `min(128, blockRows + (tailRows != 0))`），放大过程仍逐档过 `Fits()` 的精确 UB 预算，装不下即停，小情形（每核行数 ≤ 32）行为不变。
- 收益机理：多行情形下每条 DMA 携带的行数最多 4 倍，摊薄每行的 DMA 建立开销。
- 状态：CPU 侧验证通过；**未在 910B 实测**，每行 DMA 开销的实际占比需 msprof 确认。

### 5.3 后续方向（未实现，按风险排序）

- **批量化行统计、减少标量同步**：resident 批内多行时，把逐行 `ReduceSum + Scalar()` 改为对整批做一次二维归约（如逐行归约到一行向量后只同步一次取回整批 mean/var），把每行 2–3 对 V_S/S_V 同步摊薄为每批一轮。风险：归约布局与 `statScale/statCorrection` 的缩放语义要保持一致，且 roundAux 与 CorrectMean 都是逐行判定，需要逐行数据在向量里可得——可做，但要逐 dtype 与内置结果逐位比对后再上。
- **Streaming 路径合并统计趟**：用"缩放和 + 平方和"一趟同时得到 mean 与 var（`statScale` 的二进制缩放已为数值稳定性打底），把每行 GM 读取从 2–3 趟降到统计 1 趟 + 归一化 1 趟。风险最高：两趟中心化正是当前实现与参考对齐的精度手段，`CorrectMean` 的存在说明病态行真实存在；合并后必须对大均值小方差的构造用例逐位验证，否则宁可不合并，只对非病态行走快路径、病态行回退两趟（判定本身需要先有 mean/var，又回到两趟——可行的折中是先一趟求和/平方和得到初值，仅当触发 CorrectMean 条件时才重读重算）。
- **auxGroup 与 rowBatch 对齐**：aux 攒组大小（32）与 resident 批量（可达 128）不一致时，FlushAux 会在批中间打断流水；把 auxGroup 设为 rowBatch 的约数或相等，减少批内冲刷次数。低风险，但收益需实测。
- **参数缓存覆盖面**：`cacheParams` 要求一个完整参数周期装入 `paramCapacity`（≤ tileLen）。对 P 略大于 tileLen 的形状，可评估把 paramCapacity 与 tileLen 解耦（参数缓冲单独按 UB 余量放大），让更多形状只加载一次参数；改动牵动 `SetPlan` 的 UB 精确核算，必须同步更新 `ubBytes` 公式并复核 `Fits()`。

### 5.4 明确不要做的事

- 不要为了"简化"把 BF16 并入 FP16 处理或反之：两者共用 key 0 靠 `isBf16` 在建 TPipe 之前分派，错位即全错。
- 不要动 rstd 的 `exp(-0.5·ln(·))` 写法、不要去掉 CorrectMean 精修、不要去掉 roundAux 舍入——三者都是与内置实现逐位对齐的语义，不是性能赘肉。
- 不要在未对齐的 UB 视图上发向量指令（见 split_ 的 `PartialX` 注释）。

## 6. 常见坑与 UT 陷阱

- **opbuild staging 是本题头号坑**：任何"本地能编、判题 opbuild 失败"先查 host 文件是否 include 了工程本地头、是否调用了独立 DSO 不链接的库函数（如 libops_base 的 out-of-line 助手）。在本地复现的方法：把单个 host 源文件拷到空目录、只带 CANN include 路径做预处理，能过才算数。
- **v4 合并方案的未决风险**：见 5.1。若判题在 codegen 阶段以文件名分派而失败，不要在 v4 上继续打补丁——回退 v3 形态（内联助手、保留三文件）并把新日志作为依据。
- **host UT 期望必须按 192 B ABI 重算**：旧包的 host UT 期望字符串是按旧 tiling 布局写的占位值；v2 已按 24 槽（192 B）ABI 与 **BF16 → key 0** 重算期望。沿用旧期望会出现"tiling 全错"的假失败。
- **kernel UT 的 tiling fixture 必须填满**：结构体 26 个字段，未初始化字段会以垃圾值进入内核（如 rowBatch、paramCapacity、statScale/statCorrection），表现为莫名其妙的错数或挂死，而不是编译错误——v2 已把 fixture 字段补齐。改动 tiling 结构后必须同步复核 fixture。
- **负轴与默认值**：OpDef 中两个 axis 默认都是 0（不是"最后一维"之类的 rank 相关默认）；tiling 按"与未改动的 OpDef 默认一致"读取属性，不要按 rank-1 之类的假设改默认值。
- **严格 C++11 的窄化转换**：`SetTilingKey` 的真实 SDK 宏构成 `initializer_list<uint64_t>`，把 int 类型的运行时三元表达式传进去在严格 C++11 下是窄化错误——tiling 里先显式转成 `uint64_t` 再传（代码中已有此处理，改动时勿回退）。
- **mean/rstd 必须成对出现**：tiling 校验 `(mean == nullptr) != (rstd == nullptr)` 直接失败；UT 造例时只给一个辅助输出是非法输入，不是边界情形。

## 7. 910B 验证清单（CANN 9.1.0）

```bash
source <CANN 9.1.0>/set_env.sh
bash build.sh -j4           # 第一步先看 opbuild 是否过——这是本题的主要风险
bash build.sh -j4 -u        # host UT（192 B ABI 期望、BF16 key 0）+ kernel UT（fixture 字段齐全）
bash build.sh -j4 -e        # device 0，跑包内 samples/gen 各用例
```

- 构建顺序上，先单独确认 opbuild/codegen 阶段无报错再往下走；若失败，保存完整日志，并按日志判断是走 v4 合并路线修还是回退 v3 内联路线。
- 语义验收点（逐一核对，不要只看总 pass）：fp16 与 bf16 各自的 key 0 分派是否正确（isBf16）；带 mean/rstd 输出时低精度舍入是否与内置一致；`begin_params_axis` ≠ `begin_norm_axis` 的用例；P=1 标量参数；P<R 周期参数且 P 不对齐（split_）的用例；epsilon=0 的用例；未知 rank 输入。
- 性能验收（在语义全过之后）：按形状家族分开计时——小 R 多行（resident，看 rowBatch 128 的实际收益）、大 R（streaming）、带 aux 与不带 aux；每点 ≥20 次取中位数；msprof 重点看标量流水占比（验证 5.3 第一条的必要性）与 MTE2 占比（验证 streaming 多趟重读的占比）。
- 回传材料：opbuild 日志（若失败）、`-u`/`-e` 结果、每点时延与该点所走路径（resident/streaming）、以及判题平台的逐点时间（若已提交）——本题尚无任何 TBest 数据在案，第一次设备运行即建立基线。
