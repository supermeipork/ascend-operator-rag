# 题目 5：MultilabelMarginLoss（参考包 5_Multible_br，通过但慢）

> 环境基线：Ascend 910B，CANN 9.1.0。910B 上本算子走内置 `ops_legacy` 的 TIK 实现（`multilabel_margin_loss.py`，data_move_pad 路径），本参考包的语义与之逐位对齐。
> 目标参照：排行榜 TBest 前 5 点为 **4.13 / 4.06 / 4.42 / 4.41 / 4.83 µs**（来自排行榜截图，是本题的最好成绩参照，**不是本参考包的实测时延**；本包状态是"通过但慢"，且从未在本文档环境中计时）。
> 验证状态总览：语义部分由参考包的 `samples/reference.py` 给出，其两处与文档语义的差异均已**逐用例实测确认**（见第 2 节）；优化方向均为代码层面的分析，未做设备 A/B。

## 1. 算子定义与数学语义

MultilabelMarginLoss 是多标签分类的间隔损失。对每个样本（一行），它要求每个**正类**（出现在 target 中的类）的得分高于每个**负类**至少间隔 1，对违反间隔的正负类对子施加线性惩罚。

- 输入：`x`，形状 `[..., C]`（host 把除最后一维外的维度全部压平为行数 N，C 为类别数）；`target`，形状 `[..., K]`，int32（K 通常等于 C），元素为类下标，**-1 为 padding**。
- 属性：`reduction`（字符串）："none" / "mean" / "sum"（host 解析时也接受 "0"/"1"/"2"，空或缺省按 "mean"）。
- 输出 1：`y`，dtype 与 x 一致。reduction = none 时形状 [N]（每行一个损失）；mean / sum 时形状 **[1]**（单元素，见第 6 节的形状陷阱）。
- 输出 2：`is_target`，形状 [N, C]，**dtype 恒为 int32**（算子原型 output1 的 dtype 与 x 无关，内核中也是 int32 张量）。

先定义每行的类计数（这是本算子的语义核心，见第 2 节）：$\text{cnt}[l]$ 为类 $l$ 在该行 target 有效前缀中出现的**次数**。则每行损失为：

$$\text{loss}_i = \frac{1}{C} \sum_{j:\ \text{cnt}[j]=0}\ \sum_{l:\ \text{cnt}[l]>0} \text{cnt}[l] \cdot \max\big(0,\ 1 + x_j - x_l\big)$$

即：对每个负类 $j$ 与每个正类 $l$ 的有序对，若 $x_l < x_j + 1$ 则罚 $1 + x_j - x_l$，并按正类在 target 中出现的次数加权。reduction 再对各行损失取原样 / 均值 / 总和。

## 2. 参考实现与边界情况

参考实现为参考包的 `samples/reference.py`（NumPy），它记录了 910B 内置实现与 PyTorch/aclnn 文档语义的**两处实质差异，均已逐用例实测确认**——按文档语义实现必然错数：

1. **`is_target` 是出现次数，不是 0/1 掩码**。每行从前往后扫描 target，遇到**第一个 < 0 的值即停止该行**（-1 是 padding）；有效前缀内取值 $t$ 且 $0 \le t < C$ 的元素使 `is_target[i, t] += 1`。实测锚点：行 `[3,2,0,3,0,0]` → `[3,0,1,2,0,0]`；行 `[3,3,3,3,-1,...]` → 类 3 计数为 4。
2. **loss 也只扫同一前缀，且按次数加权**：上式中的 $\text{cnt}[l]$ 权重正来自于此；它与"把前缀逐个位置展开、每个位置贡献一份 $\max(0, 1 + x_j - x_l)$"严格等价（同一位置类的 x 值相同）。

其他边界：

- target 中 $\ge C$ 的值：不计数、不中断扫描（只有 < 0 才中断），在计数与求和中都被跳过。
- 某行没有任何有效 target（前缀为空或全是越界值）：该行 loss = 0，is_target 全 0。
- 浮点：内核一律用 **float32 中间量**（与 x 的 dtype 无关），最后才按输出 dtype 舍入（bf16/half 的标量写出走 SIMD Cast + CAST_RINT，与 NumPy 的 astype 就近舍入一致）。
- x 为 fp16/bf16 时，行数据先 Cast 到 fp32 再计算（CAST_NONE）。

## 3. 实现结构

### 3.1 Host tiling

- 形状处理：x 的形状 `[..., C]` 压平为 (N, C)；target 同理得 (N, K)。reduction 由属性字符串解析（大小写不敏感）。
- 切分：**按行切分**。reduction = none 时多核并行（`blockDim = min(coreNum, N)`）；**mean / sum 时 blockDim = 1 单核**——因为需要跨行归约，参考实现选择单核串行完成（这是结构性瓶颈，见第 4 节）。
- `rowsPerCore = CeilDiv(N, blockDim)`；workspace = 0。
- Tiling 结构体 `MultilabelMarginLossTilingData` 共 9 个 int64 字段：totalNum（N×C，**保留字段，内核不用**）、blockFactor（= rowsPerCore）、ubFactor（**保留字段**，host 填 ubSize/32，内核不用）、numRows、numClasses、targetCols、rowsPerCore、reduction、coreNum。

### 3.2 Tiling key

按 x 的 dtype 选：schMode 0 = fp16，1 = fp32，2 = bf16（`ASCENDC_TPL` 模板参数，内核按 T 实例化）。

### 3.3 内核数据流

- 每核负责连续的 rowsPerCore 行，按批处理：批行数 `batchRows` 由 **96 KiB UB 预算**决定（每行成本 = alignC×sizeof(T)（x）+ tgtPitch×4（target）+ alignC×4（计数）），并受 blockCount 上限 4095 与本核行数封顶。其中 `alignC` 为 C 向上对齐到 64 个 float，`tgtPitch` 为 K 按 32 B 对齐后的 int32 行距。
- 每批 3 次 DMA：target 批入（GM 连续、UB 内按 tgtPitch 排布）、x 批入（UB 内按 alignC 排布，用 dstStride 跳过行尾填充）、is_target 批出（srcStride 对应）。队列深度均为 1（**无双缓冲**）。
- 计数缓冲提到批级：整批 is_target 缓冲一次 `Duplicate` 清零，各行共用，避免逐行清零。
- **逐行计算（`ComputeRow`）单次扫描融合**：先把行 x 转成 fp32（`xf`），然后对 target 前缀的每个有效位置 $p$（类 $t_p$）依次做：标量更新 `cnt[t_p] += 1`、标量清掩码 `mask[t_p] = 0`、向量三连 `Adds(tmp, xf, 1 - x[t_p])` → `Maxs(tmp, tmp, 0)` → `Add(acc, acc, tmp)`。扫完后用掩码把正类位置清掉（`Mul(acc, acc, mask)`，掩码在负类为 1、正类与对齐填充区为 0），再 `ReduceSum` 得行损失，最后除以 C。——注意这一设计**从不物化 C×C 的对子矩阵**：对子求和被折叠成"逐位置对整行向量做一次平移-截断-累加"，内存 O(C)、计算 O(K_prefix × C)。
- 写出：none 时逐行 `WriteY`（每行一次单元素 DMA + 队列往返，内部有 `PipeBarrier<PIPE_ALL>`）；mean/sum 时各行损失先在标量 `partial` 中累加，全部行处理完后除以 N（mean）并一次 `WriteY(0, total)`。

## 4. 性能瓶颈分析

1. **mean / sum 单核串行**：blockDim = 1 意味着无论 N 多大，全部行在一个核上跑完，其余 AIV 核全程空闲。对 mean/sum 的点，这是压倒性的结构瓶颈——时延随 N 线性增长且无并行摊薄。
2. **逐行标量扫描的同步节拍**：`ComputeRow` 在向量初始化后、掩码乘之前、归约取值时各有一道 `PipeBarrier<PIPE_ALL>`；扫描循环内每步都要标量 `GetValue(t)` 与 `GetValue(x[t])`。target 前缀越长（K 越大），"标量读 → 向量三连"的串行节拍重复越多，向量流水利用率被标量侧卡住。
3. **重复位置的重复计算**：同一类在前缀中出现 cnt 次，就要做 cnt 次完全相同的向量三连（平移量 $1 - x_l$ 相同）。类别重复度高的行（如全是同一类）浪费倍数正比于重复次数。
4. **none 模式的逐行单元素写出**：每行一次 `WriteY`，含两次 `PipeBarrier<PIPE_ALL>` 与一次 1 元素 DataCopyPad——N 行就是 N 次全流水排空，固定开销随 N 线性累积。
5. **队列深度 1**：x/target 的载入与计算、is_target 的写出之间没有双缓冲重叠，DMA 与计算串行。
6. **alignC 的填充浪费**：C 不是 64 的倍数时，每行按 alignC（64 对齐）分配 5 个 fp32 工作缓冲（xf/acc/tmp/mask/work）并做全 alignC 的向量运算，C 刚过 64 的倍数时浪费接近一倍。

## 5. 专业优化方法

### 5.1 按类聚合：每个不同正类只算一次向量三连（首选）

- 原理：式中对正类 $l$ 的贡献是 $\text{cnt}[l] \cdot \max(0, 1 + x_j - x_l)$ 对所有负类 $j$ 求和；同一类的 cnt 个位置贡献完全相同。把 `ComputeRow` 改成两段：第一段只做标量扫描得到 cnt 与掩码（便宜，无向量运算）；第二段只对**不同的正类**（个数 ≤ min(不同类数, 前缀长)，通常远小于前缀长）逐个做向量三连，最后把该类的 acc 贡献乘以 cnt[l] 再累加（或把平移后的向量先 `Muls` 乘 cnt 再 Add）。
- 收益：向量运算量从 O(前缀长 × C) 降到 O(不同正类数 × C)；重复度越高的点收益越大，无重复时与原版持平（只多一段标量预扫描，而原版标量扫描本就存在）。
- **风险（精度）**：浮点累加顺序改变——原版是逐位置逐个相加，聚合后是"乘计数再加"。同一数值的重复相加与乘法在 fp32 下末位可能不同。本包的其余语义都与内置实现逐位对齐，此改动会打破逐位一致；是否可接受取决于判题容差（样例校验为 rtol/atol 量级时通常可过，但构造型边界用例有风险）。上之前先用参考实现的 float64 结果做误差对比，并用重复度最高的构造行专项验证。

### 5.2 mean / sum 多核化：分核部分和 + 二级归约

- 原理：mean/sum 改为与 none 相同的按行多核切分，各核把本核行损失累加为一个部分和，写入 workspace；再由一个二级步骤（第二个小 kernel，或末核轮询标志）把各核部分和相加并按 mean/sum 写出。
- 收益：消除第 4 节第 1 条的结构瓶颈，N 大时接近按核数加速。
- **风险**：跨核求和顺序与单核串行顺序不同，同样有 fp32 末位差异（同 5.1 的容差问题）；且需要 workspace 与跨核同步机制，比参考包当前的零 workspace 设计复杂。若判题的 mean/sum 点 N 很小（如个位数行），多核化反而增加启动与同步开销，应按 N 设门限（小 N 保持单核）。

### 5.3 none 模式批量写出 y

- 把逐行 `WriteY` 改为：行损失先写入一个 UB 内的 fp32 小缓冲（标量 SetValue 攒批），整批行算完后一次性 Cast + DataCopyPad 写出整段 y。消除每行两次 `PipeBarrier<PIPE_ALL>` 与单元素 DMA。
- 风险低：写出值的计算顺序不变，无精度影响；注意 y 的 GM 布局是连续 [N]，本核负责连续行段，天然可整段写。

### 5.4 队列双缓冲与批间重叠

- 把 inQueX_ / inQueT_ / outQueI_ 的深度由 1 改为 2，下一批的载入与当前批的计算重叠、is_target 写出与下一批计算重叠。代价是 UB 占用翻倍，`batchRows` 的 96 KiB 预算要相应下调（批变小、批数变多），需按 C 大小权衡；C 大（单批行数少）时收益有限，C 小行数多时收益明显。

### 5.5 标量扫描的向量化预处理（rank/计数）

- 计数构建本质是直方图：可用向量比较 + 归约替代逐个 `GetValue` 的标量循环——例如对每个类做一次 `Compare` + `ReduceSum` 得到 cnt（O(C) 次向量归约），或用 Gather 把前缀的 x 值一次取齐。但 C 大时 O(C) 次归约不划算；更稳妥的折中是保留标量扫描但把 `GetValue(x[t])` 换成预先 Gather 出的前缀值数组，减少标量-向量往返。此项收益取决于 K 与 C 的相对大小，应先用 msprof 确认标量占比再决定，不要盲目改。

### 5.6 明确不要做的事

- 不要把对子矩阵（C×C）物化到 UB 再归约：当前流式累加已是 O(C) 内存的正确形态，物化只会爆 UB 并增加一轮读写。
- 不要把 is_target 改成 0/1 掩码输出"简化"计算：语义就是计数（第 2 节），改了必错。
- 不要为了并行去改 loss 的数学形式（如换成对数域或近似）：本算子数值简单，瓶颈全在结构与同步，不在算术。

## 6. 常见坑与 UT 陷阱

- **is_target 是计数不是掩码**（第 2 节差异 1）：这是本题最容易全军覆没的点——按 PyTorch 文档实现 0/1 掩码，凡 target 有重复类的用例全错。
- **扫描在首个负数处截断**：-1 之后的元素即使合法也一律不算；但 ≥C 的值不截断、只是跳过。把两者混为一谈都会错。
- **mean/sum 的输出形状必须是 [1] 的单元素数组**，不能返回 0 维标量：判题机按声明 shape 校验（"Expect np.ndarray of dtype[shape]"），0 维会在形状校验处失败，与数值对错无关。reference.py 对此有专门注释并用 `np.atleast_1d` 处理。
- **is_target 的 dtype 恒为 int32**：与 x 是 fp16/bf16 无关；按 x 的 dtype 声明输出会错。
- **reduction 属性解析**：host 接受字符串与数字字符串、大小写不敏感，缺省为 mean。UT 若用整数 0/1/2 直接传字符串属性，要确认走的是同一解析路径。
- **保留字段勿当真**：tiling 中的 totalNum、ubFactor 是保留字段（host 照填、内核不用）；kernel UT 的 fixture 给它们赋什么值都不影响内核，但 host UT 若对 tiling 全字段做期望比对，期望字符串必须包含 host 实际填入的值（ubFactor = ubSize/32，随平台 UB 大小变，写死期望时要注意环境一致性）。
- **x 的 rank > 2**：host 把除末维外全部压平为 N，target 同理；UT 造高维用例时按压平后的 (N, C)/(N, K) 理解结果。
- **空前缀行**：target 首元素即 -1 的行，loss = 0 且 is_target 全 0，是合法输入而非异常，参考实现与内核都显式处理（内核中该行的向量三连一次都不执行，掩码乘与归约给出 0）。

## 7. 910B 验证清单（CANN 9.1.0）

```bash
source <CANN 9.1.0>/set_env.sh
bash build.sh -j4
bash build.sh -j4 -u        # host UT（tiling 期望含保留字段的实际填值）+ kernel UT
bash build.sh -j4 -e        # device 0，跑包内 samples 用例
```

- 语义验收点（逐一核对）：target 含重复类的行（计数与加权）；首元素即 -1 的行；前缀中混有 ≥C 越界值的行；三种 reduction 各一例，且 mean/sum 输出 shape 为 [1]；fp16、bf16、fp32 三个 key 各一例；x 为 3 维以上（压平路径）一例。
- 与内置实现对齐的校验方式：用 `samples/reference.py`（float64 累加版）生成期望，对比时区分"逐位一致"与"容差内一致"——未做第 5 节优化时应追求前者；做了 5.1/5.2 后按后者验收并记录最大误差。
- 性能验收：按 reduction 分开计时（none 与 mean/sum 的瓶颈完全不同），再按 N、C、K 分家族；每点 ≥20 次取中位数，与排行榜 TBest（前 5 点 4.13 / 4.06 / 4.42 / 4.41 / 4.83 µs，再次提醒：这是排行榜参照、不是本包成绩）对照差距；msprof 重点看标量流水占比（对应 5.5）、MTE 占比与核间忙闲（对应 5.2）。
- 回传材料：每点时延 + 该点的 (N, C, K, reduction, dtype)，以便把差距归因到具体瓶颈条目。
