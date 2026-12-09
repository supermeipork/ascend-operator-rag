# 第七题 PReluGradUpdate（CANN 9.1.0 / Ascend 910B3）

> 验证状态总览：语义、tiling 算术、参考实现均经 CPU 实验对拍（E-1～E-5）；kernel 头注释记录「910B3 真机 16 用例逐位精确」是**作者的记录，未在本环境复测**；本包尚无判题 TBest 数据。

## 1. 算子定义与数学语义

PReLU 前向：$y = x\ (x > 0)$，$y = \alpha_c \cdot x\ (x \le 0)$，其中 $\alpha$ 是**逐通道**的可学习斜率，形状 $[C]$，$c$ 是输入的第 1 维（通道维）下标。

本题算子是它的反向，语义对齐**内置 TBE 算子** `prelu_grad_update.py`，不是 aclnn 教科书语义。输入 `grads`（$g$）、`features`（$f$）、`weights`（$w$，形状 $[C]$），输出 `dx`、`update`，全部与 $f$ 同形：

$$dx = \begin{cases} g, & f > 0 \\ w_c \cdot g, & f \le 0 \end{cases} \qquad update = \begin{cases} 0, & f > 0 \\ f \cdot g, & f \le 0 \end{cases}$$

两处与教科书不同（全题题眼）：

1. **update 不求和**：教科书语义里 $\partial L/\partial \alpha_c$ 要把第 $c$ 通道内所有元素求和成 $[C]$；本题 update 是逐元素贡献图，与输入同形，聚合是调用方的事。因此 host tiling 的 workspace 固定为 0（不需要归约区）。
2. **weights 沿第 1 维广播，不是右对齐广播**：$w$ 先整形成 $[1, C, 1, \dots]$ 再广播。把张量按内存拉直，设 shape $= [N, C, d_2, \dots]$，$\text{inner} = d_2 \times d_3 \times \cdots$（一个通道内的连续元素数），第 $i$ 个元素的权重下标为：

$$c(i) = \left\lfloor \frac{i}{\text{inner}} \right\rfloor \bmod C$$

权重沿内存以 $\text{patternLen} = C \times \text{inner}$ 为周期重复——tiling 的全部设计都围绕这个周期展开。

dtype：三输入两输出均支持 fp16 / fp32 / bf16（def 列表顺序即 key 编码的一部分）；**计算全程升 fp32**，dtype 只决定搬运与最终舍入（理由见第 2 节）。

## 2. 参考实现与边界情况

参考实现 `samples/reference.py`（判题 golden 来源）。判题先查 dtype、shape、字节数，再查数值——golden 的 dtype 必须与用例声明逐位一致（曾因返回 fp32 而用例声明 fp16/bf16 被直接拒收），参考实现最后一行是 `dx.astype(out_dtype)`。

边界情形（均有 CPU 实验对拍，E-1/E-2）：

- **$f = 0$**：比较是严格大于，0 走 $\le 0$ 分支：$dx = w_c \cdot g$，$update = 0$。
- **$f = \text{NaN}$**：NaN 比较恒 false → 走 $\le 0$ 分支：$dx = w_c \cdot g$（有限值），$update = \text{NaN} \cdot g = \text{NaN}$。kernel 用 `CompareScalar(GT)` + `Select` 实现同一语义，刻意不用 `Mins(f, 0)` 之类代数变形——代数变形会改变 $0 \times \text{NaN}$ 的传播行为。
- **$g = \text{NaN}$ 且 $f > 0$**：$dx = g = \text{NaN}$ 透传；update 由 Select 选 0，不受污染。两个输出的 NaN 行为各自正确，无需特判。
- **为什么必须升 fp32（E-3）**：20 万随机样本上，直接 bf16 乘法的最大相对误差 **1.04%**，而本题容差 rtol $= 10^{-4}$，差两个数量级，直接算必然 Wrong Answer；fp16 同理（尾数 10 位，单步舍入约 0.05%）。

样例用例：grads/features fp32 $[4, 6, 8]$（192 元素），weights fp32 $[6]$（$[0.01, 0.5]$），输出同形，rtol/atol 均 $10^{-4}$，种子 42。

## 3. 实现结构

### 3.1 Host tiling：算术全部下沉到共用头文件

host 文件（def / infershape / tiling）只做声明、取平台信息（AIV 核数、UB 大小）与登记；**全部 tiling 算术放在 `op_kernel/p_relu_grad_update_tiling_data.h` 的纯 C++ 函数里**（host 与 kernel 共用同一头文件）。原因：判题机按既定路径覆盖提交文件，新文件不保证落地；而算术放在共用头里，host 算的与 CPU UT 验的是同一份代码。

三个基本量：$\text{totalNum} = \prod d_i$，$\text{channelNum} = d_1$，$\text{inner} = \prod_{i\ge2} d_i$，$\text{patternLen} = \text{channelNum} \times \text{inner}$。若 host 传入的 weights 长度与 $d_1$ 不等，以 weightsNum 为准改写 channelNum（防御性写法）。

**patternStep（对齐放大周期）**：DataCopy 要求 UB 侧 32B 对齐，tile 以 patternLen 为步长推进时起点可能不对齐，解法是把周期放大到最小公倍数：

$$\text{patternStep} = \text{lcm}(\text{patternLen}, \text{alignElem}) = \text{patternLen} \times \frac{\text{alignElem}}{\gcd(\text{patternLen}, \text{alignElem})}$$

alignElem = 32B 对应元素数（fp32 为 8，fp16/bf16 为 16）。例：inner=1、C=65 时 patternLen=65 → patternStep=520（模板按 520 铺 = 8 个真实周期，换全程对齐）。

**UB 预算**：每元素字节数 = io（4 队列 × 双缓冲 × dtypeBytes）+ work（fp32 工作区份数 × 4B：fp32 输入 3 份、fp16/bf16 6 份）+ mask 1B。fp32 为 45B/elem、fp16 为 41B/elem；可用 UB 取 192KiB 的 900‰，向下取整到 256 元素粒度，得 ubTile：fp32 = 3840、fp16 = 4096。

### 3.2 五档模式（tiling key 与路径）

入口按 `schMode` 编译期分发 6 个 key：0/1/2 = 通用结构（fp16 / fp32 / bf16），3/4/5 = small 紧凑结构（SMALL_FP16 / SMALL_FP32 / SMALL_BF16）。通用结构 9 字段，small 结构 16 字节。模式判定顺序（先 small，再 0/1/2，最后在 mode 0 里择优升 4）：

| 模式 | 准入 | tileLen 与权重套法 |
| --- | --- | --- |
| Small（mode 3） | total ≤ 512 且 patternStep ≤ ubTile 等旧条件，或扩展条件（total ≤ 8192、channel ≤ 64、UB ≥ 20KB 且 inner 为 8 的倍数且 patternStep ≤ 256 等），**合取关系，一条不过整档不过** | 每核恰好拿整数个周期（span 均分）；走手工快路径 |
| Mode 0（整周期） | patternStep ≤ ubTile | tile 装 $k = \lfloor \text{ubTile}/\text{patternStep} \rfloor$ 个完整周期；模板 Init 时铺一次、全程复用 |
| Mode 1（行合并） | patternStep > ubTile 但 inner ≤ ubTile | tile 合并 $G$ 行，$G$ 取 $\text{unit} = \text{alignElem}/\gcd(\text{inner}, \text{alignElem})$ 的倍数；每 tile 现场按行铺模板 |
| Mode 2（行内切块） | inner > ubTile（兜底档，任何 shape 可走） | tile 只是一行片段，至多跨 2 个通道，权重退化为一两个标量（w0/w1） |
| Mode 4（预取） | mode 0 之上再择优：inner 字节数 32B 对齐、channel ≤ 1024、新预算下 prefetchTile ≥ 1024 且 ≥ 原 tileLen 的 70%、每核至少 4 个 prefetchTile 的活 | tileLen 换成 prefetchTile，走深流水（4 输入槽预取） |

small 档的 16 字节打包：`total`（u32）+ `inner`/`channelNum`/`baseSpan`/`extraCores`/`step`（u16 ×5）。样本 $[4,6,8]$ fp32：units $= \lceil 192/48 \rceil = 4$，4 核，baseSpan=48，extraCores=0，step=48，打包成两个 64 位字 **1688884220002496 / 206158430256**——正是 host UT 写死的期望值（CPU 移植对拍逐位 MATCH，E-4）。

### 3.3 Kernel 数据流

- **通用类路径**：四条双缓冲队列（inGQ/inFQ/outDQ/outUQ）+ fp32 工作区（tmp/pat/zero）+ mask + 权重窗口。权重在 Init 时整窗搬进 UB 升 fp32 常驻（窗口 `winLen` = C 向上取整到 64、上限 1024，超限滑动重搬），按通道号标量读取 `GetW`。
- **对齐决定**：`tileLenA` = tileLen 向上取整到 64 元素（Compare/Select 要求 count × 4B 是 256B 的整数倍）；多出的尾部假元素只参与计算、永不写出，CopyOut 按真实 len 截断；尾部假元素先清零防 NaN 污染。
- **ComputeTile 核心**：`CompareScalar(mask, f, 0, GT)` → 系数构造（模板整段 `Mul` / 单标量 `Muls` / 跨界两段常数，见 5.2）→ `dx = Select(mask, g, g·w)`，`update = Select(mask, zero, f·g)`；fp16/bf16 最后 `Cast(..., CAST_RINT)` 舍回。
- **四个 runner**：RunPattern（mode 0/4 回退，预铺模板复用）、RunRows（mode 1，逐 tile 按行铺模板）、RunRowsScalar（非对齐且 inner ≥ 32 时的分流：一个 tile = 一个通道、权重是单个标量，完全不建模板）、RunFlat（mode 2，逐 tile 算 w0/w1/b）。
- **分核纪律**：四种 mode 的分核边界都落在 tiling 的对齐单位（周期 / 行组 / tile）上，任何核的起点天然 32B 对齐，核内只有尾巴 tile 需要 `DataCopyPad`。
- **ProcessSmall（small 档）**：不用队列，UB 按编译期固定偏移手工切块（`static_assert` 锁死 ≤ 20KB），只有三处成对的单向同步；权重三套法（brcb 广播 / direct / 标量模板）；len ≤ 64 时走 SPR 快路径（谓词直接进 SPR 寄存器，省 mask 落盘重读）。

## 4. 性能瓶颈分析

本题是逐元素算子，无归约、无跨核依赖，瓶颈集中在三处：

1. **小张量的固定开销**：判题小点（如 192 元素样例）总耗时是 µs 级，队列调度、模板铺设、权重装载等启动成本占比极高——small 档手工路径与 mode 4 的启动优化都是冲着它去的。
2. **权重模板的铺设成本**：非对齐 inner（如 63）不能用 `Duplicate`（起点地址不对齐），只能标量 `SetValue` 逐个铺，约 34ns/元素；`GetW` 约 55ns/次。曾有非对齐 shape（$[2,8,7,9]$ 类）被标量铺模板拖到 22.7µs 级别。
3. **搬运与计算不重叠**：通用路径是双缓冲，但只有 mode 4 把输入预取做满（4 槽、预发 3 个 tile）；mode 0/1/2 的 tile 之间仍有等待。预取要用更多队列槽位换重叠，槽位吃 UB 使 tile 变小——只有活足够多、tile 缩得不多时才划算。

## 5. 专业优化方法

### 5.1 模板倍增铺设（BuildPattern）

模板只铺一个真实周期，其余用 `Muls(pat[have], pat[0], 1.0, n)` 整体倍增复制，直到本核真正用到的长度 `need`（不多铺）。指令数从 $O(\text{周期数} \times C)$ 降到 $O(C + \log)$：样本 tileLen=192、C=6 时从 24 条小 `Duplicate` 降到 6 条 `Duplicate` + 2 条 `Muls`。条件：inner 字节数 32B 对齐时用 Duplicate 铺周期；不对齐时先标量铺一个对齐超级周期（patternStep）再倍增，且循环改「通道外层、周期内层」使 `GetW` 只调 C 次（inner=1、C=65 时从 520 次降到 65 次）。

### 5.2 跨界 tile 的两段常数系数（元素级精确）

tile 跨通道边界时，系数是「前 b 个 w0、其余 w1」：先 `Duplicate(tmp, w1, live)` 整段铺 w1，再 `Duplicate(tmp, w0, b)` 覆盖前 b 个，最后 `Mul(tmp, g, tmp)`。两次 Duplicate 的目标都是 `tmp[0]`（天然 32B 对齐）、count 无对齐约束，所以**元素级精确**。它替代的旧做法（边界向上取整到 64 再逐元素标量补丁）在 $[b, b_A)$ 段会算错，CPU 对拍当场抓出两个用例 bad=100。经验：**对齐要求只来自「指令起点」时，换一个天然对齐的起点就能绕开它**，不必对数据做对齐切分。

### 5.3 RunRowsScalar 分流（绕开标量铺模板）

条件：inner 非对齐且 inner ≥ 32。此时一个 tile 取一个通道（或通道内一段），权重是单个标量，直接走 `Muls` 路径，完全不建模板。inner 太小（< 32）时一个通道只有几十字节，tile 会碎成大量小 DMA，得不偿失——阈值即由此而来。

### 5.4 预取流水与启动重叠（mode 4）

输入队列 4 槽（每槽同装 grads + features，生命周期合并，Alloc/EnQue/DeQue 各省一半），`PREFETCH_DISTANCE = 3`：主循环前预发 3 个 tile 的搬运，之后每轮「再发一个 → 取最旧的算 → 写出」。关键细节：`BuildPattern`（纯计算/标量活）被安排在 prime 之后、第一次 DeQue 之前——**模板铺设时间被前 3 个 tile 的 DMA 飞行时间盖住**，启动阶段不额外付费。注意 tiling 侧的 A/B 纪律：两个实验构建都用四槽 UB 预算算 tiling，保证 tiling 完全相同，唯一变量是 kernel 调度本身，测出的差值才能干净归因于预取。

### 5.5 SPR 快路径（small 档，len ≤ 64）

`Compare` 直接把谓词写进 SPR 寄存器，两条 `Select` 用 `VSEL_CMPMASK_SPR` 消费，省去 mask 在 UB 里落盘与重读；len 更长才走 maskBuf 常规路径。两条路径 Select 语义一致，只是 mask 载体不同。

### 5.6 权重窗口常驻

权重总量小（C 个数），Init 时整窗搬入并升 fp32 常驻 UB，后续只标量读，避免每 tile 重搬。同步对按「下一步谁读」选择：fp32 路径搬完等 `MTE2_S`（标量读）；fp16/bf16 路径先 `MTE2_V` 等搬入（向量 Cast 读），Cast 后再 `V_S`（标量读）——同一份数据、两种 dtype，同步对完全不同。

## 6. 常见坑与 UT 陷阱

- **CAST_NONE 的 f32→bf16 在 910B 上不存在对应指令**：模板能编译通过，真机/仿真运行直接 abort。fp32 舍回 bf16 必须写 `CAST_RINT`（就近偶舍入，与 numpy `astype` 一致）。「编译过」与「跑得起来」之间隔着指令集，CPU 对拍发现不了。
- **bf16 与 fp16 不能共用路径**：同为 2 字节但指数/尾数切分完全不同；原骨架把 bf16 归进 half 分支是错的，必须单独实例化（key 2 / 5）。
- **infershape 的「碰巧对」**：原骨架按「输出 i 取输入 i 的 shape」生成，update 误取 features 的 shape——因 grads 与 features 本来同形而一直没错；本版统一取输入 0。凡依赖「两个输入恰好同形」的代码都要显式写死依赖哪个。
- **`tiling_key.h` 的 include 不能删**：工具链靠扫描其中的 `ASCENDC_TPL_ARGS_DECL/SEL` 宏推导模板参数，删掉后生成的 wrapper 会以无模板实参方式调用入口，报 no matching function。该文件头注释说位宽「由 1bit 改 2bit」，但代码用的是 3 bit（6 个 key 需要 3 bit）——**代码对、注释旧**，以代码为准。
- **默认 `-u` 跳过 kernel 内层数值断言**：不要把默认 `-u` 通过当作 kernel 数值证明；需要时用 `ENABLE_INNER_KERNEL_UT=ON` 并先备好内层 fixture。
- **host 文件头注释的状态字段是旧的**：host 三文件写「待编译/待验证」，kernel 头写「910B3 真机 16 用例逐位精确」；判断真机状态以 kernel 头（V1.2）的记录为准。
- `prefetchOutQ` 类型声明 1 槽、Init 按 2 槽申请：功能无害（主循环同时只占 1 槽），但改队列深度时两处要一起改。

## 7. 910B 验证清单

环境：CANN 9.1.0、Ascend 910B3（包 README 允许 9.0.0/9.1.0，统一按 9.1.0 跑）。先装 Python 依赖 `numpy`、`ml_dtypes`（reference 若 import 再加 `torch`/`tensorflow`）。

1. **Build**：`bash build.sh -j4`（默认 `ascend910b`）。成功标志：`build/op_kernel/ascendc_kernels/binary/ascend910b/` 下有 kernel `.o`，且有非空 `build/custom_opp_*.run`。
2. **Host UT（`-u`）**：`NLOHMANN_JSON_INCLUDE_DIR=... GTEST_SOURCE_DIR=... bash build.sh -j4 -u`。**成功标志**：样例 $[4,6,8]$ fp32 产出打包字 **`1688884220002496 / 206158430256`**、tilingKey **4**（SMALL_FP32）、用核 4。这两个数已由 CPU 移植（E-4）逐位复现，UT 通过即证明真机 tiling 算术与文档一致；若不符，第一个不同的字段就是 tiling 变动的位置。
3. **Device 示例（`-e`）**：`DEVICE_ID=0 bash build.sh -j4 -e`。**成功标志**：

```
PASS: dx.bin, mismatched=0/192
PASS: update.bin, mismatched=0/192
PASSED
```

4. **提交后回传**：CANNJudge 提交结果与逐点 µs 时间——本题尚无 TBest 数据，第一次提交即建立差距基线。注意 `-e` 只覆盖第一个 NPU 测试点（样例），不代表全点正确。
