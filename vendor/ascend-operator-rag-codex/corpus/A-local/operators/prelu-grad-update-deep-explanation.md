# 第 7 题 · PReluGradUpdate 全剖析（从公式到内核，超详细版）

这是第七题算子包 `PReluGradUpdate_V1.6_prefetch4_startup_AB_910B.zip` 的逐文件精讲，规格与《Way.md 逐节精讲》相同：先补公式与概念，再逐行拆代码，关键结论都配真实跑过的实验（本文实验编号 E-1～E-5，全部在本机 CPU 上实际运行）。阅读对象是初学者：每个术语第一次出现都给一句话解释；但深度不打折——tiling 的每个公式、kernel 的每条关键指令都会讲清为什么。

**先说清三个版本号，免得读代码时被绕晕**（证据都在文件头注释里）：

| 标签 | 出现在哪 | 指什么 |
|---|---|---|
| V1.6 | zip 包名 | 整个提交包的版本（含 prefetch 模式与 startup A/B 实验结构） |
| demo4 | 每个源文件的头注释 | 这一轮改写的文件代号（骨架 → demo4） |
| V1.2 | `op_kernel/p_relu_grad_update.h` 头注释 | kernel 本体的版本：demo4 之上加了两处 910B3 实测出的固定开销优化；注释称"910B3 真机 16 用例逐位精确" |

包名里的另外两个词在第 4 章解码：`prefetch4` = tiling 的 mode 4（预取模式）；`startup_AB` = 启动开销的 A/B 对照实验（tiling 里留了注释，见 4.9）。

## 第 0 章 · 全景与开发版本确定

### 0.1 文件地图

| 文件 | 角色 | 本文档章节 |
|---|---|---|
| `op_host/p_relu_grad_update_def.cpp` | 算子定义：输入输出、dtype、目标芯片 | 2.1 |
| `op_host/p_relu_grad_update_infershape.cpp` | 形状推导：输出 shape 怎么来 | 2.2 |
| `op_host/p_relu_grad_update_tiling.cpp` | host 侧 tiling 骨架：取平台信息、选 key、写 TilingData | 2.4 |
| `op_kernel/p_relu_grad_update_tiling_data.h` | **tiling 大脑**：数据结构 + 全部 tiling 算术（host/kernel 共用） | 第 3 章 |
| `op_kernel/p_relu_grad_update_tiling_key.h` | 模板参数（tiling key）定义：6 个 key | 4.1 |
| `op_kernel/p_relu_grad_update.h` | **kernel 本体**（945 行）：小张量快路径 + 通用类 + 预取模式 | 第 4 章 |
| `op_kernel/p_relu_grad_update.cpp` | kernel 入口：按 key 分发到 6 个实例 | 4.1 |
| `samples/reference.py` | CPU 参考实现（判题的 golden 来源） | 1.3、5 |
| `samples/sample.py` / `case.json` | 第一个 NPU 测试点的生成与校验脚本、规格 | 2.3 |
| `tests/ut/...` | host UT（tiling 期望值）与 kernel UT（tikicpulib CPU 仿真） | 3.6、5 |
| `examples/test_aclnn_p_relu_grad_update.cpp` | aclnn 调用示例（`-e` 时运行） | — |

### 0.2 开发版本确定：CANN 9.1.0

本题的开发基线确定为 **CANN 9.1.0**，目标芯片 **Ascend 910B（910B3）**。依据：

1. 包内 `README.md` 写明"加载 CANN 9.0.0 或 9.1.0 环境"——包本身兼容两个版本，不排斥 9.1.0；
2. `def.cpp` 的 `AICore().AddConfig("ascend910b")` 与 `build.sh` 的默认 `COMPUTE_UNIT="ascend910b"` 锁定芯片为 910B；
3. kernel 头注释记录的真机验证环境是 910B3，与 9.1.0 的搭配一致；
4. 按你的指定，本题及后续所有讲解、验证口径统一以 **CANN 9.1.0** 为准。

一句诚实的边界：本讲解环境没有 CANN 工具链，无法在这里编译验证 9.1.0 的 API 兼容性；"确定 9.1.0"的含义是**开发与讲解基线**，最终以你在 910B3 + CANN 9.1.0 上 `bash build.sh` 的结果为准。

## 第 1 章 · 补给：从公式讲起（PReLU 与它的反向传播）

### 1.1 前向：PReLU 是什么

PReLU（Parametric ReLU，参数化修正线性单元）是神经网络里的激活函数。先回忆普通 ReLU：负数一律压成 0。PReLU 把"压成 0"改成"乘一个可学习的小斜率 $\alpha$"：

$$y = \text{PReLU}(x) = \begin{cases} x, & x > 0 \\ \alpha_c \cdot x, & x \le 0 \end{cases}$$

下标 $c$ 是关键：$\alpha$ 不是一个数，而是**每个通道一个**。输入特征图形状是 $[N, C, H, W, \dots]$（$N$ = batch，$C$ = 通道数，其余是空间维），第 $c$ 个通道的所有元素共用 $\alpha_c$。$\alpha$ 的形状就是 $[C]$——这正是本题第三个输入 `weights`。

直觉：ReLU 的负半轴斜率被写死为 0，神经元一旦"死"在负半轴就再也醒不过来；PReLU 让斜率可学习（LeakyReLU 是它的特例：$\alpha$ 固定不可学），网络自己决定负半轴保留多少信号。

### 1.2 反向：本题算子到底在算什么

训练时已知损失 $L$ 对输出的梯度 $\partial L / \partial y$（本题输入 `grads`，下称 $g$），要反推出两样东西。由链式法则，对分段函数逐段求导：

**对输入的梯度**（输出 `dx`）：$y$ 对 $x$ 的导数在正半轴是 1、负半轴是 $\alpha_c$，所以

$$\frac{\partial L}{\partial x} = g \cdot \frac{\partial y}{\partial x} = \begin{cases} g, & x > 0 \\ \alpha_c \cdot g, & x \le 0 \end{cases}$$

**对斜率的梯度**（输出 `update`）：$y$ 对 $\alpha_c$ 的导数在正半轴是 0、负半轴是 $x$，所以**逐元素**地看：

$$\frac{\partial L}{\partial \alpha_c}\Big|_{\text{逐元素}} = \begin{cases} 0, & x > 0 \\ x \cdot g, & x \le 0 \end{cases}$$

注意 1.2 第二式我特意标注了"逐元素"——因为教科书语义里 $\partial L/\partial \alpha_c$ 还要把第 $c$ 通道内所有元素的贡献**求和**成一个数，最终形状是 $[C]$。本题**不做这个求和**。这是全题最大的一个"不一样"，下一节专门讲。

### 1.3 本题语义的两处"不一样"（全题的题眼）

`reference.py` 的注释把来历写得很清楚：本题的语义对齐**内置 TBE 算子** `prelu_grad_update.py`，而不是 aclnn 接口的教科书语义。用例最初按 aclnn 声明（update 为 $[C]$、按通道聚合），内置算子不接受，已按内置语义改写。两处差异：

**差异一：update 与输入同形，不求和。**

$$\text{dx} = \begin{cases} g, & f > 0 \\ w_c \cdot g, & f \le 0 \end{cases} \qquad \text{update} = \begin{cases} 0, & f > 0 \\ f \cdot g, & f \le 0 \end{cases}$$

（下文用 $f$ 记 `features`、$g$ 记 `grads`、$w$ 记 `weights`。）两个输出都与 $f$ 同形。你可以把 update 理解成"$\alpha$ 梯度的逐元素贡献图"，聚合（若需要）是调用方的事，不是这个算子的事。

**差异二：weights 沿第 1 维（通道维）广播，不是右对齐广播。**

numpy 的常规广播是右对齐（从最后一维对起）。这里不是：$w$ 的形状 $[C]$ 先被整形成 $[1, C, 1, \dots]$（第 1 维是 $C$，其余全是 1），再与 $f$ 广播。换句话说，决定"某个元素用哪个权重"的，是它在**第 1 维**上的下标，与它在最后一维的位置无关。

把这个广播规则翻译成一维下标公式，是理解后面全部 tiling 的钥匙。设 shape $= [N, C, d_2, d_3, \dots]$，定义

$$\text{inner} = d_2 \times d_3 \times \cdots \quad (\text{一个通道内的连续元素数})$$

把张量按内存顺序拉直成一维，第 $i$ 个元素（0 起）的权重下标是：

$$c(i) = \left\lfloor \frac{i}{\text{inner}} \right\rfloor \bmod C$$

读法：每走完 inner 个元素，通道号 +1；通道号以 $C$ 为周期循环。于是权重沿内存以 $C \times \text{inner}$ 为周期重复——这个周期后面叫 **patternLen**，tiling 的一切花样都是围绕"怎么高效地把这组周期性权重乘上去"展开的。

### 1.4 手算例（实验 E-1 的数据，先手算再对拍）

取 $f$ 形状 $[1, 3, 4]$（$N{=}1, C{=}3, \text{inner}{=}4$），$w = [0.1, 0.25, 0.5]$：

```
g = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]
f = [[2, -1, 0, -3], [0.5, -0.5, 4, -2], [-1, 3, -4, 0]]
```

逐格套公式（每行是一个通道，用该通道的 $w_c$）：

- 通道 0（$w=0.1$）：$f=2>0$ → dx $=1$，update $=0$；$f=-1$ → dx $=2\times0.1=0.2$，update $=-1\times2=-2$；$f=0$ → 注意 $0$ 不满足 $>0$，走下分支：dx $=3\times0.1=0.3$，update $=0\times3=0$；$f=-3$ → dx $=0.4$，update $=-12$。
- 通道 1（$w=0.25$）：dx $= [5,\ 1.5,\ 7,\ 2]$，update $= [0,\ -3,\ 0,\ -16]$。
- 通道 2（$w=0.5$）：dx $= [4.5,\ 10,\ 5.5,\ 6]$，update $= [-9,\ 0,\ -44,\ 0]$。

实验 E-1 用 `reference.impl` 跑同一组数，结果逐格一致（输出见第 5 章）。

### 1.5 三个边界情形（先想清，再看 kernel 如何一一对应）

1. **$f = 0$**：走 $\le 0$ 分支（比较是严格大于）。dx $= w_c \cdot g$，update $= 0 \cdot g = 0$。
2. **$f = \text{NaN}$**：NaN 与任何数的比较都是 false，所以 $\text{NaN} > 0$ 为 false → 走 $\le 0$ 分支：dx $= w_c \cdot g$（有限值），update $= \text{NaN} \cdot g = \text{NaN}$。实验 E-2 实测：$f=\text{NaN}, g=3, w=0.25$ → dx $= 0.75$，update $= \text{NaN}$，与 numpy 逐位一致。kernel 用 `CompareScalar(GT)` 实现同一语义（NaN 恒 false），并刻意用 Select 而不是 `Mins(f, 0)` 之类的代数变形——代数变形会改变 $0 \times \text{NaN}$ 的传播行为（kernel 头注释的设计要点 2）。
3. **$g = \text{NaN}$ 且 $f > 0$**：dx $= g = \text{NaN}$（透传）；update 由 Select 选 0，不受 NaN 污染。这正是"系数 + Select"写法的好处：两个输出的 NaN 行为各自正确，不需要特判。

### 1.6 为什么全程升 fp32 计算（实验 E-3）

输入可以是 fp16/bf16，但参考实现与 kernel 都**先升 fp32 算、最后舍回原 dtype**。原因用实验说话：bf16 只有 8 位尾数，直接在 bf16 上做乘法，每次运算都要舍入一次。实验 E-3 在 20 万个随机样本上对比"直接 bf16 乘"与"fp32 算完再舍一次"：最大相对误差 **1.04%**，而本题容差是 rtol $= 10^{-4}$——差了两个数量级，直接算必然 Wrong Answer。fp16 同理（尾数 10 位，单步舍入约 0.05%，也压不进 $10^{-4}$ 且多次运算会累积）。所以：**dtype 只决定搬运与最终舍入，计算永远在 fp32 里做**。kernel 头注释把这列为设计要点 1；与之配套的还有一条真机教训：fp32 结果舍回 bf16 必须用 `CAST_RINT`（就近偶舍入，与 numpy `astype` 一致），写 `CAST_NONE` 能过编译但在 910B 上没有对应指令、会直接 abort（见 4.4）。

## 第 2 章 · 算子规格与 host 三件套逐行拆解

host 侧（运行在 CPU 上的代码）负责三件事：向框架**声明**算子长什么样（def）、**推导**输出形状（infershape）、在每次调用前**算好分工表**（tiling）。kernel 只负责照表干活。

### 2.1 def：算子的"身份证"

`p_relu_grad_update_def.cpp` 逐项读：

- 三个输入 `grads`、`features`、`weights` 与两个输出 `dx`、`update`，全部 `REQUIRED`（必传）、`FORMAT_ND`（任意维度的普通排布）、`AutoContiguous()`（框架保证传进来的内存是连续的——kernel 里一切"拉直成一维"的算法都建立在这条上）；
- 每个参数的 dtype 列表都是 `{DT_FLOAT16, DT_FLOAT, DT_BF16}`，**顺序有意义**：三者的组合序号（0/1/2）后面会变成 tiling key 的一部分（见 4.1）；
- 最后一行 `AICore().AddConfig("ascend910b")`：只为 910B 生成核函数。与 0.2 的版本确定互相印证。

注意 def 里没有任何 attr（属性参数）：本题的全部"形状知识"都来自三个输入的 shape 本身，这也是 tiling 必须自己从 shape 里算出 inner/channel 的原因。

### 2.2 infershape：小函数里藏着骨架的坑

```cpp
const gert::Shape* gradShape = context->GetInputShape(0);   // 取 grads 的 shape
...
for (size_t i = 0; i < 2; i++) {
    gert::Shape* outputShape = context->GetOutputShape(i);
    *outputShape = *gradShape;                              // 两个输出都 = grads 的 shape
}
```

语义上这是 1.3 的直接推论：dx、update 都与输入同形。文件头注释记录了它修的坑：原骨架按"输出 i 取输入 i"的通用模板生成，于是 output1（update）去取 input1（features）的 shape——因为 grads 与 features 本来就同形，**碰巧**一直没错；一旦上游图里两者 shape 不一致（例如广播前的中间节点），推导就会错。本版统一取输入 0，并把两个空指针检查补全。教训与 LayerNorm 那次同类：**"碰巧对"不是对**，凡是依赖"两个输入恰好同形"的代码都要显式写死到底依赖哪个。

### 2.3 样例用例剖析（`samples/`）

第一个 NPU 测试点（`case.json`）：grads、features 都是 fp32 $[4, 6, 8]$（192 个元素），weights 是 fp32 $[6]$（范围 $[0.01, 0.5]$，即 6 个通道的 $\alpha$），输出 dx、update 均 $[4, 6, 8]$，容差 rtol/atol 都是 $10^{-4}$。`sample.py` 用固定种子 42 生成输入、调 `reference.impl` 产 golden，`verify` 时逐字节比对大小再按容差比数值。

`reference.py` 里还有一条用血泪换来的注释：golden 的 dtype 必须与 json 声明**逐位一致**，判题机严格校验不做自动转换——曾经返回 fp32 而用例声明 fp16/bf16，被直接拒收。所以参考实现最后一行是 `dx.astype(out_dtype)`（out_dtype 取自 grads 的 dtype）。记住：**判题先查 dtype、shape、字节数，再查数值**，数值全对但 dtype 不对一样 0 分。

### 2.4 tiling 的 host 骨架：只做"取数与登记"

`p_relu_grad_update_tiling.cpp` 的主流程（逐段）：

1. `GetPlatformInfo`：从平台信息取 AIV 核数（`GetCoreNumAiv`）与 UB 大小（`GetCoreMemSize(UB)`）——tiling 的两个"物理常数"。任一为 0 直接失败。
2. `GetWorkspaceSize`：workspace 固定 0——本题不需要全局临时区（归约类算子才需要），这与 1.3 "update 不求和"再次呼应。
3. 取 shape：输入 0 的 storage shape（`EnsureNotScalar` 把 0 维标量兜底成 $\{1\}$）；单独取输入 2（weights）的第 0 维长度 `weightsNum`——注意它只是被传给 tiling 算术当"通道数的权威来源"，def 并没有保证它与 shape[1] 相等，算术里会处理两者不一致（见 3.1）。
4. 取 dtype 并初选 key：fp16 → `SCH_MODE_0`，bf16 → `SCH_MODE_2`，其余（fp32）→ `SCH_MODE_1`，同时定 `dtypeBytes`（2/2/4）。
5. 调 `CalcTilingFromDims`（第 3 章的主角）算出完整的 `plan` 与实际用核数 `usedCores`；返回 ≤ 0 即失败。
6. 若 `plan.mode == kSmallMode`（小张量档），把 plan 压缩成 16 字节的 `PReluGradUpdateSmallTilingData` 写入，并把 key 换成 small 系（`SMALL_FP16/FP32/BF16`）；否则原样写入 9 字段的通用结构。
7. `SetBlockDim(usedCores)` + `SetTilingKey(tilingKey)` 收尾。

设计上最值得学的一点：**host 文件里没有一行 tiling 算术**。全部算术被放进 `op_kernel/p_relu_grad_update_tiling_data.h` 的纯 C++ 函数里，理由写在该文件头注释中：判题机按既定路径覆盖提交文件，新增加的文件不保证能落地；而 tiling_data.h 是 host 与 kernel 的共同契约、两边本来就要 include 它，算术放这里既不新增文件，CPU 对拍（UT）又能调用同一份代码——**host 算的与 UT 验的是同一份算术**，这是第 3.6 节实验能成立的前提。

## 第 3 章 · Tiling 算术：本题的大脑

tiling 要回答四个问题：总共多少元素？每个核分多少？每次搬多少进 UB（tile）？权重模式怎么套？本题的难点只有一个——1.3 的周期性权重——所以 tiling 的全部设计都是围绕三个量展开的。

### 3.1 三个基本量与样本代入

设 shape $= [d_0, d_1, d_2, \dots]$（rank 维）：

$$\text{totalNum} = \prod_i d_i, \qquad \text{channelNum} = d_1, \qquad \text{inner} = \prod_{i \ge 2} d_i, \qquad \text{patternLen} = \text{channelNum} \times \text{inner}$$

- 样本 $[4,6,8]$：totalNum $= 192$，channelNum $= 6$，inner $= 8$，patternLen $= 48$。
- $[2,8,7,9]$：totalNum $= 1008$，channelNum $= 8$，inner $= 7 \times 9 = 63$，patternLen $= 504$。
- rank $= 1$ 的退化情形：没有通道维，代码把整份张量当作一行（inner = total），权重只用第 0 个——与 reference 对 rank 的处理不同（reference 要求 ≥ 2 维），但 1 维输入在 def/判题语义里不会出现，这里只是兜底不崩。
- **weightsNum 的权威性**：若 host 传来的 weights 长度与 $d_1$ 不等，算术里以 weightsNum 为准改写 channelNum（注释：两者必然相等，否则 numpy 广播会先报错——这是防御性写法）。

### 3.2 patternStep：为什么周期还要再乘一个系数（lcm 推导）

真机 `DataCopy` 要求 UB 侧地址 32B 对齐。tile 若以 patternLen 为步长推进，每个 tile 的起点偏移是 patternLen 的倍数；当 patternLen 的字节数不是 32 的倍数时，起点会落到非 32B 边界上。解法是把周期放大到**同时是 patternLen 与 alignElem 的倍数**的最小步长——即最小公倍数：

$$\text{patternStep} = \text{lcm}(\text{patternLen}, \text{alignElem}) = \text{patternLen} \times \frac{\text{alignElem}}{\gcd(\text{patternLen}, \text{alignElem})}$$

其中 alignElem = 32B 对应的元素数（fp32 是 8，fp16/bf16 是 16）。代码里正是这个式子（`stepRaw = patternLen * (alignElem / GcdI(patternLen, alignElem))`）。

手算两个例子：

- 样本：patternLen $= 48$，alignElem $= 8$，$\gcd = 8$ → patternStep $= 48 \times 1 = 48$（48 个 fp32 = 192B，本来就是 32B 的倍数，不放大）。
- 文件头注释的例子 inner $= 1$、$C = 65$：patternLen $= 65$，$\gcd(65, 8) = 1$ → patternStep $= 65 \times 8 = 520$。65 个 fp32 = 260B，不是 32B 倍数；放大到 520 个元素（2080B）后，每个 tile 起点重新对齐。代价是模板要按 520 铺（其中真实权重周期只有 65，520 = 8 个周期）——**用一点模板长度换全程对齐**。

### 3.3 UB 预算：一个元素要占多少字节

tile 能多大，取决于 UB 预算。代码的 `UbBytesPerElem` 把每元素成本拆成三项：

$$\text{bytes/elem} = \underbrace{4 \text{ 队列} \times 2 \text{ 双缓冲} \times \text{dtypeBytes}}_{\text{io}} + \underbrace{\text{work}}_{\text{fp32 工作区}} + \underbrace{1}_{\text{mask}}$$

- io：grads、features、dx、update 四条队列，每条双缓冲，按原 dtype 存；
- work：fp32 工作区按"份数 × 4B"算：fp32 输入时 3 份（tmp/pat/zero），fp16/bf16 时 6 份（再加升精度的 g32/f32/acc 等，见 4.2 的缓冲表）；
- mask：`Compare` 的位掩码按 1 字节/元素预留（实际只需 1 bit，按 ops-math 惯例留宽）。

代入：fp32 每元素 $= 32 + 12 + 1 = 45$B；fp16 每元素 $= 16 + 24 + 1 = 41$B。可用 UB 取总量的 900‰（`kUbPermille = 900`，留 10% 给系统与零碎缓冲；kernel 头注释记录了 900 与 920 的真机对照——非单调，不再上调，这是实测调参不是拍脑袋）。910B 的 UB = 192 KiB，于是：

$$\text{ubTile}_{fp32} = \left\lfloor \frac{196608 \times 0.9}{45} \right\rfloor \text{ 向下取整到 256 的倍数} = 3840, \qquad \text{ubTile}_{fp16} = 4096$$

ubTile 是后面所有档位的 tile 上限基数。注意取整粒度 `kTileGran = 256` 个元素：tile 长度保持粗粒度对齐，后续除法都更干净。

### 3.4 五档模式：准入条件与 tileLen 公式

算术按顺序判定（先小档、再 0/1/2、最后在 mode 0 里择优升 4）：

**Small 档（mode 3）**——小张量专用，整份数据一两个 tile 就装完，走 4.8 的手工快路径。准入（新旧两套条件取或）：total ≤ 512 且 patternStep ≤ ubTile 且 inner 是 8 的倍数或 < 32（旧）；或 total ≤ 8192、channel ≤ 64、UB ≥ 20KB 且（channel == 1，或 inner 是 8 的倍数且 patternStep ≤ 256）（扩展）。tileLen 按"把 ceil(total/step) 个周期均分给各核"算（span），每核恰好拿整数个周期——这就是 host UT 注释"四个 48 元素权重周期分别由四个向量核处理"的由来。

**Mode 0（整周期档）**——patternStep ≤ ubTile 时：一个 tile 装 $k = \lfloor \text{ubTile} / \text{patternStep} \rfloor$ 个完整周期（$k$ 不超过总周期数），tileLen $= k \times$ patternStep。权重模板在 Init 时铺一次、所有 tile 共用（4.5），是小 inner、大 N 的最优档。分核以周期为单位均分。

**Mode 1（行合并档）**——patternStep > ubTile 但 inner ≤ ubTile 时：一个周期装不下，但一行装得下。tile 合并 $G$ 行，tileLen $= G \times$ inner。$G$ 必须取 $\text{unit} = \text{alignElem} / \gcd(\text{inner}, \text{alignElem})$ 的倍数（理由同 3.2：保证每个 tile 起点对齐），$G = \lfloor \text{ubTile}/\text{inner} \rfloor$ 向下取整到 unit 的倍数。每 tile 现场按行铺模板（4.6 的 BuildPatternRows）。若连一个 unit 的行数都装不下（$G <$ unit），降级 mode 2。

**Mode 2（行内切块档）**——inner > ubTile：一行都装不完，tile 只是一行的片段，tileLen $=$ ubTile。一个 tile 最多跨 2 个通道（片段长度 < 一行 + 起点偏移 < 一行，所以至多跨一个边界），权重退化为一两个标量（4.4 的 w0/w1 机制）。这是兜底档，任何 shape 都能走。

**Mode 4（预取档，kPrefetchMode）**——在 mode 0 的结果上再择优：要求 inner 的字节数 32B 对齐、channel ≤ 1024、按"4 输入槽 + 2 输出槽"的新预算重算的 prefetchTile ≥ 1024 且 ≥ 原 tileLen 的 70%、且每核至少有 4 个 prefetchTile 的活。满足才把 tileLen 换成 prefetchTile 并升 mode 4（kernel 走 4.9 的深流水）。本质：**预取要用更多队列槽位换重叠，槽位吃 UB → tile 变小；只有活足够多、tile 缩得不多时才划算**，三个门槛就是把这句话写成了不等式。

### 3.5 MakeSmallTiling：16 字节如何装下分工表

small 档用的是一个独立的紧凑结构（`static_assert` 锁死 16 字节）：

```cpp
struct PReluGradUpdateSmallTilingData {
    uint32_t total;        // 总元素数
    uint16_t inner;        // inner
    uint16_t channelNum;   // C
    uint16_t baseSpan;     // 每核保底跨度 = (units / coreNum) * step
    uint16_t extraCores;   // 前 extraCores 个核每核多拿一个 step
    uint16_t step;         // 分工粒度 = patternStep（channel==1 的扩展情形用 alignElem）
    uint16_t reserved;
};
```

其中 units $= \lceil \text{total} / \text{step} \rceil$。kernel 侧第 $k$ 核的起点与长度由 baseSpan/extraCores 推出（4.8）：前 extraCores 个核多拿一个 step，其余拿 baseSpan——这是"均分带余数"的标准打包法。

样本代入：units $= \lceil 192/48 \rceil = 4$，用核 4，baseSpan $= (4/4)\times48 = 48$，extraCores $= 4 \bmod 4 = 0$，step $= 48$。按小端序打包成两个 64 位字：低字 $=$ total | inner≪32 | C≪48 $= 192 + 8\times2^{32} + 6\times2^{48} = 1688884220002496$；高字 $=$ baseSpan | extraCores≪16 | step≪32 $= 48 + 48\times2^{32} = 206158430256$。**这两个数正是 host UT 里写死的期望字符串** `"1688884220002496 206158430256 "`——UT 不是在测玄学，它就是在逐字节核对这张 16 字节分工表；同时期望 tilingKey $= 4$（`SMALL_FP32`），用核 4（blockDim 虽不直接断言，但 baseSpan 的算式里含 coreNum=4）。下一节用实验把这笔账完整复算一遍。

### 3.6 实验 E-4：把 tiling 算术移植到 Python，与 UT 对拍 + 模式速查表

`CalcTilingFromDims` 是纯 C++（只有整数算术），可以逐行移植到 Python——移植本身就是一次审查：任何一行读不懂，说明文档还没讲清。移植后先对样本：输出 usedCores $= 4$、mode $= 3$、tileLen $= 48$，`MakeSmallTiling` 打包得 **1688884220002496 / 206158430256，与 host UT 期望逐位一致（MATCH）**。

再跑一组形状速查（UB 192KiB、40 核，真实输出）：

| shape | dtype | mode | 用核 | tileLen | inner | C | patternStep | 读法 |
|---|---|---|---|---|---|---|---|---|
| [4,6,8] | fp32 | 3 (small) | 4 | 48 | 8 | 6 | 48 | 样本：4 个周期 4 个核 |
| [4,6,8] | fp16 | 3 (small) | 4 | 48 | 8 | 6 | 48 | 同上，key 换 SMALL_FP16 |
| [2,8,7,9] | fp32 | 0 | 2 | 1008 | 63 | 8 | 504 | 只有 2 个周期 → 只用 2 核，tile 装下整份 |
| [1,65,1] | fp32 | 0 | 1 | 520 | 1 | 65 | 520 | **没走 small**：C=65 超过 small 的 64 通道上限 |
| [64,32,256] | fp32 | 1 | 40 | 3840 | 256 | 32 | 8192 | 周期 8192 > ubTile，每 tile 合并 15 行 |
| [2,4,100000] | fp32 | 2 | 40 | 3840 | 100000 | 4 | 400000 | 一行都装不完，行内切块 |
| [512,64,8] | fp32 | 0 | 40 | 3584 | 8 | 64 | 512 | 预取被拒：每核周期数 12 < 门槛 20 |
| [2048,64,8] | fp32 | **4** | 40 | 2560 | 8 | 64 | 512 | 活够多 → 升预取档，tile 按新预算缩到 2560 |
| [16,1024,8] | fp16 | 1 | 32 | 4096 | 8 | 1024 | 8192 | fp16 的 ubTile 是 4096；units=32 决定用核 32 |

这张表最值得记住的是 [1,65,1] 那行：它满足 small 的其它全部条件，仅仅因为 C = 65 > 64 就被挡在外面——**档位准入是合取（AND）关系，一个条件不过就整档不过**，读 tiling 代码时要逐个条件核对，不能凭"形状很小"的直觉。

## 第 4 章 · Kernel 剖析（945 行，逐层拆）

kernel 侧有两条执行路径：小张量走自由函数 `ProcessSmall`（手工排布 UB、无队列），其余走模板类 `PReluGradUpdate<T>`（队列 + 双缓冲 + 四种 runner）。入口先按 tiling key 分发。

### 4.1 入口分发：6 个 key 对应 6 个实例

`p_relu_grad_update.cpp` 的核函数按 `schMode` 编译期分发：

| key | 名字 | dtype | 结构 | 路径 |
|---|---|---|---|---|
| 0 | SCH_MODE_0 | fp16 | 通用 9 字段 | 类 `PReluGradUpdate<half>` |
| 1 | SCH_MODE_1 | fp32 | 通用 9 字段 | 类 `PReluGradUpdate<float>` |
| 2 | SCH_MODE_2 | bf16 | 通用 9 字段 | 类 `PReluGradUpdate<bfloat16_t>` |
| 3 | SMALL_FP16 | fp16 | 16B 紧凑 | `ProcessSmall<half>` |
| 4 | SMALL_FP32 | fp32 | 16B 紧凑 | `ProcessSmall<float>` |
| 5 | SMALL_BF16 | bf16 | 16B 紧凑 | `ProcessSmall<bfloat16_t>` |

`tiling_key.h` 用 `ASCENDC_TPL_UINT_DECL(schMode, 3, ...)` 声明这个模板参数（6 个取值需要 3 bit）。入口文件头注释记录了为什么 bf16 必须单独成一档：原骨架把 bf16 归进 half 分支——两者同为 2 字节，但指数/尾数切分完全不同，按 half 的位模式去算只会得到垃圾数据。**"字节数相同"不等于"编码相同"**，这是 dtype 处理的第一课。

还有一处保命注释（在 kernel 头文件里）：`p_relu_grad_update_tiling_key.h` 的 include 不能删——工具链靠扫描其中的 `ASCENDC_TPL_ARGS_DECL/SEL` 宏推导 kernel 的模板参数，删掉后生成的 wrapper 会用无模板实参方式调用入口，直接报 no matching function。这类"看起来没用其实是给工具链看的"代码，在昇腾工程里删之前必须先问一句"谁在读它"。

### 4.2 Init：缓冲清单与两个对齐决定

类路径的 `Init` 按 tiling 字段设好 GM 视图后，申请 UB 缓冲。先讲两个决定全局的对齐决定：

**决定一：tileLenA = tileLen 向上取整到 64 元素。** 真机上 `Compare`/`Select` 要求 count × sizeof(float) 是 256B 的整数倍（fp32 即 64 元素一组）。所以所有 UB 缓冲按 tileLenA 申请，多出来的尾部元素只参与计算、永不写出（`CopyOut` 按真实 len 截断）。这与 3.2 的 patternStep 是同一类手法：**硬件的对齐粒度高于数据本身时，宁可多算几个假元素，也不让任何一条指令的 count 不对齐**。

**决定二：权重窗口 winLen = C 向上取整到 64（上限 WIN_CAP = 1024）。** 权重在 Init 时就整窗搬进 UB 并升成 fp32 常驻（`wF32Buf`），后续按通道号标量读取（`GetW`）。窗口长度取 64 的倍数，是为了让搬运与 Cast 的 count 同样满足 256B 对齐；C 超过 1024 时窗口滑动（`LoadWeightWindow` 按窗口基址重搬），`GetW` 内部自动处理越窗。

缓冲清单（与 3.3 的预算一一对应）：四条双缓冲队列 inGQ/inFQ/outDQ/outUQ（预取模式换成 4.9 的专用队列）；fp32 工作区 tmpBuf（乘法中转）、patBuf（权重模板，额外 +32B——倍增复制时末块整块写会多探一点，预留出来）、zeroBuf（全 0 常量，Select 的一端要接它）；fp16/bf16 额外三份 g32Buf/f32Buf/accBuf（升精度与结果暂存，其中 f32Buf 在算完 f×g 后被 update 复用——省一份是一份）；maskBuf 每元素 1 字节；权重双缓冲 wRawBuf（原 dtype 中转）+ wF32Buf（fp32 常驻）。Init 末尾把 zeroBuf 填 0、调 `LoadWeightWindow(0)` 装好第一窗权重。

### 4.3 GetW 与权重窗口的同步细节

`GetW(c)` 是被标量流水调用的"查权重表"：c 先钳制到 $[0, C)$，落在当前窗口内就直接 `GetValue` 读 fp32 值；越窗才触发 `LoadWeightWindow` 重搬。重搬里的同步对值得逐对看，因为它示范了"谁写谁读就等哪一对"：

- fp32 路径：权重本身就是 fp32，`DataCopyPad` 直接写 wF32Buf，随后 `MTE2_S` 一对 Set/Wait——因为接下来读它的是**标量流水**（GetValue），要等的是"搬入 → 标量"这一对；
- fp16/bf16 路径：先 `DataCopyPad` 到 wRawBuf，`MTE2_V` 等搬入完成（接下来读它的是**向量流水**的 Cast），Cast 成 fp32 后再 `V_S` 一对——因为接下来读它的是标量流水。

同一份数据、两种 dtype，同步对完全不同，差别只来自"下一步谁读"。把这段与下篇 Span 专题里"屏障只点名两条流水"的纪律对照着看，是同一条原则的正反面教材。

### 4.4 ComputeTile：一块 tile 的计算全程（核心函数）

`ComputeTile(g, f, d, u, len, usePat, w0, w1, b)` 是四种 runner 共用的计算核心，逐段拆：

```cpp
cnt = alignUp(len, 64);                       // 计算长度（256B 约束，见 4.2）
if (sizeof(T) != 4) { Cast(gf, g); Cast(ff, f); }   // fp16/bf16 先升 fp32
if (loaded < cnt) Duplicate(ff[loaded], 0, cnt - loaded);  // 尾部假元素清零（防 NaN 污染 mask 外区域）
CompareScalar(mask, ff, 0, GT, cnt);          // mask = (f > 0)，NaN 恒 false
// —— 第一条乘法链：tmp = g * w（w 的来源三选一，见下）
// —— dx = Select(mask, gf, tmp)              // mask 真取 g，假取 g*w
// —— 第二条乘法链：tmp = f * g；update = Select(mask, zero, tmp)
// fp16/bf16：Cast(d, dx32, CAST_RINT); Cast(u, up32, CAST_RINT);
```

三个要点：

1. **系数构造三选一**（tmp = g·w 的 w 从哪来）：`usePat` 时 w 是 patBuf 里的整段权重模板，`Mul(tmp, gf, pat)` 一条向量乘；tile 不跨通道边界（`b >= len`）时 w 退化成一个标量，`Muls(tmp, gf, w0)` 一条标量乘；跨界时 w 是"前 b 个 w0、其余 w1"的两段常数——demo4 的核心改动在这里：先 `Duplicate(tmp, w1, live)` 整段铺 w1，再 `Duplicate(tmp, w0, b)` 把前 b 个覆盖成 w0，然后 `Mul(tmp, gf, tmp)`。两次 Duplicate 的目标都是 `tmp[0]`（天然 32B 对齐）、count 无对齐约束，所以**元素级精确**。它替代的是 V1.1 的旧做法（把边界向上取整到 64 再逐元素标量补丁）——旧做法在 $[b, b_A)$ 段会算错，CPU 对拍当场抓出两个用例 bad=100。这段历史是全包最值得记住的工程教训：**对齐切分不是唯一解；当对齐要求只来自"指令起点"时，换一个天然对齐的起点（tmp[0]）就能绕开它**。
2. **两个 Select 就是 1.3 的公式本体**：`Select(dx32, mask, gf, tmp)` 与 `Select(up32, mask, zero, tmp)`，mask 为真（f > 0）时分别取 gf 与 zero——与公式逐字对应。zeroBuf 在 Init 时填好全 0 常驻，不必每 tile 重造。
3. **CAST_RINT 的真机教训**：fp32 → bf16 的回舍必须写 `CAST_RINT`（就近偶舍入，与 numpy 一致）。头注释记录：910B（c220 内核）的 vconv 没有 `CAST_NONE` 的 f32→bf16 指令，模板能编译通过，但真机/仿真运行会直接 abort——**"编译过"与"跑得起来"之间隔着指令集**，这类坑只能靠真机或仿真暴露，CPU 对拍数值再对也发现不了。

`DoTile` 把 ComputeTile 包上队列收发：Alloc 两条输入队列 → CopyIn → EnQue → DeQue → ComputeTile → 输出 EnQue → DeQue → CopyIn 的对偶 CopyOut。`CopyIn/CopyOut` 内部按"偏移与长度是否 32B 对齐"二选一走 `DataCopy` 或 `DataCopyPad`——tile 起点已由 tiling 保证对齐，只有每核的尾巴 tile 可能不对齐，Pad 版就是为它准备的。

### 4.5 BuildPattern：模板只铺一个周期，其余倍增

mode 0 的权重模板 pat 长度 = tileLen（可达数千），但真实周期只有 patternLen。逐周期重复铺是浪费，V1.2 的做法分两步：

```cpp
// 对齐情形（inner*sizeof(T) 是 32B 倍数）：每通道一条 Duplicate，铺满一个真实周期
for (c = 0; c < C; ++c) Duplicate(pat[c*inner], GetW(c), inner);
// 倍增：把已有部分整体 ×1 复制到后面，直到 need
have = patternLen;
while (have < need) { n = min(have, need - have); Muls(pat[have], pat[0], 1.0, n); have += n; }
```

样本代入：tileLen = 192（V1.2 注释中的样本点）、C = 6：旧做法是"周期数 × C = 4 × 6 = 24 条小 Duplicate"，新做法是 6 条 Duplicate + 2 条 Muls 倍增（48 → 96 → 192），共 8 条。指令数从 $O(\text{周期数} \times C)$ 降到 $O(C + \log)$。还有一个细节：`need` 参数——模板只铺**本核真正用到的长度**（本核负责的元素数与 tileLen 取小），不再无脑铺满，这是 V1.2 注释点名的固定开销优化 A。

非对齐情形（inner 的字节数不是 32B 倍数，如 inner = 63 的 fp32）不能用 Duplicate（起点地址对不齐，真机会报对齐错误），改走标量铺：先用 `SetValue` 逐个铺满**一个对齐超级周期** patternStep，再同样倍增。V1.2 在这里修了第二个固定开销：循环改成"通道放外层、周期放内层"，`GetW` 只调 C 次（旧写法逐元素调，实测 GetW ≈ 55ns、SetValue ≈ 5ns；inner=1、C=65 时这一项从 520 次调用降到 65 次）。标量铺的绝对成本仍在（头注释给了数：约 34ns/元素），所以 4.6 还有一条绕开它的分流。

### 4.6 四个 runner：mode 如何变成循环

`Process` 先按 mode 把 [begin, end) 分给本核（公式见 4.7），再调对应 runner。四个 runner 的差别只在"权重从哪来"：

- **RunPattern（mode 0 与 mode 4 的非预取回退共用）**：进门先判断——非对齐且 inner ≥ `kRowTileMin`（32）时转 RunRowsScalar；否则 `BuildPattern(need)` 铺一次模板，循环里每个 tile 都 `DoTile(..., usePat=true)` 复用。
- **RunRows（mode 1）**：每个 tile 现场 `BuildPatternRows(本 tile 起始行, len)` 按行铺模板（tile 内容逐 tile 不同，没法预铺），再 DoTile 复用。同样先过 RunRowsScalar 的分流判断。
- **RunRowsScalar（V1.2 新增的分流）**：一个 tile = 一个通道（或通道内的一段），权重就是一个标量，`DoTile(..., w0=w, b=len)` 直接走 4.4 的单标量 Muls 路径——**完全不建模板**，从根上绕开非对齐 inner 的标量铺模板成本。启用条件是"非对齐 && inner ≥ 32"：inner 太小时一个通道只有几十字节，tile 会碎成大量小 DMA，得不偿失（阈值的来历写在常量注释里）。头注释给了它救回来的量级：$[2,8,7,9]$ 这类非对齐 shape 曾被标量铺拖到 22.7µs 级别。
- **RunFlat（mode 2）**：逐 tile 算它落在哪个通道：`row = pos / inner`，`c0 = row % C`，`b = (row+1)*inner - pos`（距下一通道边界的元素数）。不跨界则 w1 = w0、b = len；跨界则取下一个通道的 w1。把 (w0, w1, b) 交给 DoTile——正是 4.4 第三种系数路径的输入。注意取权重下标用的是 1.3 的公式 $c(i) = \lfloor i/\text{inner} \rfloor \bmod C$，在这里以增量形式出现。

### 4.7 Process 的分核公式（按 mode 分四套）

| mode | 分核单位 | 本核区间 |
|---|---|---|
| 4（预取） | patternStep（周期） | periods 均分：base = periods/blockNum，前 extra 个核 +1；begin = firstPeriod × patternStep，end 截断到 totalNum |
| 0 | patternStep | perCore = ceil(periods / blockNum) 个周期；begin = coreIdx × perCore × patternStep |
| 1 | 行（向上取整到 rowGroup 的倍数） | rowsPerCore 对齐到 rowGroup 后 × inner |
| 2 / small 外 | tileLen | perCore 向上取整到 tileLen 的倍数，平铺 |

四套公式的共同纪律：**分核边界必须落在 tiling 的对齐单位上**（周期/行组/tile），任何一核的起点因此天然 32B 对齐，核内只有尾巴需要 Pad 处理。small 档的分核不在这里——它在 3.5 的 16 字节结构里，由 ProcessSmall 自己解（见 4.8）。

### 4.8 ProcessSmall：小张量的手工快路径

small 档不用类、不用队列：整个 UB 按**编译期算好的固定偏移**手工切块（grads/features/dx/update 各占 `raw = 512 × sizeof(T)`，其后依次是权重原 dtype、权重 fp32、pat、tmp、zero、mask、product），并用一条 `static_assert` 在编译期锁死总用量 ≤ 20KB（`kSmallUbBytes`）。没有队列调度开销、没有 Alloc/Free，只剩搬运与计算本身——小张量拼的就是固定开销，这与 StridedSliceGrad 小点位"固定开销主导"是同一种物理。

本核区间由 3.5 的打包字段解出：`begin = baseSpan × core + min(core, extraCores) × step`，`span = baseSpan + (core < extraCores ? step : 0)`，len 再与 total 截断。注释点题："每个核恰好拥有整数个完整对齐周期（除最后一核的尾巴），且缓冲不跨 tile 复用，所以只需要前向交接同步"——手工同步只有三处 `SmallSync`/SetFlag/WaitFlag，都是成对的单向依赖。

权重有三种套法，按形状选：

1. **brcb 路径**（channel > 1 且 inner == 8）：fp32 下一个通道恰好 8 个元素 = 一个 32B 数据块，用 `Brcb` 指令把每通道一个权重广播成整块，再整块复制扩展——为最高频的小形状准备的专用快道；
2. **direct 路径**（channel > 1 且 inner == 1 且 len ≤ channel）：每元素一个通道，权重向量本身就是模板，`Mul` 直接用 wf；
3. **标量模板路径**（其余）：与 4.5 同构——inner 对齐时逐通道 Duplicate 铺一个周期再倍增（注释："只重复活的部分"）；不对齐时逐元素 SetValue；channel == 1 时退化成单个标量 `Muls`。

计算尾段还有一条分流：`len ≤ 64` 时走 SPR 快路径——`Compare` 直接把谓词写进 SPR 寄存器、两条 `Select` 用 `VSEL_CMPMASK_SPR` 消费它（省去 mask 在 UB 里的落盘与重读）；len 更长才走 maskBuf 的常规路径。两条路径的 Select 语义与 4.4 完全一致，只是 mask 的载体不同。最后 `V_MTE3` 同步后两条 `SmallStore` 写出，`PipeBarrier<PIPE_ALL>` 收尾——因为这里没有后续 tile 要保护，一道全屏障的成本可以接受（与 Span 专题里"循环内忌用 PIPE_ALL"不矛盾：那里的成本来自每轮迭代都要付，这里整个核只付一次）。

### 4.9 Prefetch 模式：包名 prefetch4 与 startup_AB 的正身

mode 4 的 kernel 实现是 `RunPrefetch`，队列结构与普通路径完全不同：

- 输入队列 `prefetchInQ` 深度 **4 槽**，每槽同时装 grads 与 features 两份数据（槽内偏移 tileLenA 处是 features）——两份输入共用一个槽位生命周期，Alloc/EnQue/DeQue 各省一半；
- 输出队列 `prefetchOutQ` 在 Init 时按 2 槽申请（`kPrefetchOutputSlots`），同样每槽装 dx + update 两份；但主循环对输出是"算完一块立即写出一块"，同时只占用 1 槽（队列的类型声明也是 1）——深流水只做在输入侧，因为要藏的是搬入延迟（见注意事项 4）；
- `PREFETCH_DISTANCE = 4 - 1 = 3`：主循环开始前先预发 **3 个 tile** 的搬运（prime），之后每轮"再发一个 tile → 取最旧的输入算 → 写出"，输入搬运始终跑在计算前面 3 个 tile。

主循环里藏着一处教科书级的启动优化：`BuildPattern`（铺权重模板，纯计算/标量活）被安排在 prime 之后、第一次 DeQue 之前——**模板铺设的时间正好被前 3 个 tile 的 DMA 飞行时间盖住**，启动阶段不额外付一分钱。这就是包名 `startup` 的所指：在稳态流水之外，专门把"开局那一段没有重叠的固定开销"也压掉。

至于 `AB`：tiling 算术里留了一句注释——"Both experiment builds use the four-slot UB budget for identical tiling"（两个实验构建都用四槽的 UB 预算算 tiling，保证 tiling 完全相同）。也就是说 A/B 两个构建的**唯一变量是 kernel 调度本身**（是否启用预取流水），tiling 被刻意冻结成同一套数字，这样测出来的差值才能干净地归因于预取。包内没有记录哪一版是 A、哪一版是 B 以及各自的真机数字——这一点只能等你的提交记录来补，本文不猜。

把 4.9 与下篇 Span 专题对照：预取模式就是"解法 1（迟等待/前看）+ 解法 3（多 DMA 在飞）"在一个规则算子上的工业化落地——区别只在 Span 里地址要运行时才知道，而这里地址是规则的，所以预取可以做满 4 槽。

## 第 5 章 · 实验汇总（全部真实运行）

| 实验 | 内容 | 结果 |
|---|---|---|
| E-1 | 1.4 的手算例喂 `reference.impl` | dx/update 与手算逐格一致；f=0 走 ≤0 分支、update = 0 已断言 |
| E-2 | 边界探针：f = NaN / −2 / 5（g=3, w=0.25） | dx = 0.75 / 0.75 / 3.0；update = NaN / −6 / 0，与 1.5 的推导一致 |
| E-3 | bf16 直接乘 vs fp32 算后舍入（20 万样本） | 最大相对误差 **1.04%** ≫ rtol 1e-4 → 1.6 的 fp32 计算是硬性要求 |
| E-4 | tiling 算术 Python 移植 vs host UT | 打包字 **1688884220002496 / 206158430256 逐位 MATCH**；9 个形状的模式速查表见 3.6 |
| E-5 | `sample.py generate` + 拷贝 golden 为 output 后 `verify`，再独立重算 | verify 输出 PASS（dx/update 各 192/192）；独立按公式重算的 dx 与 golden 逐位相同 |

E-5 的一条样本行供肉眼核对（通道 0，w[0] 由数据决定）：features 首行前四个是 $[-3.77,\ 3.31,\ -3.47,\ -3.21]$，对应 update $= [-10.33,\ 0,\ -12.43,\ -6.33]$——正数位置 update 恒 0、负数位置 update $= f \times g$，肉眼可验。

没在这里跑的：host/kernel UT 需要 CANN 工具链与 tikicpulib，本机没有；kernel 的真机正确性以头注释的"910B3 真机 16 用例逐位精确"为准，那是作者的记录、不是本文的复测。

## 第 6 章 · 本章要点、常见误解与注意事项

**要点**

- 公式只有两行：dx 在 $f>0$ 取 $g$、否则取 $w_c g$；update 在 $f>0$ 取 0、否则取 $f g$。全包 1400 多行代码都是在为这两行做三件事：把 $w_c$ 高效地对上号、把数据对齐地搬进 UB、把流水排满。
- 对上号的钥匙是 $c(i) = \lfloor i/\text{inner} \rfloor \bmod C$ 与它的周期 patternLen；tiling 的五档模式（small/0/1/2/4）是同一种周期在不同尺寸关系下的五种套法。
- 对齐是一条贯穿全包的暗线：patternStep 的 lcm、tileLenA 的 64 元素、winLen 的 64 倍数、CopyIn/Out 的 Pad 回退——每一处都是在满足"32B / 256B"这两把硬件尺子。
- 精度策略一句话：原 dtype 只管搬运与最终舍入（CAST_RINT），计算全程 fp32。

**常见误解**

- "update 应该是 $[C]$"——那是 aclnn/教科书语义；本题对齐内置 TBE，update 与输入同形、不求和（1.3）。
- "weights 按 numpy 默认右对齐广播"——错，它整形成 $[1, C, 1, \dots]$，对齐的是第 1 维（1.3）。
- "形状小就一定走 small 档"——错，准入是合取条件，$[1,65,1]$ 只因 C = 65 > 64 就落到 mode 0（3.6）。
- "bf16 和 fp16 都是 2 字节，可以共用一条路径"——编码完全不同，必须分开实例化（4.1）；且 f32→bf16 的 Cast 写错模式能编译、跑不起来（4.4）。
- "模板铺满整个 tile 才安全"——V1.2 的结论相反：只铺本核用到的长度（need），多铺的是纯固定开销（4.5）。

**注意事项（读代码时发现的小出入，记录备查）**

1. `tiling_key.h` 的头注释说模板参数位宽"由 1bit 改 2bit"，但代码里 `ASCENDC_TPL_UINT_DECL(schMode, 3, ...)` 用的是 3 bit——6 个 key（0–5）本来就需要 3 bit，**代码是对的，注释是旧的**。以代码为准。
2. 文件头注释的"状态"字段来自不同轮次：host 三个文件与 tiling_data.h 写"待编译/待 CPU 验证/待真机"，kernel 头却写"910B3 真机 16 用例逐位精确；等 A/B"。判断真机状态时以 kernel 头（V1.2）的记录为准，host 文件的注释是没同步更新的旧状态。
3. README 说"kernel 为空时输出校验失败是正常现象"——那是骨架阶段的说明，本包 kernel 非空，不适用。
4. `prefetchOutQ` 的类型声明是 `TQue<VECOUT, 1>`，Init 却按 `PREFETCH_OUTPUT_SLOTS = 2` 申请缓冲。按主循环的实际用法（输出算完立即写出、同时只有一份在手）1 槽即够用，多申请的那一份是闲置的——功能上无害，但声明与申请不一致，改队列深度时要两处一起改，别只改一处。

## 附录 A · 全部实验复现清单（命令 + 真实预期输出摘要）

| 实验 | 命令 | 你应该看到（真实） |
|---|---|---|
| E-1/E-2 | 在 `samples/` 目录用 Python 调 `reference.impl` 喂 1.4 与 1.5 的数据 | E-1 的 dx/update 两张表与手算一致；E-2 得 dx 0.75/0.75/3.0、update NaN/−6/0 |
| E-3 | numpy 随机 20 万样本，bf16 逐 op 舍入 vs fp32 后舍入 | 最大相对误差约 1.04% |
| E-4 | 按第 3 章公式把 `CalcTilingFromDims`/`MakeSmallTiling` 移植到 Python，喂样本 shape 与 9 个速查 shape | 样本打包字 1688884220002496 / 206158430256 与 UT 期望一致；速查表同 3.6 |
| E-5 | `python3 sample.py generate` → 把 `golden/` 拷到 `output/` → `python3 sample.py verify` | `PASS: dx.bin, mismatched=0/192`、`PASS: update.bin, mismatched=0/192`、`PASSED` |

## 附录 B · 练习题（附完整解答，只围绕本题）

**题 1**：shape $[2, 3, 5]$、fp32，求 inner、patternLen、patternStep，并判断每个元素用的权重下标序列。
解：inner $= 5$，patternLen $= 15$，alignElem $= 8$，$\gcd(15, 8) = 1$ → patternStep $= 120$。下标序列是每 5 个元素换一个通道：0×5, 1×5, 2×5, 0×5, …（以 15 为周期）。

**题 2**：shape $[8, 128, 16]$、fp32，用第 3 章的算术判断它走哪一档、tileLen 多少。
解：total $= 16384$ > 8192 不是 small；inner $= 16$，patternLen $= 2048$，$\gcd(2048, 8) = 8$ → patternStep $= 2048 \le$ ubTile 3840 → mode 0；$k = \lfloor 3840/2048 \rfloor = 1$，tileLen $= 2048$。预取检查：inner 字节数 $16 \times 4 = 64$，32B 对齐 ✓，但用核数先被周期数钳到 8，每核周期数 $= 8 / 8 = 1 <$ 门槛 $4 \times 1$ → 不升 mode 4，用核数 = 周期数 8（实验 E-4 移植复核一致）。

**题 3**：为什么 $[1, 65, 1]$ 不走 small 档？它最终走哪档、tileLen 多少？
解：small 扩展档要求 channel ≤ 64，C = 65 只超 1 个也被拒（合取条件）。patternLen $= 65$，patternStep $= 520 >$ total $= 65$，走 mode 0，tileLen $= 520$（一个 tile 装下整份还多），只用 1 个核（实验 E-4 实测行）。

**题 4**：某 tile 起点 pos $= 100$，inner $= 63$，C $= 8$，tile 长度 200。RunFlat 会给出怎样的 (w0, w1, b)？
解：row $= \lfloor 100/63 \rfloor = 1$，c0 $= 1$；b $= 2 \times 63 - 100 = 26 <$ len → 跨界：w0 $= w[1]$，w1 $= w[2]$，b $= 26$。ComputeTile 先整段铺 w1、再把前 26 个覆盖成 w0。
