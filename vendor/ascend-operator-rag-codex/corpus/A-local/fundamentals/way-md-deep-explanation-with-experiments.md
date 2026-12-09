# Way.md 逐节精讲（超详细版）

## 只讲 Way.md 一份文件：顺着原文每一节、每一段代码往下拆，并把 v1.0 实验包里的实验直接拆开放进对应章节

> **本文档的组织方式（先说清，避免读乱）**
> 1. **主线只跟 Way.md 走**：章节顺序、节标题、代码出现的先后，全部与 Way.md 原文一一对应。Way.md 分四大节：① 编译器 ABI 层面（3 个问题）② 硬件微架构：Bank Conflict ③ 运行时系统：Hook CANN Runtime ④ 数值计算：分块 Softmax；文末有一张总效果表和"四项技术突破"总结，本文也逐行、逐项拆。
> 2. **实验直接嵌入**：v1.0 压缩包里的三个可运行实验——`ascend_profiler.py`、`bank_conflict_eliminator.cpp`、`llama2_optimizer.py`——不再单独成章，而是**拆开后放进它们对应的 Way.md 章节里**（映射见下表）。凡是 Way.md 没有对应实验包文件的地方（如汇编、Hook），本文用普通 CPU 电脑**真做了一个同机制的小实验**并把真实输出嵌进来，保证每一节都有"能动手、能看到结果"的部分。
> 3. **所有实验输出都是真的**：标注「实验 D-数字」的内容，是 2026-11-16 在普通电脑（无昇腾芯片）上实际运行得到的输出，原样粘贴；标注「原文宣称」的数字，是 Way.md 或实验包文档里写了、但无法在此环境验证的，按估计值对待。
> 4. **讲解深度约定**：每段原文代码都做逐行拆解——这一行是什么语法、变量是什么单位、为什么要写它、删掉会怎样。每个公式都给"直觉 → 推导 → 数字代入 → 再验算一遍"。初学者缺的基础概念，在用到前一节就地补齐（标为「补给」），不假设你学过。

## 实验映射表：压缩包的每个实验被拆到了哪一章

| 实验编号 | 来源 | 拆到哪一章 | 拆解内容 |
|---|---|---|---|
| D-1 | 用 objdump 反汇编实验包的 `bank_conflict_eliminator.cpp` 编译产物 | 第 1 章（问题 1） | 真实汇编清单逐行读：循环、取模、除以 32 变移位 |
| D-2 | Python 模拟 Way.md 的 NCHW/NHWC Stride 计算 | 第 2 章（问题 2） | 两种布局的偏移量对照输出 |
| D-3 | Python 建模 Atomic vs 两阶段归约的串行步数 | 第 3 章（问题 3） | 4–64 核的耗时单位对照表 |
| D-4 | 实验包 `bank_conflict_eliminator.cpp` 本体 | 第 4 章（第二节） | 全代码标注、编译报错与修复、原案例 + 扩展步长表、生成文件、96.9% 的来源 |
| D-5 | CPU 上用 LD_PRELOAD Hook 一个自制库函数 | 第 5 章（第三节） | 与 Way.md 完全同机制的最小 Hook 实验，含真实输出 |
| D-6 | Python 模拟 WorkspacePool 的复用过程 | 第 5 章（第三节） | 逐个算子的分配/复用轨迹，56 MB → 24 MB 的账 |
| D-7 | 实际运行 Way.md 自己给的 Softmax 精度测试 | 第 6 章（第四节） | FP16 朴素版 vs 稳定版：NaN 计数与误差的真实输出 |
| D-8 | 实验包 `ascend_profiler.py` 本体 | 第 8 章（突破 2） | Roofline 工具标注、运行输出、三组手算 |
| D-9 | 实验包 `llama2_optimizer.py` 的 stage2 | 第 8 章（突破 3） | Flash Attention 示意代码与 Way.md 分块 Softmax 的对照 |
| D-10 | 实验包 `llama2_optimizer.py` 的 stage4 | 第 8 章（突破 4） | 4D Tiling 参数的容量验算 |

---

# 第 0 章 · 先用十分钟看懂 Way.md 的全貌

## 0.1 Way.md 在整套材料里的位置

Way.md 的标题是《专家级技术详解（对标图片难度）》，它的写法是"**按问题组织**"：每一节先摆一个具体的坑（编译器生成低效指令、Layout 被自动转换、Atomic 退化……），再给一个绕过它的技巧。它和实验包的关系是：实验包提供三个**可运行的工具/案例**，Way.md 提供**工具之外的专家手法**——有些手法（Bank Conflict）在两边都有，正好可以对照着学；有些手法（手写汇编、Hook）只在 Way.md 里出现，实验包里没有对应代码，本文就用 CPU 小实验补上同机制的演示。

## 0.2 Way.md 的四层结构（先建立地图）

| Way.md 的节 | 层 | 一句话本质 | 对应本文 |
|---|---|---|---|
| 一、编译器 ABI 层面 | 软件最底层 | 编译器/运行时"不知道你的意图"，只能保守干活；把意图显式给它，冗余就消失 | 第 1–3 章 |
| 二、硬件微架构适配 | 硬件层 | UB 的 Bank 划分是死的，访问模式撞上它就排队；改访问模式去迁就它 | 第 4 章 |
| 三、运行时系统 | 系统层 | 默认的内存分配策略不懂你的算子生命周期；用 Hook 换一个懂的 | 第 5 章 |
| 四、数值计算 | 算法层 | FP16 的数值范围装不下 exp 的野蛮增长；用数学恒等式绕开 | 第 6 章 |

请注意第一节的三个问题（汇编、Layout、Atomic）表面上毫无关系，但 Way.md 把它们放在同一节，是因为它们共享同一个"病根"——原文反复用"类似图中……"的句式暗示的正是这一点：**问题不在算错了，而在信息没给够 / 语义用错了地方**。读每一节时都问一句"这里缺的是哪一条信息"，就能把四节串成一条线。

## 0.3 读 Way.md 代码的三个预备知识（只补最必要的）

1. **`__aicore__`**：昇腾的标记，意思是"这个函数在 AI Core（芯片的计算核）上运行"，相当于 CUDA 里的 `__global__`。看到它就知道：这段代码不是在普通 CPU 上跑的。
2. **`LocalTensor` 与 `GlobalTensor`**：前者是核内高速缓冲（UB，"案板"）里的数据，后者是显存（HBM，"仓库"）里的数据。Way.md 的代码里，凡是涉及这两个类型的，都在讲"数据住在哪一级、搬不搬"。
3. **周期（cycle）**：芯片时钟跳一下叫一个周期。主频约 1.8 GHz 的芯片，1 秒跳 18 亿下，1 个周期约 0.56 纳秒。原文说一条指令"延迟 2 cycles、省 5 cycles"，就是在数这个。算子总耗时 = 周期数 ÷ 主频，所以抠周期就是抠时间。

---

# 第 1 章 · 问题 1：CANN 编译器生成低效指令序列（反汇编与手写汇编）

对应 Way.md 第一节"问题 1"。原文的叙事是：编译器生成的向量加法指令序列里混了多余的类型转换和寄存器搬移 → 用反汇编发现它 → 查指令手册确认有融合指令 → 用内联汇编手写替代 → 再反汇编验证。本章先把每个名词补齐，再逐行拆原文代码，再用实验 D-1 真刀真枪地反汇编一次。

## 1.1 补给：从源代码到指令，中间发生了什么

- **源代码**：你写的 `.cpp`，给人看的。
- **编译器**：把源代码翻译成机器指令的程序。翻译时它要在"通用、安全"和"极致、冒险"之间取舍，默认偏保守——这是"编译器生成低效序列"的根本原因，不是编译器"笨"，而是它不知道你的数据永远是某种类型、某种对齐，只能按最稳妥的路线生成。
- **目标文件（.o）**：编译的产物，二进制，里面是机器指令 + 符号表（函数名到地址的对照）。
- **指令**：芯片能执行的最小动作，如"vadd：把两个向量寄存器的数逐个相加"。每条指令有两个性能参数：**延迟**（发射后多久结果可用）和**吞吐**（每周期能发射几条）。一串首尾相接、互相依赖的指令，总时间约等于延迟之和——所以删掉关键路径上的一条转换指令，就是实打实地省下它的延迟。
- **寄存器**：计算单元内部最快的存储格子，指令只能直接操作寄存器里的数据。`v0、v1、v2` 是向量寄存器的名字；`r0` 是标量寄存器。数据在寄存器之间倒手（`vmov`）本身不产生任何计算成果，纯属搬运。
- **反汇编**：把 .o 里的二进制指令翻译回可读文本的过程，工具是 `objdump`。它回答的问题是："编译器**实际**生成了什么"，而不是"我**以为**它生成了什么"。优化的第一手证据永远来自反汇编和 Profiling，而不是来自读源代码的想象。
- **内联汇编**：在 C/C++ 源码里直接嵌入汇编指令，绕过编译器的代码生成，自己指定用哪条指令。代价是可读性、可移植性、维护性全线下降，所以它是最后一招（见 1.5 的纪律）。

## 1.2 原文的"低效序列"逐条拆解

原文给的反汇编片段（示意）：

```
vadd.f16  v0, v1, v2    ; 单精度向量加法
vcvt.f32  v0, v0        ; 多余的类型转换！
vmov      r0, v0        ; 低效的寄存器搬移
```

逐条读：
1. `vadd.f16 v0, v1, v2`：把 v1、v2 两个向量寄存器里的 FP16 数逐元素相加，结果放 v0。`.f16` 是数据类型后缀。注释里"单精度"三字是笔误（f16 是半精度），读时以指令后缀为准。
2. `vcvt.f32 v0, v0`：把 v0 里的数从低精度转换成 FP32。如果后续计算根本不需要 FP32，这条就是纯浪费：占一个发射槽、在关键路径上加一段转换延迟，还可能让后面的指令等它。**为什么编译器会生成它**：通常是源代码里发生了隐式类型提升（比如把 FP16 结果赋给 FP32 变量、或与 FP32 常量运算），编译器只能忠实地插入转换。病根在源码的类型信息，不在编译器——这正是第 0 章说的"信息没给够"。
3. `vmov r0, v0`：把向量寄存器的结果搬到标量寄存器。若这个搬运只是为了"中转"，同样是无用功。

三条里只有第一条在干正事。原文的优化目标就是把序列收成"一条融合指令干完"，并声称融合指令延迟 2 周期、比分离指令少 5 周期——量级上合理（一条转换指令的延迟就是几个周期），具体数字以目标芯片的指令手册为准，不要跨型号引用。

## 1.3 原文的"高效版"代码逐行拆解

先看慢版（原文的 ❌）：

```cpp
__aicore__ void SlowVectorAdd(LocalTensor<half> out,
                               LocalTensor<half> a,
                               LocalTensor<half> b) {
    Add(out, a, b, 1024);  // 编译器生成 3 条指令
}
```

- `__aicore__`：在 AI Core 上跑（→ 0.3）。
- `LocalTensor<half>`：UB 里的 FP16 张量。`half` 就是 FP16 的类型名。
- `Add(out, a, b, 1024)`：Ascend C 的向量加法接口，算 1024 个元素。这一行本身没错——"慢"不在这行代码，而在它被编译成的指令序列。**这是本节最重要的观念：源码的一行 ≠ 一条指令；评价快慢要看编译产物，不要看源码行数。**

再看快版（原文的 ✅，内联汇编）：

```cpp
__aicore__ void FastVectorAdd(LocalTensor<half> out,
                               LocalTensor<half> a,
                               LocalTensor<half> b) {
    uint64_t out_addr = out.GetPhyAddr();
    uint64_t a_addr = a.GetPhyAddr();
    uint64_t b_addr = b.GetPhyAddr();

    __asm__ volatile(
        "vadd.f16.fma  %[out], %[a], %[b], #1024 \n\t"
        : [out] "=m" (*(half*)out_addr)
        : [a] "m" (*(half*)a_addr),
          [b] "m" (*(half*)b_addr)
        : "v0", "v1", "v2"  // Clobber list
    );
}
```

逐行拆（内联汇编的语法对初学者最劝退，一块一块来）：
1. `GetPhyAddr()`：取张量在 UB 里的物理地址。内联汇编不认识 `LocalTensor` 这种高级类型，只认地址和内存，所以先把"张量"降维成"一个 64 位地址数字"。
2. `__asm__ volatile(...)`：GCC 风格内联汇编的入口。`volatile` 在这里的意思是"编译器不许把这段汇编挪走、合并或删掉"——因为编译器看不懂汇编的副作用，只能靠这个关键字保住它。
3. 汇编模板字符串 `"vadd.f16.fma %[out], %[a], %[b], #1024 \n\t"`：真正的指令文本。`%[out]` 等是占位符，编译时被替换成对应的操作数；`#1024` 是立即数（元素个数）；`\n\t` 是换行加缩进，纯排版。指令名 `vadd.f16.fma` 是原文示意的名字（意为"带融合乘加语义的 FP16 向量加"），**未在公开昇腾指令文档中确认存在**，理解意图即可：一条指令完成加法且不产生中间转换。
4. 输出操作数段 `: [out] "=m" (*(half*)out_addr)`：冒号后声明"这段汇编会写哪块内存"。`[out]` 是占位符名字；`"=m"` 里 `=` 表示只写、`m` 表示这是一个内存操作数；`(*(half*)out_addr)` 是把地址强转成"一个 half 变量"交给汇编去写。
5. 输入操作数段 `: [a] "m" (...), [b] "m" (...)`：同理，声明只读的输入内存。
6. Clobber（破坏）列表 `: "v0", "v1", "v2"`：告诉编译器"这段汇编会动用这三个寄存器，你别把重要数据放在里面过冬"。漏写 clobber 是内联汇编最常见的隐蔽 bug 来源：程序不报错、结果偶尔错。
7. **整体评价**：这段代码的教学价值在结构（取地址 → 模板 → 约束 → clobber），不在可编译性。真实昇腾开发中内联汇编的语法、可用指令与官方推荐路径都以 CANN 文档为准；99% 的场景应先用 Ascend C 官方接口 + 编译选项解决，把手写汇编留给"Profiling 已证明某序列是瓶颈、且接口无法表达"的场合。

## 1.4 原文的四步工作流逐条拆解

```
ascendc-compiler -c slow_kernel.cpp -o slow.o      # ① 只编译，产出目标文件
aarch64-linux-gnu-objdump -d slow.o > slow.asm     # ② 反汇编成文本
grep -A 5 "vadd" slow.asm                          # ③ 搜可疑指令，连带看后 5 行
ascendc-compiler -S fast_kernel.cpp -o fast.s      # ④ 改完后输出汇编，与旧版 diff 对比
```

- ① `-c` = compile only（不链接成完整程序）；`-o` = 指定输出文件名。
- ② 工具名带 `aarch64-linux-gnu-` 前缀，是因为昇腾的目标是 ARM 架构，要用交叉工具链的 objdump；`-d` = disassemble（反汇编代码段）；`>` 把屏幕输出重定向进文件。
- ③ `grep -A 5`：搜到含 vadd 的行后，再多显示后面 5 行——因为要看的是"vadd 后面跟了什么"，序列问题必须连着上下文看。
- ④ `-S` = 输出汇编源文件（.s）而不是目标文件；与 ② 的区别是：② 是对已编译产物做逆向，④ 是让编译器直接把"打算生成的汇编"写出来。两者对比着看，再 `diff slow.asm fast.s` 数指令条数、看转换指令是否消失——**验证闭环到此才算完成：改之前先有证据，改之后再拿证据**。

## 1.5 实验 D-1：亲手反汇编一次（用实验包的 BCE 程序，真实输出）

实验包里没有现成的汇编实验，但它的 `bank_conflict_eliminator.cpp` 正好可以当反汇编的练习对象——我们把它的 `gcd` 函数编译出来、反汇编、逐行读。普通电脑是 x86 架构，指令长得和昇腾（ARM）不同，但**读汇编的方法完全一样**：找循环、找函数调用、找算术指令。

**第一步：以 -O0（不优化）编译并反汇编 gcd 函数。真实输出（节选）：**

```
<_ZN20BankConflictAnalyzer3gcdEii>:     ← 这是函数名被"名字修饰"后的样子，
    push   %rbp                            解码后就是 BankConflictAnalyzer::gcd(int,int)
    mov    %rsp,%rbp                       ← 建立栈帧（函数的"工作台"），细节可跳过
    jmp    140c                            ← 先跳到循环判断处（while 的标准形态）
  循环体:
    mov    -0x20(%rbp),%eax                ← 把 b 读进 eax
    mov    %eax,-0x4(%rbp)                 ← temp = b
    mov    -0x1c(%rbp),%eax                ← 把 a 读进 eax
    cltd                                   ← 为除法做符号扩展（准备工作）
    idivl  -0x20(%rbp)                     ← 有符号除法：商→eax，余数→edx ★ a % b 就在这里
    mov    %edx,-0x20(%rbp)                ← b = a % b（把余数存回 b 的位置）
    mov    -0x4(%rbp),%eax                 ← 把 temp 读回来
    mov    %eax,-0x1c(%rbp)                ← a = temp
  循环判断:
    cmpl   $0x0,-0x20(%rbp)                ← 比较 b 与 0
    jne    循环体                          ← b != 0 就跳回循环体 ★ while (b != 0)
    mov    -0x1c(%rbp),%eax                ← 把 a 放进返回值寄存器 eax
    pop    %rbp
    ret                                    ← 返回
```

逐点对照源码（`while (b != 0) { temp = b; b = a % b; a = temp; } return a;`）：汇编里能一一找到 temp 的暂存、`idivl` 产生的余数（x86 约定余数放在 edx）、`cmpl + jne` 组成的循环判断。**读汇编的第一课就成立了：高级语言的一行循环，在汇编里是一组"比较 + 跳转 + 算术"的展开形态。**

**第二步：看调用方 analyze_conflict 的汇编，有两个惊喜。真实输出（节选）：**

```
    imul   -0x20(%rbp),%eax        ← 乘法：byte_stride = stride * element_size
    ...
    sar    $0x5,%eax               ← 算术右移 5 位 ★ 这就是 bank_stride = byte_stride / 32
    ...
    mov    $0x20,%edx              ← 0x20 = 32，作为参数传给 gcd
    call   <...gcd...>             ← 调用 gcd(bank_stride, 32)
```

- 惊喜一：**除以 32 被编译成了右移 5 位**。因为 $32 = 2^5$，二进制右移 5 位恰好等于除以 32（向下取整），而移位比除法快得多。编译器主动做了这个替换——这是"编译器其实很聪明"的证据，也解释了为什么手写汇编前必须先反汇编看清楚：你以为的低效，可能编译器已经优化掉了；真正的低效，藏在你没看的地方。
- 惊喜二：**以 -O2（开优化）重新编译后，再 grep 就找不到 gcd 函数了**——它被**内联**进了调用方（函数太小，直接把函数体展开到调用处，省掉 call 的开销）。这解释了优化版二进制"函数消失"的常见现象，也提醒：反汇编时找不到某函数，先想想是不是被内联了，不要急着下"代码没编进去"的结论。

**本实验的结论**（对应原文的方法论）：反汇编不是专家的玄学，就是"编译 → objdump → 对照源码逐行认"三步。原文流程里面向昇腾的命令（ascendc-compiler、aarch64 objdump）换成你手边的工具链（g++、objdump）就能完整练一遍，方法一模一样。

## 1.6 本章要点与常见误解

- 源码行数 ≠ 指令数；快慢看编译产物，不看源码观感。
- 多余转换的病根多在源码的隐式类型提升，先改源码类型、再考虑汇编。
- 编译器会做移位代除、内联小函数等优化；手写汇编前先反汇编确认瓶颈真实存在。
- 内联汇编四要素：模板、输出约束、输入约束、clobber 列表；漏 clobber 会埋隐蔽 bug。
- 原文的指令名与汇编代码是示意，昇腾侧以官方文档为准。

---

# 第 2 章 · 问题 2：Tensor Layout 隐式转换（显式 Stride 与零拷贝）

对应 Way.md 第一节"问题 2"。原文的叙事是：Host 数据是 NHWC、算子期望 NCHW 时，框架会偷偷插入一次格式转换（纯搬运）→ 对策是创建张量时自己算好 Stride、把 Format 标成 UNDEFINED，让框架无从转换、按你的排布直接读。本章先把 Layout/Stride 的数学补到能手算，再逐行拆原文函数，再用实验 D-2 把两种布局的地址真算一遍。

## 2.1 补给：Layout、Format、Stride、偏移公式

- **内存是一维的**：所有数据最终排成一条长队，每个字节有一个地址（门牌号，从 0 递增）。
- **张量是多维的**：如图像 $[N, C, H, W]$（批数、通道数、高、宽）。多维到一维必须定排队规则，这个规则叫 **Layout（布局）**。
  - **NCHW**：下标变化最快的是 W（同一行像素挨着），然后 H、C、N——"先排完一张通道图，再排下一通道"。
  - **NHWC**：变化最快的是 C（同一个像素的各通道挨着）——"先排完一个像素的全部通道"。
- **Stride（跨距）**：某维下标 +1 时，地址跳过多少个元素。它是 Layout 的数字化身：给定 Shape 和一套 Stride，排布就完全确定。
- **偏移公式**（本章的计算核心）：

$$\text{偏移（元素计）} = \sum_{\text{每一维}} \text{下标} \times \text{该维的 Stride}$$

- **Stride 的推导规则**：最后一维（变化最快）的 Stride 恒为 1；往前每一维的 Stride = 它后面所有维的尺寸连乘。例：Shape $[2,3,2,4]$ 的 NCHW Stride：W 维 = 1；H 维 = $4$（一整行）；C 维 = $2\times4 = 8$（一整面）；N 维 = $3\times8 = 24$（一整张）→ $[24, 8, 4, 1]$。NHWC（顺序 N,H,W,C）：C 维 = 1；W 维 = $3$；H 维 = $4\times3 = 12$；N 维 = $2\times12 = 24$ → 按 (N,C,H,W) 顺序写出来是 $[24, 1, 12, 3]$。
- **Format**：框架给 Layout 的标签（如 `ACL_FORMAT_NHWC`）。框架在把张量喂给算子前会核对标签与算子的期望；不一致就自动插入转换算子。转换 = 把全部数据按新规则重排一遍 = 一次完整的读 + 写流量，零计算含量。

## 2.2 原文的"踩坑版"代码逐行拆解

```cpp
aclTensor* input_desc = aclCreateTensor(
    shape, ACL_FLOAT16, ACL_FORMAT_NHWC  // 自动转换！
);
aclnnConv2d(input_desc, ...);  // 内部会插入 Transpose
```

- `aclCreateTensor(shape, dtype, format)`：按给定形状、类型、格式标签创建一个张量描述符。这里标签写的是 NHWC。
- `aclnnConv2d(...)`：调用卷积算子。若该算子的高效实现期望 NCHW，框架会在它前面插入一个 Transpose/FormatCast 把数据重排——这就是注释"内部会插入 Transpose"的含义。注意：插入转换保证了**正确性**（你永远不会拿到错的结果），代价是**时间与一份临时显存**。框架这么设计是合理的缺省行为；"绕过它"的前提是你确信下游能按你的排布正确工作（见 2.4 的风险）。

## 2.3 原文的"对策版"函数逐行拆解

```cpp
aclTensor* CreateZeroCopyTensor(void* host_ptr,
                                 std::vector<int64_t> shape) {
    // 1. 手动计算 Stride（按 Device 期望的 NCHW）
    std::vector<int64_t> strides = {
        shape[1] * shape[2] * shape[3],  // N stride
        shape[2] * shape[3],             // C stride
        shape[3],                        // H stride
        1                                // W stride
    };
```

逐行：
1. 入参：`host_ptr` 是主机内存里数据的指针；`shape` 是四维形状 $[N, C, H, W]$，所以 `shape[0]=N, shape[1]=C, shape[2]=H, shape[3]=W`（下标从 0 数）。
2. N 的 Stride $= C\times H\times W$：下标 N +1，要跳过一整张（C 个通道面 × 每面 H×W 个元素）✓ 与 2.1 的推导规则一致。
3. C 的 Stride $= H\times W$：跳过一整面 ✓。
4. H 的 Stride $= W$：跳过一整行 ✓。
5. W 的 Stride $= 1$：相邻像素 ✓。
这四行就是 2.1 推导规则的直译——所谓"手动计算 Stride"，就是把框架本来要替你做的排布算术，自己先算好递给它。

```cpp
    // 2. 创建 strided tensor（跳过 format 字段）
    aclTensor* tensor = aclCreateTensor(
        shape.data(), shape.size(),
        ACL_FLOAT16,
        strides.data(),  // 关键：显式 stride
        0,               // offset
        ACL_FORMAT_UNDEFINED  // 不指定 format，避免转换
    );
```

逐行：
1. 这个重载的 `aclCreateTensor` 参数依次是：形状数组、维数、数据类型、**Stride 数组**、起始偏移（0 = 从头）、格式标签。
2. `strides.data()`：把 vector 的底层数组指针交出去——C++ 里把容器交给 C 风格 API 的标准动作。
3. `ACL_FORMAT_UNDEFINED`：本函数的"题眼"。标签写"未定"，框架就失去了"标签不符 → 插入转换"的依据，于是按你给的 Stride 直接使用数据。原文注释"提供编译器缺失的信息"说的正是这件事：你把排布信息**显式化**了，系统就不再需要用一次转换来"猜着对齐"。

```cpp
    // 3. 直接绑定 Host 内存（零拷贝）
    aclrtMemcpy(aclGetTensorDeviceAddr(tensor),
                host_ptr, size, ACL_MEMCPY_HOST_TO_DEVICE);
    return tensor;
}
```

逐行与点评：
1. `aclrtMemcpy(设备地址, host_ptr, size, HOST_TO_DEVICE)`：把主机数据拷到设备显存。这是**一次真实的拷贝**——所以函数名里的"零拷贝"指的是"零**格式转换**拷贝"（省掉了转换那一趟），不是"数据不用上设备"。读代码时把名字和函数体分开核对，是本章留给你的第二个习惯（第一个是：源码行数 ≠ 指令数）。
2. `aclGetTensorDeviceAddr` 这类 API 名与上面 `aclCreateTensor` 的参数顺序都是原文示意，真实签名以目标 CANN 版本的 ACL 文档为准，照抄大概率编译不过——这不影响理解机制：**Stride 显式化 + Format 去标签化**。

## 2.4 这招的成立条件与风险（原文没写，精讲补上）

- **下游必须真的能按这个 Stride 读**：很多算子的高效路径假设数据连续或特定排布。绕过转换后，若算子内部改走慢速路径甚至不支持，省下的转换时间会被加倍还回去。验收方法只有一个：端到端实测（转换前 vs 绕过后，同一输入比总耗时与结果正确性）。
- **Stride 视图的副作用**：按 Stride 读往往意味着跨步访问，可能撞上第 4 章的 Bank Conflict 或让 DMA 搬运效率下降。"不转换"不是免费的，它把成本从"一次显式重排"变成了"每次访问都跨步"，哪边便宜取决于这个张量被读几次：只读一次 → 绕过划算；反复读很多次 → 老老实实转换一次、后面全是连续访问，可能更划算。**用读取次数做判断，是这一节的决策规则。**
- **正确性红线**：Stride 算错一位，结果不会报错、只会悄悄错位。所以手算 Stride 后，必须用 2.5 的实验方法抽查几个元素的偏移再上线。

## 2.5 实验 D-2：把两种 Layout 的偏移真算一遍（真实输出）

用 Python 按 2.1 的公式模拟 Shape $[2,3,2,4]$ 的两种排布，抽查 4 个元素：

```
NCHW strides: (24, 8, 4, 1)
  element (0, 0, 0, 0) -> offset 0
  element (0, 1, 0, 0) -> offset 8
  element (1, 2, 1, 3) -> offset 47
  element (0, 0, 1, 0) -> offset 4
NHWC strides: (24, 1, 12, 3)
  element (0, 0, 0, 0) -> offset 0
  element (0, 1, 0, 0) -> offset 1
  element (1, 2, 1, 3) -> offset 47
  element (0, 0, 1, 0) -> offset 12
```

逐行读这组输出，能读出三件事：
1. **同一个逻辑元素，两种布局住在不同地址**：$(0,1,0,0)$（第 0 张图、第 1 通道、左上角像素）在 NCHW 里偏移 8（要先跳过第 0 通道的整面 $2\times4$），在 NHWC 里偏移 1（它就挨着第 0 通道的同位置像素）。这就是 Layout 转换必须搬动几乎每一个字节的原因。
2. **也有巧合相同的**：$(1,2,1,3)$ 在两种布局里都是 47——它恰好是最后一个元素（总元素数 48，偏移 0–47），首尾元素在任何排布里都钉在首尾。抽查时别只查首尾，会得出"没区别"的错觉，要查中间元素。
3. **Stride 数组就是排布的全部信息**：拿到 $(24,1,12,3)$，不需要任何额外说明，就能算出任意元素的地址。这正是 2.3 里"显式给 Stride"能绕过框架猜测的数学基础。

**与实验包的连接**：`llama2_optimizer.py` 阶段 1 里"QKV 融合后切分输出、零成本"的底气也来自同一原理——切分只是给同一块内存指定三个不同的 (起始偏移, Shape) 视图，不搬数据。Layout、视图、切分，是同一个 Stride 概念的三种用法。

## 2.6 本章要点

- Layout = 多维到一维的排队规则；Stride 是它的数字表达；偏移 = Σ 下标 × Stride。
- 隐式转换的流量账：一个 X 字节的张量转换一次 ≈ 2X 字节流量（读 + 写），时间 ≈ 2X ÷ 带宽。
- 绕过三件套：手算 Stride、显式传入、Format 标 UNDEFINED；成立条件是下游能按 Stride 高效读取，且读取次数不多。
- 函数名"零拷贝"要与函数体核对：省的是转换趟，不是上设备趟。

---

# 第 3 章 · 问题 3：Atomic 操作退化（两阶段归约）

对应 Way.md 第一节"问题 3"。原文叙事：多个 AI Core 并发更新同一个全局地址时，原子操作会串行化 → 对策是两阶段归约：各核先写自己的槽位，再由 0 号核汇总。本章先把竞态讲到能复现，再逐行拆两段代码，再用实验 D-3 把"排队"的代价算成一张表。

## 3.1 补给：竞态、原子、归约、同步，四个词一次讲清

- **归约（Reduction）**：把很多数合成一个数：求和、求最大值、求均值都算归约。本节的场景是"每个核算出一个局部和，最后要合成一个总和"。
- **竞态（Race Condition）**：两个核同时对同一地址做"读 → 改 → 写"。设地址里是 100，核 A 读到 100、准备加 5；核 B 也读到 100、准备加 7；A 写回 105，B 写回 107——最终是 107，但正确答案是 112，A 的更新被 B 覆盖丢失了。竞态的特点是**偶发**：时序稍变结果就对了，所以它是最难查的一类 bug。
- **原子操作（Atomic）**：把"读-改-写"锁成一个不可打断的整体，保证不丢更新。代价：对同**一个地址**的原子操作在硬件上只能一个接一个执行（串行化）——正确性是用排队换来的。
- **同步/屏障（Barrier）**：让所有核在某个点互相等待、到齐了再一起往下走。两阶段归约的阶段之间必须有它：汇总者必须等所有人都写完槽位，才能开始读。

## 3.2 原文的"踩坑版"代码逐行拆解

```cpp
__aicore__ void GlobalAtomicReduce(GlobalTensor<float> out,
                                    LocalTensor<float> local) {
    float sum = ReduceSum(local);
    AtomicAdd(out[0], sum);  // 32 个 Core 排队等待
}
```

逐行：
1. `ReduceSum(local)`：先在核内把本地张量求和成一个标量——这一步无竞争、很快。注意这个"先本地归约再全局汇总"的两段式本身是对的，问题只在第二步的汇总方式。
2. `AtomicAdd(out[0], sum)`：把本核的局部和原子地加到全局地址 `out[0]`。32 个核全挤在**同一个地址**上：每个原子加都要等前一个完成，总时间 ≈ 32 × 单次原子延迟，且这段时间里各核的后续工作都被堵住。核越多、排得越长——这是线性恶化的结构，64 核就是 64 倍。
3. 原文称之为"硬件 Bug"。**措辞纠正**：这不是硬件缺陷，而是原子语义的固有代价——原子性就是用串行换不丢更新。把语义代价说成硬件 Bug，会把排障方向带向"等硬件修复"，而正解明明在软件结构（下一节）。用词准确是工程素养的一部分。

## 3.3 原文的"对策版"代码逐行拆解

```cpp
__aicore__ void TwoStageReduce(GlobalTensor<float> out,
                                LocalTensor<float> local) {
    // 阶段 1：每个 Core 写入自己的 Slot
    int core_id = GetBlockIdx();
    float sum = ReduceSum(local);
    out[core_id] = sum;  // 无竞争！

    // 阶段 2：Core 0 做最终聚合
    __syncthreads();
    if (core_id == 0) {
        float total = 0;
        for (int i = 0; i < 32; i++) {
            total += out[i];
        }
        out[0] = total;
    }
}
```

逐行：
1. `GetBlockIdx()`：取本核的编号（0–31）。每个核编号不同，这是"分散"的前提。
2. `out[core_id] = sum`：第 i 个核写第 i 个槽位。32 次写落在 32 个**不同地址**上，互不干扰、完全并行——用一次普通写，换掉了原子加的排队。这是整个技巧的题眼：**把"多对一"的竞争，改造成"一对一"的无竞争 + 一次集中汇总**。
3. `__syncthreads()`：同步屏障，等所有核写完。**必须点破**：`__syncthreads` 是 CUDA 的名字；昇腾多核间的同步有自己的机制（如跨核同步接口），原文这里是借用 CUDA 术语表达"需要一个全局同步点"的意思，照抄到昇腾代码里编不过。学的是"这里必须有同步"这个结构，不是这个函数名。漏了同步会怎样：0 号核可能在别的核还没写完时就去读槽位，读到旧值——又回到竞态，只是换了个地方发作。
4. 阶段 2 的循环：0 号核串行读 32 个槽位相加。32 次**普通**读加，每次都便宜（无锁、无排队），总量远小于 32 次原子操作。若核数大到几百，阶段 2 可以再升级为**树形归约**：第 1 轮相邻两两相加（数量减半）、第 2 轮再减半……核数为 N 时轮数 = $\log_2 N$（32 核 → 5 轮），把串行长度从 N 压到 $\log_2 N$。
5. 结果写回 `out[0]`，覆盖了 0 号核自己的槽位——没问题，因为此时槽位的值已经被读进 `total` 了。读代码时留意这种"原地复用"，它省一份输出空间。

**代价清单**（原文没写，补上）：多占 32 个 float 的槽位空间（可忽略）；多一个同步点（同步本身有固定开销，核数很少时可能比原子还贵）；多一轮槽位的写 + 读流量。所以决策规则是：**竞争者多（≥ 十几个核抢一个地址）用两阶段；竞争者少（两三个）直接原子更简单**。先数竞争者，再选武器。

## 3.4 实验 D-3：把"排队"算成一张表（模型实验，真实输出）

原子操作到底贵多少，取决于硬件；但"随核数怎么恶化"是结构决定的，可以用单位模型先算清。设：1 次原子操作 = 10 个时间单位（它要锁总线/走一致性流程，贵），1 次普通写或加 = 1 单位，1 次同步 = 5 单位。三种方案的串行步数：

```
cores=  4: global-atomic=  40 units | two-stage(1 core collects)= 10 | two-stage+tree= 10
cores=  8: global-atomic=  80 units | two-stage(1 core collects)= 14 | two-stage+tree= 12
cores= 16: global-atomic= 160 units | two-stage(1 core collects)= 22 | two-stage+tree= 14
cores= 32: global-atomic= 320 units | two-stage(1 core collects)= 38 | two-stage+tree= 16
cores= 64: global-atomic= 640 units | two-stage(1 core collects)= 70 | two-stage+tree= 18
```

读表：
- 全局原子列是 $10 \times$ 核数，严格线性——核数翻倍，耗时翻倍，**规模越大越吃亏**。
- 两阶段（单核收尾）列是 $1（写）+ 5（同步）+ 核数\times1（串行加）$：斜率从 10 降到 1，32 核时 320 → 38，约 8.4 倍差距。
- 两阶段 + 树形列是 $1 + 5 + \log_2(\text{核数})\times2$：64 核也只要 18 单位，几乎不随核数长——这就是 $\log$ 的威力，也是大核数场景必须上树形的原因。
- 模型里的常数（10、5）是示意假设，真实比值要在目标硬件上测；但**三条曲线的形状（线性 / 线性小斜率 / 对数）是结构决定的，不随常数改变**。学会看形状，比记住任何常数重要。

**与实验包的连接**：`llama2_optimizer.py` 里没有归约实验，但 profiler 的 `KernelMetrics` 预留了 `core_utilization`（核利用率）字段——原子排队在真实 Profiling 里就表现为这个指标掉下去：少数核在干活、多数核在等锁。下次在真机上看到核利用率低、又找不到计算瓶颈时，记得回来查这一章。

## 3.5 本章要点

- 竞态 = 读-改-写被打断丢更新；原子 = 锁成一步，正确但同地址串行。
- 两阶段归约 = 分散写（无竞争）+ 同步 + 集中汇总（普通加）；核多时汇总再升级树形（$\log_2 N$ 轮）。
- 同步点不可省；函数名以目标平台文档为准。
- "硬件 Bug"的说法不准确：这是原子语义的固有代价，正解在软件结构。

---

# 第 4 章 · 第二节：Bank Conflict 消除（硬件微架构适配）

这是 Way.md 与实验包重合度最高的一节：Way.md 给场景与解法，实验包的 `bank_conflict_eliminator.cpp`（下称 BCE）就是它的配套实验。本章先补硬件与数学，再逐行拆 Way.md 的三段代码，然后把 BCE 整个拆开嵌入（实验 D-4），最后拆 Way.md 的 msprof 测量脚本。

## 4.1 补给一：UB 的 Bank 结构与冲突的物理图像

UB（统一缓冲）是 AI Core 内部的高速存储，快的原因是它由 **32 个可同时读写的 Bank** 组成——像银行的 32 个窗口。同一拍发出的多个读写请求，若分属不同 Bank，一拍全办完；若挤在同一 Bank，只能一拍办一个、其余排队。**Bank Conflict（Bank 冲突）就是这种排队，冲突因子 = 同一 Bank 挤了几个请求 = 这批访问慢几倍（模型内）。**

按 Way.md 与 BCE 共同采用的教学模型：UB 按每 **32 字节**为一块，轮流分给 32 个 Bank：

$$\text{块号} = \left\lfloor \frac{\text{字节地址}}{32} \right\rfloor, \qquad \text{Bank 号} = \text{块号} \bmod 32$$

地址 0–31 字节在 Bank 0，32–63 在 Bank 1，……，992–1023 在 Bank 31，1024–1055 又轮回 Bank 0。真实芯片的 Bank 宽度与映射以官方硬件文档为准；本章学的是**方法**（列 Bank 序列 → 找周期 → 用 GCD 定量），参数换成真机值照样用。

## 4.2 补给二：GCD 冲突定理（完整推理）

考虑最常见的坏模式：循环按固定步长取数（如逐列读矩阵，相邻访问隔一整行）。设相邻访问相隔 $s$ 个**块**（块步长），则 Bank 序列是 $0, s, 2s, 3s, \dots$ 对 32 取模。

**定理**：冲突因子 $= \gcd(s, 32)$，能用到的 Bank 数 $= 32 / \gcd(s, 32)$。其中 $\gcd$ 是最大公约数（辗转相除法求：$\gcd(a,b) = \gcd(b, a \bmod b)$，余数为 0 时另一个数即答案）。

**推理**：设 $g = \gcd(s, 32)$。序列里每个数都是 $s$ 的倍数（取模前），而 $s$ 是 $g$ 的倍数、32 也是 $g$ 的倍数，所以取模后永远只落在 $g$ 的倍数号 Bank 上（$0, g, 2g, \dots$），共 $32/g$ 个；反过来这 $32/g$ 个都会被到达（因为 $s/g$ 与 $32/g$ 互质，其倍数遍历全部余数）。32 个请求平摊到 $32/g$ 个 Bank，每个 Bank 挤 $g$ 个 → 冲突因子 $= g$。∎

**推论（解法的数学来源）**：$s$ 为**奇数**时 $\gcd(s, 32) = 1$（32 的约数全是 2 的幂，奇数一个都沾不上）→ 无冲突。所以"把块步长弄成奇数"就是消冲突的充分条件，Padding 和素数步长的全部道理都在这一行里。注意起作用的是**奇数/互质**，不是"素数"：33 = 3×11 不是素数，照样 $\gcd(33,32)=1$。

**Bank 序列表**（把定理验算一遍）：

| 块步长 s | Bank 序列（前几项） | gcd(s,32) | 冲突因子 |
|---|---|---|---|
| 1 | 0,1,2,3,4,5… | 1 | 1 |
| 2 | 0,2,4,6,8,10…（只走偶数） | 2 | 2 |
| 4 | 0,4,8,12,16,20,24,28,0… | 4 | 4 |
| 8 | 0,8,16,24,0… | 8 | 8 |
| 16 | 0,16,0,16… | 16 | 16 |
| 32 | 0,0,0,0… | 32 | 32（最坏） |
| 3 | 0,3,6,9,…,30,1,4…（全遍历） | 1 | 1 |
| 33 | 等价于步长 1（33 mod 32 = 1） | 1 | 1 |

## 4.3 Way.md 的场景代码逐行拆解

```cpp
__aicore__ void ConflictAccess(LocalTensor<half> data) {
    // stride=32 的访问会让所有请求打到同一个 bank
    for (int i = 0; i < 256; i++) {
        float val = data[i * 32];  // 32-way conflict
    }
}
```

逐行：
1. 循环读 `data[0], data[32], data[64], …`，相邻访问隔 32 个 **FP16 元素**。
2. 换算成块步长：32 个元素 × 2 字节 = 64 字节 = 2 个块 → 块步长 $s = 2$ → 冲突因子 $= \gcd(2,32) = 2$。
3. **所以原文注释"所有请求打到同一个 bank、32-way conflict"在这个模型里是错的**——它把"元素步长 32"当成了"块步长 32"。真正 32 路冲突的场景是块步长为 32 的倍数，例如逐列读行长 512 的 FP16 矩阵：元素步长 512 → 字节步长 1024 → 块步长 32 → $\gcd = 32$。
4. 这是全套材料最值得钉死的一个教训：**说 stride 必须带单位**（元素？字节？块？），单位不同，结论差出 16 倍。下面 BCE 的实验会再次撞上同一个坑。

## 4.4 Way.md 的解法代码逐行拆解

```cpp
__aicore__ void SwizzledAccess(LocalTensor<half> data) {
    // 1. 启用 XOR Swizzle（硬件特性）
    SetAddressSwizzleMode(XOR_MODE);
    // 2. 使用素数 Stride（33 = 32 + 1）
    constexpr int STRIDE = 33;
    half* padded = AllocPadded(data, STRIDE);
    // 3. 访问时硬件自动打散地址
    for (int i = 0; i < 256; i++) {
        float val = padded[i * STRIDE];
    }
}
```

逐行：
1. `SetAddressSwizzleMode(XOR_MODE)`：示意 API，意为开启"地址异或交织"：把块号与行号做异或（XOR：按位不同出 1；性质 $x \oplus c \oplus c = x$ 保证它是可逆的打乱，不丢不重），让同列访问在不同行落到不同 Bank。思想见 4.6，函数名未在公开文档确认。
2. `STRIDE = 33` 与 `AllocPadded`：这是 **Padding（补边）**路线——把每行从 32 个元素补到 33 个，访问步长随之变 33。若这里的 33 指**块步长**，则 $\gcd(33,32)=1$ 无冲突 ✓；若指**元素步长**（FP16），块步长仍是 $\lfloor 33\times2/32 \rfloor = 2$，冲突仍为 2 ✗。又一次卡在单位上。正确的 Padding 设计要从目标块步长倒推元素步长（→ 4.7 的设计表）。
3. 两条路线（Swizzle 改映射、Padding 改排布）被原文写在同一个函数里叠加使用，初学者容易糊涂：实际工程里通常二选一——能改排布（自有缓冲）用 Padding，简单可验；排布由外部决定时才考虑 Swizzle。

```cpp
uint32_t ComputeSwizzleMask(int stride) {
    uint32_t mask = 0;
    for (int bit = 0; bit < 5; bit++) {  // 5 bits for 32 banks
        if (gcd(stride, (1 << bit)) == 1) {
            mask |= (1 << bit);
        }
    }
    return mask;
}
```

逐行拆 + 现场推演：
1. `1 << bit` 依次是 1、2、4、8、16（Bank 编号共 5 位，因为 $2^5 = 32$）。
2. bit = 0 时比较的是 $\gcd(\text{stride}, 1)$，恒等于 1 → 第 0 位**永远**被点亮。
3. bit ≥ 1 时比较的是 stride 与 2 的幂的 gcd：stride 为偶数时至少为 2 → 不点亮；stride 为奇数时全为 1 → 全点亮。
4. 结论：这个函数的输出只有两种——偶数步长给 `0x1`，奇数步长给 `0x1F`（31）。它**没有实现"按步长定制掩码"的宣称功能**，是示意写法。实验 D-4 的扩展表会从 BCE 的同款算法里实测出同样的两值输出，互为印证。

## 4.5 实验 D-4（上）：BCE 全代码标注拆解

BCE 的类结构与三个函数（149 行）：

```cpp
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
// ★ 注意：没有 #include <cstdio> —— 但后面用了 printf/fopen/fprintf/fclose（全在 <cstdio> 里）

class BankConflictAnalyzer {
private:
    static constexpr int NUM_BANKS = 32;   // 模型参数：32 个 Bank
    static constexpr int BANK_WIDTH = 32;  // 模型参数：每块 32 字节

    int gcd(int a, int b) {                // 辗转相除（→ 4.2 的求法）
        while (b != 0) { int temp = b; b = a % b; a = temp; }
        return a;
    }
public:
    int analyze_conflict(int stride, int element_size) {
        int byte_stride = stride * element_size;   // 元素步长 → 字节步长
        int bank_stride = byte_stride / BANK_WIDTH; // 字节步长 → 块步长（整数除法，向下取整）
        int conflict_factor = gcd(bank_stride, NUM_BANKS);  // ★ 定理本体
        int active_banks = NUM_BANKS / conflict_factor;
        return NUM_BANKS / active_banks;   // 绕一圈：数学上就等于 conflict_factor 本人
    }
    // generate_swizzle：先在候选 {17,33,65,129,257} 里找冲突严格更小的步长，
    // 再用 4.4 节拆过的逐位 gcd 法拼 xor_mask，最后算 conflict_reduction
    // generate_optimized_code：把配置用 fprintf 拼成一段示意 Ascend C 文本写进文件
    // main：跑两个案例（stride=32 与 128，元素均为 FP16 的 2 字节）
};
```

标注要点：
- `analyze_conflict` 是全文件的心脏，三行换算（元素 → 字节 → 块）+ 一行定理。最后一行 `return 32 / active_banks` 与直接返回 `conflict_factor` 等价（因为冲突因子必是 32 的约数，整除精确）——代码绕了弯，提示作者没复查过这段。
- 整数除法 `byte_stride / 32` 在字节步长 < 32 时给出块步长 0，而 $\gcd(0, 32) = 32$——**边界炸弹**，下一节实测引爆。

## 4.6 实验 D-4（中）：编译、运行、扩展步长表（全部真实输出）

**第一步：按原文编译，直接失败。**

```
bank_conflict_eliminator.cpp:101:9: error: 'FILE' was not declared in this scope
note: 'FILE' is defined in header '<cstdio>'; did you forget to '#include <cstdio>'?
```

原因就是 4.5 标注的缺头文件。补一行 `#include <cstdio>` 后编译通过。这也呼应了 Way.md 第一节的元主题：很多问题就是"少给了系统一条信息"，这次少给的是编译器。

**第二步：运行自带两个案例，真实输出：**

```
=== Case 1: stride=32 ===
Conflict factor: 2 (严重冲突)
✅ Generated optimized code: optimized_stride32.cpp
   Conflict reduction: 0.0%
   XOR mask: 0x1
   Optimized stride: 32
=== Case 2: stride=128 ===
Conflict factor: 8
   Conflict reduction: 0.0%
   XOR mask: 0x1
   Optimized stride: 128
```

逐项与文档宣称对照：冲突因子实测 2 与 8（部署清单称案例 1 为 32）；冲突降低实测 **0.0%**（清单称 96.9%）；优化步长没变（README 称会变 33）。为什么修不动：以案例 1 为例，候选 33 的块步长同为 $\lfloor 66/32 \rfloor = 2$、冲突同为 2，不满足代码里"严格更小（<）"的更新条件——**候选表是按块步长直觉设计的，却被喂了元素步长**，单位混淆第三次发作。

**第三步：扩展步长表（改写 main，对 14 个步长批量调用同一工具，真实输出）：**

```
stride=    1 (FP16) conflict=32  swizzle: best_stride=   17 mask=0x1F reduction=96.9%
stride=    2 (FP16) conflict=32  swizzle: best_stride=   17 mask=0x1  reduction=96.9%
stride=    4 (FP16) conflict=32  swizzle: best_stride=   17 mask=0x1  reduction=96.9%
stride=    8 (FP16) conflict=32  swizzle: best_stride=   17 mask=0x1  reduction=96.9%
stride=   16 (FP16) conflict= 1  swizzle: best_stride=   16 mask=0x1  reduction=0.0%
stride=   17 (FP16) conflict= 1  swizzle: best_stride=   17 mask=0x1F reduction=0.0%
stride=   32 (FP16) conflict= 2  swizzle: best_stride=   32 mask=0x1  reduction=0.0%
stride=   33 (FP16) conflict= 2  swizzle: best_stride=   33 mask=0x1F reduction=0.0%
stride=   64 (FP16) conflict= 4  swizzle: best_stride=   64 mask=0x1  reduction=0.0%
stride=  128 (FP16) conflict= 8  swizzle: best_stride=  128 mask=0x1  reduction=0.0%
stride=  256 (FP16) conflict=16  swizzle: best_stride= 256 mask=0x1  reduction=0.0%
stride=  512 (FP16) conflict=32  swizzle: best_stride= 512 mask=0x1  reduction=0.0%
stride=  528 (FP16) conflict= 1  swizzle: best_stride= 528 mask=0x1  reduction=0.0%
stride= 1024 (FP16) conflict=32  swizzle: best_stride=1024 mask=0x1  reduction=0.0%
```

这张表信息量极大，逐块读：
1. **stride = 1、2、4、8 全部被判 conflict=32**：字节步长 2、4、8、16 都 < 32，整数除法给出块步长 0，$\gcd(0,32)=32$——边界炸弹引爆。stride=1 是最连续、最不该冲突的访问，却被判最严重。**工具在小步长区间的输出完全不可信。**
2. **传说中的 96.9% 找到了来源**：恰恰是这几个被误判的案例，`generate_swizzle` 把它们"修"到 17（块步长 $\lfloor 34/32 \rfloor = 1$、冲突 1），降幅 $(32-1)/32 = 96.9\%$。部署清单里的 96.9% 极可能就来自这类运行——**一个由 bug 制造出来的漂亮数字**。这是整套材料里最值得记住的验证案例：数字越漂亮，越要追问它是怎么来的。
3. **stride = 528 给出 conflict=1**：512 + 16 的 Padding 方案在工具自己的模型里成立（块步长 33、互质）。工具的**评估函数在正常区间（块步长 ≥ 1）是对的**，坏的是边界与自动修复。
4. **mask 只有两个值**：奇数步长 `0x1F`、偶数步长 `0x1`，与 4.4 对 `ComputeSwizzleMask` 的推演完全一致——Way.md 与 BCE 用的是同一套示意算法，同样的问题。
5. **生成的 `optimized_stride32.cpp`** 内容是一段带 `SetAddressSwizzleMode`、`AllocPadded` 等未确认 API 的模板文本，且步长仍写 32（因为没修动）——它是"给人看的报告"，不是可编译的优化代码。

## 4.7 Padding 设计表（把定理用成设计方法）

逐列访问行长 L 的 FP16 矩阵：块步长 $= \lfloor 2L/32 \rfloor = \lfloor L/16 \rfloor$。设计目标：让块步长变奇数。每行补 16 个元素（= 32 字节 = 恰好 1 块）是最省事的标准动作：

| 行长 L | 原块步长 | 原冲突 | 补后行长 | 新块步长 | 新冲突 | 空间代价 |
|---|---|---|---|---|---|---|
| 256 | 16 | 16 | 272 | 17 | 1 | 6.25% |
| 512 | 32 | 32 | 528 | 33 | 1 | 3.13% |
| 1024 | 64 | 32 | 1040 | 65 | 1 | 1.56% |
| 2048 | 128 | 32 | 2064 | 129 | 1 | 0.78% |

规律：行越长，补边相对代价越小、收益（32 → 1）越大。BCE 扩展表中 stride=528 的实测 conflict=1，就是这张表第二行的工具背书。

## 4.8 Way.md 的 msprof 测量脚本逐行拆解

```python
def measure_bank_conflict(kernel_name):
    subprocess.run(["msprof", "--output=profile.db",
                    "--application=./kernel_test"])   # ① 跑 profiler 采数据
    with open("profile.db.csv") as f:
        for line in f:
            if kernel_name in line:
                conflict_rate = float(line.split(",")[5])  # ② 取第 6 列当冲突率
                return conflict_rate
before = measure_bank_conflict("ConflictAccess")  # 85%
after = measure_bank_conflict("SwizzledAccess")   # 3%
```

逐行：
1. ① 的思路是对的：用硬件性能计数器（msprof 是昇腾的 Profiling 工具）实测，比公式模型更可信——因为真实 Bank 映射未必等于教学模型。**公式用来设计，计数器用来定案**，这是本章的方法论收束。
2. ② 是脆弱点：`split(",")[5]` 把"第 6 列"写死成冲突率。不同 CANN 版本导出的 CSV 列序会变，列数也未必够——稳健写法是先读表头、按列名定位。照抄这段脚本，大概率先在解析上报错或取错列。
3. 85% → 3% 这组对照数字没有附原始导出文件，按原文宣称对待。真正做这个实验时，把 before/after 的原始 CSV 一起存档，数字才可引用。

## 4.9 本章要点

- 定理：冲突因子 = $\gcd(\text{块步长}, 32)$；块步长为奇数 ⇒ 无冲突；起作用的是互质，不是素数。
- 单位钉子：stride 必须带单位（元素/字节/块），Way.md 与 BCE 都在同一个地方摔过跤。
- BCE 的评估函数在正常区间可用；边界（字节步长 < 32）误判、自动修复对自带案例无效（0.0%）；96.9% 是 bug 制造的数字。
- Padding 设计：每行补 1 个块宽（FP16 补 16 个元素），代价随行长增大而减小。
- 验收靠 msprof 硬件计数器，解析时按列名、不要写死列号。

---

# 第 5 章 · 第三节：Hook CANN Runtime（Workspace 池化）

对应 Way.md 第三节。原文叙事：CANN 默认的 Workspace 分配策略不懂算子生命周期、不能复用 → 用 Hook 拦截运行时入口，换上一个带内存池的分配器 → 峰值显存下降。本章先补齐动态链接的概念，再逐行拆原文的池与 Hook 代码，再用实验 D-5（真实的 LD_PRELOAD 小实验）和 D-6（池化模拟）把机制跑给你看。

## 5.1 补给：动态库、符号、GOT、LD_PRELOAD、dlsym

- **动态库（.so）**：程序运行时才加载的代码包。CANN 的运行时函数（如 `aclopCompileAndExecute`）住在 `libacl.so` 里，不在你的程序本体中。
- **符号（Symbol）**：库里函数的"名字"。程序调用一个库函数时，系统按名字去库里找地址。
- **PLT/GOT**：程序内部的一张"电话簿"。调用库函数时先查电话簿（GOT 表项）得到地址再跳过去。电话簿在程序启动时由动态链接器填好。
- **Hook（钩子）**：把电话簿里某个号码换成你的号码。调用方以为在打原号码，实际先打到你的包装函数；你做完手脚（记日志、备资源、改参数），再转拨真号码。
- **LD_PRELOAD**：Linux 环境变量，列出的 .so 会被**最先加载**，于是同名符号优先命中你的版本——不需要改目标程序一个字节，是最常用的 Hook 入口。
- **dlopen / dlsym**：在代码里手动打开一个库（dlopen）、按名字查符号的真实地址（dlsym）。包装函数想调用原函数，必须先用 dlsym 把原地址存下来——这是 Hook 写作的铁律：**先存原函数，再装包装**。

## 5.2 补给：Workspace 是什么，默认策略浪费在哪

Workspace 是算子执行时的临时草稿显存：归约的槽位区（第 3 章）、转置的临时缓冲、Attention 的中间区都要用它。特点：**只在算子执行期间活着，算子一结束就没用了**。

默认策略（原文的批评对象）：每个算子调用时现申请、结束即归还系统。两个浪费：
1. **申请/释放的开销**：走系统分配器有锁、有元数据维护，高频调用时积少成多；
2. **不能跨算子复用同一块地**：若运行时按"每个算子各备一份"的口径预留，生命周期明明不重叠的草稿纸会同时占着显存，峰值被推高。池化的思想就是：**释放时不真还，把地留下来给下一个算子接着用**（实验 D-6 会把这笔账算成具体数字）。

## 5.3 原文 WorkspacePool 逐行拆解

```cpp
class WorkspacePool {
private:
    std::map<size_t, void*> free_buffers;       // 空闲表：大小 → 地址
    std::map<void*, size_t> allocated_buffers;  // 在用表：地址 → 大小
public:
    void* Allocate(size_t size) {
        auto it = free_buffers.lower_bound(size);
        if (it != free_buffers.end()) {
            void* ptr = it->second;
            free_buffers.erase(it);
            allocated_buffers[ptr] = size;
            return ptr;
        }
        void* ptr = aclrtMalloc(size, ACL_MEM_MALLOC_HUGE_FIRST);
        allocated_buffers[ptr] = size;
        return ptr;
    }
    void Free(void* ptr) {
        size_t size = allocated_buffers[ptr];
        allocated_buffers.erase(ptr);
        free_buffers[size] = ptr;  // 不真正释放，放入池中
    }
};
```

逐行：
1. 两张 `std::map`（有序字典，红黑树实现）：空闲表按**大小**索引（为了能按大小找块），在用表按**地址**索引（释放时拿地址反查大小）。两个方向各一张表，是分配器的典型结构。
2. `lower_bound(size)`：在有序的空闲表里二分查找"第一个 ≥ size 的键"，复杂度 $O(\log n)$。这叫 **Best-Fit**：拿刚好够大的最小块，避免把大块糟蹋给小需求。用有序 map 而不是哈希表，就是为了这一个操作——数据结构的选择由核心操作决定，这是本段最值得学的一点。
3. 命中复用分支：把块从空闲表摘下、记进在用表、返回地址。**全程没有调用任何系统分配**——池化的收益就发生在这里。
4. 未命中分支：才真的调 `aclrtMalloc` 向系统申请（`ACL_MEM_MALLOC_HUGE_FIRST` 是"优先用大页"的标志，大页能减少地址映射开销，细节可略）。
5. `Free` 的题眼在最后一行：它**不调** `aclrtFree`，只把块从在用表挪回空闲表。"假释放、真留存"就是池子的全部秘密。
6. **缺陷清单**（原文没写，必须补）：① 没有锁——多线程同时 Allocate/Free 会把两张 map 改坏，生产代码必须加互斥或按线程/Stream 分池；② 没有碎片整理——Best-Fit 反复使用后，空闲表会积累一堆尺寸各异的块，真实分配器（如 PyTorch 的 CachingAllocator）还要做分块、合并、分桶；③ `allocated_buffers[ptr]` 用 `operator[]` 反查，若 ptr 不在表里（误释放、重复释放）会静默插入一个 0，而不是报错——防御性写法应先 `find` 再处理。

## 5.4 原文 Hook 函数与安装过程逐行拆解

```cpp
typedef aclError (*aclopCompileAndExecute_t)(
    const char* opType, int numInputs,
    const aclTensorDesc* const inputDesc[], ...);
aclopCompileAndExecute_t original_aclopCompileAndExecute = nullptr;
```

- `typedef 返回类型 (*名字)(参数...)` 是 C 语言声明**函数指针类型**的语法：这里定义了一个"指向与 `aclopCompileAndExecute` 同签名函数的指针"类型，并用它声明全局变量 `original_...` 来存原函数地址（先存原函数，→ 5.1 铁律）。原文签名用 `...` 省略了后半截参数——真实 Hook 里签名必须与官方头文件**逐字一致**，差一个参数就是未定义行为（调用时栈/寄存器对不齐，轻则崩溃、重则悄悄算错）。

```cpp
aclError aclopCompileAndExecute_hook(...) {
    void* workspace = g_workspace_pool.Allocate(workspace_size);
    aclError ret = original_aclopCompileAndExecute(opType, numInputs, inputDesc, ..., workspace);
    g_workspace_pool.Free(workspace);
    return ret;
}
```

- 包装函数的标准三步：**前处理**（从池里备好 Workspace）→ **转调原函数**（真活还是原函数干，返回值原样接住）→ **后处理**（把 Workspace 还回池）→ 原样返回。任何一步都不能吞掉原函数的返回值与错误码——Hook 的职业道德是"调用方感觉不到你的存在，除了变快"。
- 注意 `workspace_size` 在原文里没有交代来源（真实场景中它由算子的 Workspace 查询接口给出）——示意代码的省略点，读时心里标注"此处有缺口"。

```cpp
void InstallHook() {
    void* handle = dlopen("libacl.so", RTLD_LAZY);
    original_aclopCompileAndExecute =
        (aclopCompileAndExecute_t)dlsym(handle, "aclopCompileAndExecute");
    void* got_entry = dlsym(RTLD_DEFAULT, "aclopCompileAndExecute");
    mprotect(got_entry, 8, PROT_READ | PROT_WRITE);
    *(void**)got_entry = (void*)aclopCompileAndExecute_hook;
    mprotect(got_entry, 8, PROT_READ);
}
```

逐行：
1. `dlopen("libacl.so", RTLD_LAZY)`：打开 CANN 的运行时库；`RTLD_LAZY` 表示符号地址用到时再解析（懒加载）。
2. `dlsym(handle, "...")`：在刚打开的库里按名字取原函数地址，存进全局变量 ✓ 符合铁律。
3. 后三行是"改电话簿"：定位 GOT 表项 → `mprotect` 把那页内存改成可写（电话簿默认只读，这是必须的一步，也是这段代码最脆弱的一步：地址与表项的对应关系随链接方式、版本而变）→ 写入 hook 函数地址 → 改回只读。
4. **整体评价**：机制是对的（这正是符号劫持的标准形态），但这段安装代码是骨架示意——GOT 条目的定位方法在真实工程里通常不这么写（更常见的是靠 LD_PRELOAD 让链接器自然地先绑定到你的同名符号，见实验 D-5，根本不用手改 GOT）。把原文当"原理图"读，不要当"施工图"抄。

```bash
g++ -shared -fPIC workspace_hook.cpp -o libworkspace_hook.so
LD_PRELOAD=./libworkspace_hook.so python train.py
```

- `-shared`：产出动态库（.so）而非可执行文件；`-fPIC`：生成位置无关代码——库会被加载到进程地址空间的任意位置，代码必须"放哪都能跑对"，这是做 .so 的强制要求，漏了它链接期就会报错。
- `LD_PRELOAD=...` 只作用于紧随其后的这一条命令，不污染全局环境——局部注入是好习惯。
- 原文宣称效果：峰值显存 24.5 GB → 16.8 GB（-31%）。与实验包 README 总表里的 48.2 → 32.8 GB（-32%）是两个口径（后者是多项优化合并），不要混引；具体数字按估计值对待，机制以下一节的实验为准。

## 5.5 实验 D-5：在 CPU 上真做一次 LD_PRELOAD Hook（与 Way.md 完全同机制，真实输出）

CANN 不在手边，但 Hook 机制与 CANN 无关。用 C 写一个最小复刻：一个"原库"提供函数 `workload(x) = 2x`；主程序调用它；再写一个同名函数放进 `libhook.so`，用 `dlsym(RTLD_NEXT, ...)` 存原函数——注意这里用的是 LD_PRELOAD 路线，所以不需要手改 GOT，链接器会自然地先把调用绑到我们的版本，这正是 5.4 说的"更常见的写法"。

```bash
gcc -shared -fPIC libwork.c -o libwork.so          # 原库：workload(x) 返回 2x
gcc main.c -L. -lwork -o app                       # 主程序：打印 workload(21)
gcc -shared -fPIC hook.c -o libhook.so -ldl        # Hook 库：同名 workload，先存原函数再包装
./app                                              # 正常运行
LD_PRELOAD=/tmp/hookdemo/libhook.so ./app          # 注入 Hook 后运行
```

**真实输出：**

```
--- normal run ---
main: workload(21) = 42
--- with LD_PRELOAD hook ---
hook: intercepted call workload(21), adding logging + workspace prep...
hook: original returned 42, returning it unchanged
main: workload(21) = 42
```

逐行读输出：正常运行时主程序直接拿到 42；注入后，调用先被 hook 截获（第一行 hook 日志，对应 Way.md 的"前处理"——真实场景里这里就是从池里备 Workspace），hook 内部转调原函数拿到 42（第二行，对应"转调 + 后处理"），最后把 42 原样交回主程序，主程序的输出与没被 Hook 时**一字不差**。这就是 Hook 的完整行为闭环：**拦截 → 备资源 → 转调 → 还资源 → 透传结果**。把 `workload` 换成 `aclopCompileAndExecute`、把日志换成 WorkspacePool 的 Allocate/Free，就是 Way.md 第三节的全貌。

## 5.6 实验 D-6：WorkspacePool 的复用账（模拟实验，真实输出）

把 5.3 的池子逻辑用 Python 复刻，对一个"6 个算子依次执行、生命周期互不重叠、Workspace 需求为 [8, 4, 8, 16, 4, 16] MB"的序列，比较两种策略：

```
A) reserve-per-op total held for whole run: 56 MB     ← 每个算子各备一份、全程占着
B) pool 的逐步轨迹:
  op needs  8 MB -> new system alloc 8  | system-held now 8 MB,  free list [8]
  op needs  4 MB -> reuse block 8       | system-held now 8 MB,  free list [8]
  op needs  8 MB -> reuse block 8       | system-held now 8 MB,  free list [8]
  op needs 16 MB -> new system alloc 16 | system-held now 24 MB, free list [8, 16]
  op needs  4 MB -> reuse block 8       | system-held now 24 MB, free list [16, 8]
  op needs 16 MB -> reuse block 16      | system-held now 24 MB, free list [8, 16]
B) pool: system-held peak 24 MB, system allocations 2, reuses 4
   => peak cut from 56 to 24 MB (57% less)
```

读这笔账：
- 策略 A（各备一份）的总占用是需求之和 56 MB；池策略的系统持有峰值只有 24 MB（8 + 16 两块在轮换），6 次需求里只有 2 次真的找了系统、4 次是复用。
- 池的峰值由"**同时活着的块的最大组合**"决定，而不是需求之和——生命周期越不重叠，池越划算；若 6 个算子同时活着（真并发），池也救不了峰值，只能救申请开销。**这就是 5.3 缺陷清单里"按 Stream 分池"的由来：不同 Stream 是真并发，必须隔离。**
- Way.md 宣称的 -31% 与本实验的 -57% 数量级同向、数值不同，因为序列不同。引用时永远要带上序列条件，这也是读一切"节省 X%"数字的通用纪律。

## 5.7 本章要点

- Hook = 换电话簿：先存原函数、再装包装、透传返回值；LD_PRELOAD 是最常用入口，通常不需要手改 GOT。
- 池 = 假释放、真留存；Best-Fit 靠有序 map 的 `lower_bound` 实现，$O(\log n)$。
- 池的收益取决于生命周期重叠程度；多线程/多 Stream 必须加锁或分池（原文示例缺这一课）。
- 签名逐字一致是 Hook 的生命线；有官方扩展点时优先用官方口子。

---

# 第 6 章 · 第四节：分块 Softmax（数值计算）

对应 Way.md 第四节。原文叙事：FP16 长序列下 Softmax 会溢出 → 对策是分块 + FP32 累加 + Log-Sum-Exp。本章先把 Softmax 的数学从零讲透，再逐行拆原文两段代码（并当场纠正原文一处概念错误），最后实际运行 Way.md 自己给的精度测试（实验 D-7），再与实验包的 Flash Attention 做对照。

## 6.1 补给一：Softmax 是什么，为什么人人都要算它

$$\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_{j=1}^{n} e^{x_j}}$$

- 它把一排任意实数（分数）变成一排**和为 1 的正数**（权重/概率）：每项 $e^{x_i} > 0$；全部相加再除以总和，结果之和恰为 1（分子之和 = 分母）。
- Attention 里它决定"每个位置关注其他位置的程度"；分类网络末端它给出"属于每一类的概率"。
- 手算一例：$x = (1, 2, 3)$：$e^1 \approx 2.718$，$e^2 \approx 7.389$，$e^3 \approx 20.086$；和 $\approx 30.193$；$p \approx (0.090, 0.245, 0.665)$。分数每大 1，权重约乘 $e \approx 2.718$ 倍——exp 是个放大器，这既是 Softmax 能"突出重点"的原因，也是它溢出的根源。

## 6.2 补给二：溢出从哪来（把数算给你看）

$e^x$ 的增长（背下这条数列）：$e^5 \approx 148$，$e^{10} \approx 22026$，$e^{11} \approx 59874$，$e^{12} \approx 162755$，$e^{15} \approx 3269017$。
FP16 能表示的最大数是 **65504**。于是：
- $x_i = 12$ 时 $e^{x_i}$ 已经爆表，存进 FP16 变成 `inf`（无穷大标记）；
- 分母里出现 inf，求和 = inf；分子里出现 inf，相除 = inf/inf = `NaN`（非数标记）；
- NaN 有传染性：任何碰到它的运算都变 NaN，最终整行输出作废。
Attention 的分数是点积结果，量级到 15、20 稀松平常——**不做任何处理的 Softmax 在 FP16 下不是"可能"溢出，而是"必然"溢出**。实验 D-7 会把这一幕真跑出来。

## 6.3 补给三：平移不变性——减最大值为什么既不改变结果、又能防溢出（完整证明）

**结论**：所有 $x_i$ 同减任意常数 $m$，Softmax 不变。

$$\frac{e^{x_i-m}}{\sum_j e^{x_j-m}} = \frac{e^{x_i}\cdot e^{-m}}{\sum_j e^{x_j}\cdot e^{-m}} = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

证明只用一条指数律 $e^{a-b} = e^a \cdot e^{-b}$：分子分母同时多了一个公共因子 $e^{-m}$，约掉，结果不变。∎

取 $m = \max_i x_i$（最大值）时还有数值上的好处：最大项变 $e^0 = 1$，其余项指数为负、值在 (0, 1)，总和落在 $[1, n]$ 之间——**既不会溢出（每项 ≤ 1），也不会下溢成 0（至少有最大项的 1 撑着分母）**。于是稳定 Softmax 的标准三步定型：① 求最大值；② 减最大值后逐项 exp 并求和；③ 逐项相除。用 6.1 的例子复验：$x - 3 = (-2, -1, 0)$，exp 得 $(0.135, 0.368, 1)$，和 $1.503$，$p = (0.090, 0.245, 0.665)$ ✓ 与直算一致。

**Log-Sum-Exp（LSE）** 是同一技巧的变体：当下游需要 $\log \sum_i e^{x_i}$（如交叉熵损失）时，
$$\log\sum_i e^{x_i} = m + \log\sum_i e^{x_i - m}$$
推导：把 $e^m$ 从和里提出来（$\sum e^{x_i} = e^m \sum e^{x_i-m}$），再取 log，乘法变加法。原文 `StableSoftmax` 最后一步 `exp((val - global_max) - log_sum)` 里的 `log_sum` 就是按这个式子算的"平移后的 LSE"，于是 $(x_i - m) - \text{LSE}$ 恰好是 $\log p_i$（概率的对数），再 exp 回概率。多绕对数域一圈的意义：需要 log 概率的下游可以直接拿 $\log p_i$ 用，避免"先算出很小的 p 再取 log"的精度损失。

## 6.4 原文"标准实现"代码逐行拆解（并纠正原文注释）

```cpp
__aicore__ void StandardSoftmax(LocalTensor<half> scores, int len) {
    half max_val = ReduceMax(scores, len);              // ① 求最大值
    for (int i = 0; i < len; i++) {
        scores[i] = exp(scores[i] - max_val);           // ② 减最大值后 exp
    }
    half sum = ReduceSum(scores, len);                  // ③ 求和
    for (int i = 0; i < len; i++) {
        scores[i] /= sum;                               // ④ 相除
    }
}
```

逐行：这段代码**已经做了减最大值**，所以按 6.3 的分析，它算出的每一项都在 (0, 1]，**不可能溢出**。但原文在第 ② 行的注释写道"仍然会溢出"——**这是 Way.md 里一处明确的概念错误，注释与它自己的代码自相矛盾**。可能的误解来源：作者想说的是"即使数值稳了，`len` 很大时整行放不进 UB、且中间结果要反复读写 HBM"——那是**容量与访存**问题，不是溢出问题。把两个问题分清至关重要，因为它们的解法不同：溢出靠减最大值（数学），容量靠分块（结构）。下一段的分块实现，解决的是后者；它的数值稳定性，靠的仍是减最大值 + FP32，并没有发明新的防溢出魔法。

另外两个细节：② 与 ④ 是两个全量循环，数据要在 UB 里过两遍（若放不下还要落 HBM）；`sum` 用 `half` 累加，len 很大时有 5.5 节式的误差累积问题（长链累加应 FP32）——原文的改进版正是冲着这两点去的。

## 6.5 原文"分块稳定实现"代码逐行拆解

```cpp
__aicore__ void StableSoftmax(LocalTensor<half> scores, int len) {
    constexpr int BLOCK_SIZE = 1024;
    // 1. 全局最大值（用 FP32 累加器）
    float global_max = -INFINITY;
    for (int block = 0; block < len; block += BLOCK_SIZE) {
        half local_max = ReduceMax(&scores[block], BLOCK_SIZE);
        global_max = max(global_max, (float)local_max);
    }
    // 2. Log-Sum-Exp（数值稳定）
    float log_sum = 0.0f;
    for (int block = 0; block < len; block += BLOCK_SIZE) {
        for (int i = 0; i < BLOCK_SIZE; i++) {
            float val = scores[block + i];
            log_sum += exp((val - global_max));  // FP32 计算
        }
    }
    log_sum = log(log_sum);
    // 3. 最终归一化
    for (int i = 0; i < len; i++) {
        float val = scores[i];
        scores[i] = (half)exp((val - global_max) - log_sum);
    }
}
```

逐行：
1. **第一遍（求全局最大值）**：按 1024 一块遍历，每块先求局部最大值，再与全局最大值取大。`-INFINITY` 是"负无穷"初值，保证任何真实分数都能把它顶掉。注释说"用 FP32 累加器"——求最大值其实没有累加，这里指的是 `global_max` 用 float 存，措辞小瑕疵，不影响理解。
2. **第二遍（求平移后的指数和）**：同样分块，每项先转 float 再做 `exp(val - global_max)` 累加进 FP32 的 `log_sum`（变量名起早了，此刻它还只是"指数和"，下一行取 log 后才名副其实）。FP32 累加的道理：65536 项相加，FP16 的舍入误差会滚雪球且大数吃小数，FP32 把误差压低约三个数量级（机器精度 $6\times10^{-8}$ 对 $5\times10^{-4}$）。
3. `log_sum = log(log_sum)`：把指数和变成 LSE 的后半段（→ 6.3 的式子，这里 $m$ 已在每项里减过，所以只剩 $\log\sum e^{x-m}$ 这一截）。
4. **第三遍（归一化）**：逐项算 $\exp((x_i - m) - \text{LSE}_{shifted}) = p_i$ 写回。注意它没有分块（小瑕疵之二：与前两遍风格不一致，示意代码常见）。
5. **结构定性**：这是"**三遍扫描 + 需要预先知道全局最大值**"的分块法——它解决了 UB 放不下整行的问题（每次只处理一块），但数据仍要扫三遍、且第一遍必须等全行最大值确定后才能开始后两遍。它与 Flash Attention 的**在线 Softmax** 的区别是：在线法只需一遍扫描，边读块边用修正因子 $\ell_{new} = \ell_{old} e^{m_{old}-m_{new}} + \ell_{blk} e^{m_{blk}-m_{new}}$ 更新统计量（最大值可以后到、旧账乘因子修正）。对照关系在第 8 章实验 D-9 里拆。把两者分清：**Way.md 这段是"分块三遍法"，llama 实验里的是"在线一遍法"，后者更先进，也是 Flash Attention 的正身。**

## 6.6 实验 D-7：把 Way.md 自己的精度测试真跑一遍（真实输出）

Way.md 在本节末尾给了一段 numpy 测试：造 65536 长的 FP16 随机分数、把第一个元素设成 15.0（逼近溢出边界）、数两种实现的 NaN 个数。原文只给了代码、没给运行结果。我们按它的设定实际运行（随机种子固定为 0 以便复现；朴素版 = 直接 exp 不减最大值，稳定版 = 先减最大值且 FP32 计算）：

```
naive : NaN count = 1 | Inf count = 1
stable: NaN count = 0 | max abs err vs FP64 ref = 8.94e-07
exp(15) = 3269017.0  > FP16 max 65504 -> True
```

逐行读这组真实输出：
1. `exp(15) = 3,269,017`，是 FP16 上限 65504 的约 50 倍——溢出不是擦边，是碾压。
2. 朴素版：`Inf count = 1`（就是 scores[0] 那一项 exp 后变 inf）；`NaN count = 1`——只有 1 个 NaN，位置正是第 0 项（inf/inf）；其余 65535 项的结果是 exp(有限值)/inf = **0**。也就是说朴素版的输出是"一项 NaN、其余全 0"，和恒等于 1 的概率和完全对不上。**这就是数值溢出的真实杀伤形态：不是程序崩溃，而是悄无声息地给出全错的结果**——比崩溃更危险，因为它能混过"没报错"的检查。所以精度验证必须查 NaN 计数与误差，不能只看程序跑没跑完。
3. 稳定版：NaN = 0；与 FP64 高精度参考的最大绝对误差 $8.94\times10^{-7}$（概率本身量级约 $10^{-5}$，这个绝对误差完全健康）。减最大值 + FP32 累加，两招的疗效在这组数字里一目了然。
4. 复现提醒：原文测试用的是 `np.random.randn`（标准正态），分数主体在 ±4 以内，真正引爆的只有人为设的 15.0——这正是"极端输入测试"的正确姿势：正常分布打底 + 手工埋一个边界值。

## 6.7 本章要点

- Softmax 溢出的链条：exp 爆炸增长 → 超 FP16 上限 65504 → inf → NaN 传染 → 全行作废且不报错。
- 防溢出靠数学：平移不变性（减最大值结果不变、每项 ≤ 1），不是靠分块。
- 分块解决的是容量与访存：Way.md 的是三遍法；Flash 的在线法是一遍法（修正因子），见第 8 章。
- 累加用 FP32 的理由是误差随项数累积，与溢出是两个独立的问题、三套独立的解法，不要混为一谈。
- 数值代码的验收三件套：极端输入、高精度参考、NaN 计数 + 最大误差。

---

# 第 7 章 · 文末总效果表逐行拆解

Way.md 结尾给了一张"完整优化效果对比"表（自称"LLaMA-2 70B 推理实测数据"）。逐行拆它，并做内部验算。

```
优化技术                   延迟      峰值显存    精度损失
─────────────────────────────────────────────────────
Baseline                  125ms     48.2 GB     -
+ 手写汇编                 98ms      48.2 GB     0%
+ Layout 零拷贝            85ms      41.5 GB     0%
+ Atomic 两阶段            78ms      41.5 GB     0%
+ Bank Conflict 消除       62ms      41.5 GB     0%
+ Workspace 池化           62ms      32.8 GB     0%
+ 稳定 Softmax             58ms      32.8 GB     < 0.01%
总提升: 2.16x 速度, 32% 显存节省
```

**逐行对应回章节**：手写汇编 = 第 1 章；Layout 零拷贝 = 第 2 章；Atomic 两阶段 = 第 3 章；Bank 消除 = 第 4 章；Workspace 池化 = 第 5 章；稳定 Softmax = 第 6 章。这张表就是 Way.md 的"成绩单排版"：每节一行，按宣称的叠加顺序排列。

**内部验算（先查自洽）**：
- 速度：$125 / 58 = 2.155 \approx 2.16$x ✓ 与"总提升"一致。
- 显存：$(48.2 - 32.8) / 48.2 = 31.95\% \approx 32\%$ ✓。
- 分项降幅：汇编 -21.6%（125→98）、Layout -13.3%（98→85）、Atomic -8.2%（85→78）、Bank -20.5%（78→62）、池化 0%（只降显存 41.5→32.8，-21.0%）、Softmax -6.5%（62→58）。每行的归因方式是"只动这一项、其余不变"的串行叠加——真实工程里各项收益会互相重叠（比如访存优化的收益基数会互相吃掉），串行相加通常**高估**总收益，这是读一切"叠加表"的通用注意事项。

**三处需要点破的口径问题**：
1. **与实验包的 baseline 不是一回事**：`llama2_optimizer.py` 的 baseline 是 250 ms、终点 47.9 ms；Way.md 这张表是 125 ms → 58 ms。两个不同的起点、不同的终点、不同的技术清单（实验包是融合/Flash/混合精度/Tiling，Way.md 是汇编/Layout/Atomic/Bank/池化/Softmax）——它们是**两套独立的叙事**，不要混引、不要互相"印证"。看到"同一材料里两张总表对不上"，正确动作是分别标注来源，而不是挑一张信。
2. **稳定 Softmax 一行的延迟收益（62→58）归因可疑**：由第 6 章，稳定化本身不减少计算量，它的作用是"让长序列能算对"。把使能性收益计成速度收益，是文案手法；真实的长序列加速来自 Flash 的在线法（第 8 章 D-9），不在这一行里。
3. **精度损失列**：除 Softmax 外全标 0%——汇编/Layout/Atomic/Bank/池化确实都是"不改变数学结果"的优化（只改执行方式），标 0 在原理上成立；但工程验收仍要逐项跑误差对照（第 6 章的验收三件套），"原理上等价"不能替代"实测无差异"，尤其是 Atomic 两阶段改变了求和顺序（浮点不结合律，结果会有 $10^{-7}$ 量级的位差，标 0% 是约数口径）。

**结论**：这张表适合当"Way.md 六节的索引 + 愿景汇总"来读，不适合当实测战报引用。它内部算术自洽，归因方式偏乐观，口径与实验包独立——这三句话就是读它的完整方法。

---

# 第 8 章 · 文末"四项技术突破"逐项拆解（实验包的三个实验在此归位）

Way.md 文末列了四项"独特技术"：① Bank Conflict 精确消除 ② Roofline 自动分析 ③ Flash Attention 昇腾版 ④ 4D Tiling 自动搜索。其中 ① 已在第 4 章连同实验 D-4 拆完（结论：GCD 定理是真的、工具实现有边界 bug 与修复失效、96.9% 是 bug 产物）。本章拆 ②③④，把实验包剩下的两个实验（profiler、llama 的 stage2/stage4）拆开放进来。

## 8.1 突破 2 · Roofline 自动分析 —— 实验 D-8：ascend_profiler.py 拆解

### 8.1.1 先补数学：Roofline 模型三公式

- 算术强度 $I = \text{FLOPs} / \text{Bytes}$：每搬 1 字节能算几下。MatMul $[M,K]\times[K,N]$ 的 FLOPs $= 2MNK$（每个输出元素是一个长度 K 的点积：K 次乘 + K 次加）；逐元素算子的 $I$ 恒为零点几（如 FP16 向量加：FLOPs $=N$，Bytes $= 6N$，$I = 0.167$）。
- 可达性能 $P = \min(P_{peak},\ B \cdot I)$：带宽给一条斜线（$B\cdot I$）、算力给一条水平线（$P_{peak}$），取矮的——形状像屋顶，故名 Roofline。
- 脊点 $I^* = P_{peak} / B$：两线交点。$I < I^*$ 是访存瓶颈（Memory-Bound），$I > I^*$ 是计算瓶颈（Compute-Bound）。按实验包的硬件假设（$P_{peak} = 320$ TFLOPS，$B = 1228.8$ GB/s）：$I^* = 320\times10^{12} / 1228.8\times10^{9} = 260.42$。

### 8.1.2 工具拆解（关键代码标注）

```python
@dataclass
class HardwareSpec:                    # 硬件假设表（引用前按芯片子型号核对）
    peak_compute_fp16: float = 320e12  # 320 TFLOPS
    peak_bandwidth: float = 1228.8e9   # ≈1.23 TB/s
    l2_cache_size: int = 2 * 1024 * 1024
    ub_size: int = 512 * 1024
    num_cores: int = 32
    cube_shape = (16, 16, 16)          # ← 第 8.3 节 Tiling 的微核尺寸就是它

def roofline_analysis(self, flops, memory_bytes, duration_us):
    duration_sec = duration_us / 1e6                    # µs → s（单位对齐！）
    actual_gflops = (flops / duration_sec) / 1e9        # 实测算力
    ai = flops / max(memory_bytes, 1)                   # 算术强度（max 防除零）
    ridge_point = peak_compute / peak_bandwidth         # 260.42
    if ai < ridge_point:  bottleneck, potential = "Memory-Bound",  B * ai
    else:                 bottleneck, potential = "Compute-Bound", P_peak
    efficiency = (actual_gflops / 1e3) / potential      # 先把 GFLOPS 换 TFLOPS 再相除
```

文件其余部分：`KernelMetrics` 数据类预留了核利用率、L2 命中率、Bank 冲突率等字段，但**没有实现**从 msprof 填充它们的逻辑；导入的 `subprocess/pandas/numpy/json` 也未被使用。所以"自动分析"的实际成色是：**一个实现了 Roofline 核心公式的计算器**，"自动"二字超前于实现。公式本身是对的，下面验算。

### 8.1.3 运行与手算对照（真实输出）

自带示例：`flops = 2×2048³`，`memory_bytes = 3×2048×2048×2`，`duration_us = 1200`。

```
📊 Roofline Analysis:
   Arithmetic Intensity: 682.67 FLOP/Byte
   Ridge Point: 260.42 FLOP/Byte
   🟢 Bottleneck: Compute-Bound
   📈 Theoretical Peak: 320.00 TFLOPS
   ⚡ Efficiency: 4.5% of roofline
```

手算互验：$I = 17{,}179{,}869{,}184 / 25{,}165{,}824 = 682.67$ ✓；$682.67 > 260.42$ → Compute-Bound ✓；实测算力 $= 1.718\times10^{10} / 1.2\times10^{-3} = 14.32$ TFLOPS；效率 $= 14.32/320 = 4.5\%$ ✓。三项全对——工具的核心公式可信。
对照实验包文档：部署清单声称该示例应输出 AI 341.33、效率约 78%——与工具自身输出不符（341.33 恰为 682.67 之半，疑似 FLOPs 漏乘 2；78% 反推耗时约 69 µs，与给定的 1200 µs 矛盾）。**"Roofline 自动分析"这项突破的正确评价：模型与实现（核心函数）成立；配套文档的示例数字错误；"自动"限于公式计算，未接 msprof。**

## 8.2 突破 3 · Flash Attention 昇腾版 —— 实验 D-9：llama2_optimizer.py 的 stage2 拆解

### 8.2.1 先分清三个东西：标准 Attention、Way.md 的分块 Softmax、Flash Attention

- 标准 Attention：$O = \text{softmax}(QK^T/\sqrt d)V$，中间矩阵 $S, P$ 是 $N\times N$，要写回 HBM 再读回（N=4096 时单层单头 S 就有 32 MB，流量约 4 趟 × 32 MB）。贵在搬运，不在计算。
- Way.md 第 6 章的分块 Softmax：三遍扫描解决"整行放不下"，仍是独立算子层面的改进。
- Flash Attention：把"打分 → Softmax → 乘 V"**融合成一个分块循环**，$S, P$ 永不落 HBM；Softmax 用**在线法**一遍完成。它 = 分块 + 在线 Softmax + 融合，三件事缺一不可。

### 8.2.2 在线 Softmax 的核心公式（与第 6 章三遍法的区别就在这里）

分块读入分数时维护运行最大值 $m$ 与运行指数和 $\ell$。新块带来更大的最大值时，旧账按新基准重算——靠的是第 6 章的平移不变性：换基准 = 每项同乘 $e^{m_{old}-m_{new}}$。

$$\ell_{new} = \ell_{old}\cdot e^{m_{old}-m_{new}} + \ell_{blk}\cdot e^{m_{blk}-m_{new}}, \qquad acc_{new} = acc_{old}\cdot e^{m_{old}-m_{new}} + \sum_{新块} e^{x-m_{new}} v$$

数字验证（分数 $(1,3\,|\,2)$）：块 1：$m=3, \ell = e^{-2}+1 = 1.1353$；块 2：$m_{blk}=2, \ell_{blk}=1$；合并：$m_{new}=3$，$\ell = 1.1353\times e^0 + 1\times e^{-1} = 1.5032$；直算：$e^{-2}+1+e^{-1} = 1.5032$ ✓ 严格相等——在线法不是近似，是换序。

### 8.2.3 stage2 示意代码拆解（找三行关键行）

实验包 stage2 的 `code_change` 是一段 Ascend C 示意代码，关键行与公式的对应：
- `correction = Exp(max_vals - new_max)` → 修正因子 $e^{m_{old}-m_{new}}$；
- `acc *= correction` → 旧累加器换基准；
- `sum_exp = sum_exp * correction + new_sum` → $\ell$ 的合并式。
能对上这三行，就抓住了 Flash 的数学心脏。其余瑕疵（用块内最大值直接当 $m_{new}$、累加下标不完整）属示意简化，真实实现以官方 FlashAttention 类算子与原论文为准。

### 8.2.4 这一"突破"的成色

stage2 在脚本里只做了一件事：把延迟乘以 0.55（180 → 99 ms）。所以实验包对 Flash 的呈现是"**原理示意 + 收益估计**"，不是昇腾实现本身。Way.md 称"Cube Unit 特定优化（16x16x16 FMA）、1.8x 长序列加速"——16×16×16 是 profiler 里 `cube_shape` 的口径（Cube 微核尺寸），方向真实；1.8x 与脚本的阶段内加速 $180/99 = 1.82$x 恰好同源，再次说明两套材料的数字出自同一套估计。评价：**思想与公式成立且重要；"昇腾版已实现"的表述超前于材料内容；收益数字按估计对待，序列越长越可信、短序列会缩水。**

## 8.3 突破 4 · 4D Tiling 自动搜索 —— 实验 D-10：llama2_optimizer.py 的 stage4 拆解

### 8.3.1 先补原理：Tiling 为什么有效（一个推导）

朴素 MatMul 里 A 的每个元素要被 N 列重复取用，若每次都走 HBM，流量爆炸。Tiling 把矩阵切成能塞进高速存储的块，块驻留期间把相关计算做完。方块 $b\times b$ 的块级算术强度：计算 $2b^3$、搬运 $2b^2$ 个 FP16 元素 $= 4b^2$ 字节 → $I_{tile} = b/2$。**块越大、复用越足**，上限被各级容量卡住，于是分级：寄存器微块 / UB 中块 / L2 大块——这就是"4D/多级 Tiling"的全部来历。

### 8.3.2 stage4 参数的容量验算（把原文参数亲手算一遍）

原文参数：微核 $16\times16\times16$（= `cube_shape`，Cube 一口的大小）；UB 块 $128\times128$、K 取 64；L2 块 $512\times512$、K 取 128。
- UB（512 KB）：A 块 $128\times64\times2 = 16$ KB + B 块 $64\times128\times2 = 16$ KB + C 累加 $128\times128\times4$（FP32 累加）$= 64$ KB = **96 KB** ✓ 放得下，余量可做双缓冲（边算边预取下一块，藏搬运延迟）。
- L2（2 MB）：A 块 $512\times128\times2 = 128$ KB + B 块 $128\times512\times2 = 128$ KB + C 块 $512\times512\times4 = 1$ MB ≈ **1.25 MB** ✓ 但已接近上限——参数止步于 512 不是随意，是被 C 块的 $M\times N\times4$ 字节逼出来的。
**这就是"自动搜索"真正要搜的东西：在容量不等式 $\sum \text{块字节} \le \text{容量} \times \text{安全系数}$ 内，找让实测最快的组合。** 实验包里并没有实现这个搜索过程（stage4 同样只乘了 0.78：61.4 → 47.9 ms），"自动搜索"是路线图而非已交付功能。

### 8.3.3 "K 在内层"与命中率宣称的读法

原文称循环顺序让 K 在最内层"允许流水线"、L2 命中率达 92%。精讲：K 内层意味着 C 块常驻累加（C 不反复读写），对 C 友好；代价是 A/B 流式经过。顺序没有绝对优劣，取决于数据复用结构与流水线——把它当"一种有理由的选择"来读，并用实测命中率验收。92% 与" DDR 访问减少 3.2x"均无原始数据，按估计对待。评价：**分级分块与容量算账的方法成立且是真功夫；"自动搜索已实现"超前；参数本身经得起验算（这是四项突破里数字最扎实的一处）。**

## 8.4 四项突破的总评（给初学者的收束表）

| 突破 | 核心思想是否成立 | 材料实际交付 | 数字可信度 |
|---|---|---|---|
| 1 Bank 精确消除 | 成立（GCD 定理） | 评估函数（正常区间可用） | 工具实测为准；96.9% 是 bug 产物 |
| 2 Roofline 自动分析 | 成立（三公式） | 核心计算函数 | 函数输出可信；文档示例数字错误 |
| 3 Flash Attention | 成立（在线 Softmax） | 原理示意 + 三行关键代码 | 1.8x 为估计，长序列方向可信 |
| 4 4D Tiling | 成立（分级 + 容量约束） | 一组经得起验算的参数 | 参数可信；"自动搜索"未实现；92% 待测 |

读完这张表，你应该形成的总判断是：**Way.md 的知识地图是对的、主线是真的；它的自我评价（"已实现、已实测、业界首个"）系统性超前于随附材料。** 把地图学走、把评价打折、把每个数字追问来源——这就是这份精讲希望你带走的全部能力。

---

# 附录 A · 全部实验复现清单（命令 + 真实预期输出摘要）

| 实验 | 命令 | 你应该看到（真实） |
|---|---|---|
| D-1 反汇编 | `g++ -O0 -std=c++17 bce_fixed.cpp -o bce_O0 && objdump -d bce_O0` 找 gcd | `idivl`（取模）、`cmpl+jne`（循环）；analyze_conflict 里 `imul` 与 `sar $0x5`（÷32 变移位）；-O2 时 gcd 被内联消失 |
| D-2 Layout | 按 2.5 的 Python 模拟 | $(0,1,0,0)$：NCHW 偏移 8、NHWC 偏移 1；末元素两边都是 47 |
| D-3 Atomic | 按 3.4 的单位模型计算 | 32 核：原子 320、两阶段 38、树形 16 单位 |
| D-4 BCE | `g++ -O3 -std=c++17 bank_conflict_eliminator.cpp -o bce` | 先报错缺 `<cstdio>`；补后运行：案例 1 冲突 2、降低 0.0%；扩展表 stride=1 被误判 32、stride=528 为 1、mask 只有 0x1/0x1F |
| D-5 Hook | 按 5.5 的三条 gcc + `LD_PRELOAD=... ./app` | 正常输出 42 一行；注入后多两行 hook 日志，结果仍 42 |
| D-6 池化 | 按 5.6 的 Python 模拟 | 需求 [8,4,8,16,4,16]：各备一份 56 MB；池峰值 24 MB、系统分配 2 次、复用 4 次 |
| D-7 Softmax | 按 6.6 的 numpy 脚本（种子 0） | 朴素版 NaN=1、其余全 0；稳定版 NaN=0、最大误差 8.94e-07 |
| D-8 Roofline | `python ascend_profiler.py` | AI 682.67、脊点 260.42、Compute-Bound、效率 4.5% |
| D-9/D-10 llama | `python llama2_optimizer.py` | 180.0 → 99.0 → 61.4 → 47.9 ms（乘数 0.72/0.55/0.62/0.78 的连乘，非实测） |

# 附录 B · 练习题（附完整解答，只围绕 Way.md）

1. **（第 1 章）** 为什么说"源码一行 ≠ 一条指令"？举 D-1 的一个例子。
   答：源码里 `bank_stride = byte_stride / 32` 一行，在汇编里是 `sar $0x5` 一条移位（编译器把 ÷32 换成右移 5 位）；而源码里一行 `Add(...)` 可能展开成多条指令。评价性能必须看编译产物。
2. **（第 2 章）** Shape $[1, 4, 3, 5]$ 的 NCHW Stride 是多少？元素 $(0, 2, 1, 4)$ 的偏移？
   答：Stride $= [4\times3\times5, 3\times5, 5, 1] = [60, 15, 5, 1]$。偏移 $= 0\times60 + 2\times15 + 1\times5 + 4 = 39$。
3. **（第 3 章）** 64 个核用全局原子汇总，按 D-3 模型要多少单位？两阶段 + 树形呢？
   答：原子 $64\times10 = 640$；树形 $1 + 5 + \log_2 64 \times 2 = 18$。
4. **（第 4 章）** FP16 矩阵行长 384，逐列访问的冲突因子？给出补边方案。
   答：块步长 $= 384\times2/32 = 24$，$\gcd(24,32) = 8$。补 16 个元素 → 行长 400，块步长 $\lfloor 800/32 \rfloor = 25$，$\gcd(25,32)=1$ 无冲突；代价 $16/384 = 4.17\%$。
5. **（第 4 章）** 为什么 BCE 对 stride=1（FP16）给出 conflict=32？这个结果错在哪？
   答：字节步长 2 < 32，整数除法得块步长 0，$\gcd(0,32)=32$。错在没有处理"步长小于一个块"的情形：此时相邻访问落在同一块内、根本不存在跨 Bank 排队，应单独判定为无冲突。
6. **（第 5 章）** 池化为什么对"同时活着"的 Workspace 没用？Way.md 的池缺了什么才敢上生产？
   答：池省的是"先后使用"的复用；同时活着的块必须同时有地，峰值省不掉。缺：锁（或按 Stream 分池）、碎片整理、释放合法性检查。
7. **（第 6 章）** 用平移不变性证明：对 $x=(10,12)$，减最大值前后 Softmax 相同，并算出结果。
   答：$p = (e^{10}, e^{12})/(e^{10}+e^{12})$；同减 12：$(e^{-2}, 1)/(e^{-2}+1)$，分子分母同乘 $e^{12}$ 即回到原式。数值：$e^{-2} \approx 0.1353$，和 $1.1353$，$p \approx (0.119, 0.881)$。且直算时 $e^{12}$ 已超 FP16 上限，减最大值同时解决溢出。
8. **（第 7 章）** Way.md 总表的总提升 2.16x 是怎么验算的？为什么它不能和 llama 脚本的 5.22x 互相印证？
   答：$125/58 = 2.155 \approx 2.16$ ✓ 自洽。但两表的 baseline（125 vs 250 ms）、技术清单、终点都不同，是两套独立叙事；自洽只证明没算错，不证明测过。
9. **（第 8 章）** 一个算子 FLOPs $= 3\times10^9$、Bytes $= 6\times10^7$、实测 200 µs。用 D-8 的工具口径判断瓶颈与效率。
   答：$I = 50 < 260.42$ → Memory-Bound；可达 $= 1228.8\times50 = 61.44$ TFLOPS；实测 $= 3\times10^9/2\times10^{-4} = 15$ TFLOPS；效率 $= 15/61.44 = 24.4\%$。
10. **（第 8 章）** UB 块改为 $64\times64$、K 取 128（FP16 输入、FP32 累加），验算占用。
    答：A：$64\times128\times2 = 16$ KB；B：$128\times64\times2 = 16$ KB；C：$64\times64\times4 = 16$ KB；合计 48 KB < 512 KB ✓。

# 附录 C · Way.md 勘误清单（只列 Way.md 本身的问题）

| # | 位置 | 问题 | 正确口径 |
|---|---|---|---|
| 1 | 问题 1 汇编注释 | `vadd.f16` 注释写"单精度" | f16 是半精度；指令名 `vadd.f16.fma` 为示意，未在公开文档确认 |
| 2 | 问题 2 函数名 | 名为 ZeroCopy，函数体有一次 H2D 拷贝 | 省的是格式转换趟，不是上设备趟；API 签名为示意 |
| 3 | 问题 3 措辞 | 称 Atomic 串行化为"硬件 Bug" | 是原子语义的固有代价；`__syncthreads` 是 CUDA 名词，昇腾需用自家跨核同步 |
| 4 | 第二节场景 | "stride=32 → 32 路冲突、带宽剩 1/32" | 元素步长 32（FP16）对应块步长 2、冲突 2；32 路对应块步长 32（如行长 512） |
| 5 | 第二节解法 | "素数 Stride 33" | 33 非素数；起作用的是与 32 互质（奇数块步长） |
| 6 | 第二节 mask 函数 | 宣称按步长算最优 mask | 实际只有 0x1 / 0x1F 两种输出（D-4 实测印证） |
| 7 | 第二节测量脚本 | 按 CSV 第 6 列取冲突率；85%→3% | 列号写死脆弱，应按列名；百分比无原始数据支撑 |
| 8 | 第三节安装代码 | GOT 改写段呈现为可用代码 | 是骨架示意；签名有省略；池缺锁与分 Stream |
| 9 | 第四节注释 | "减最大值后仍会溢出" | 错误：减最大值后每项 ≤ 1；分块动机是容量/访存 |
| 10 | 第四节实现 | 称"分块 Softmax + LSE"为最终解 | 它是三遍法；一遍在线法（Flash）在实验包 stage2，Way.md 未给出 |
| 11 | 文末总表 | 称"LLaMA-2 70B 实测"、Softmax 行计速度收益 | 内部自洽但无测量方法与原始数据；稳定化是使能项而非加速项；与实验包总表口径独立 |
| 12 | 文末突破 | "业界首个""自动搜索"等表述 | GCD 定理、Roofline 公式、Tiling 参数成立；"首个/已实现自动搜索"超前于随附材料 |

---

*文档版本：Way.md 精讲 v1（2026-11-16）。只精讲 Way.md 一份文件，实验拆解自 v1.0.zip（`ascend_profiler.py`、`bank_conflict_eliminator.cpp`、`llama2_optimizer.py`）及同机制 CPU 小实验；所有标注实验编号的输出均为本机真实运行结果，设备级结论需在昇腾 910B 上另行验证。*
