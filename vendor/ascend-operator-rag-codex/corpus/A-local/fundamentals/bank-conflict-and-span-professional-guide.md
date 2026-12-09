# 专题精讲：Bank 冲突专业技巧集 + 严格串行（Span 兜底）专业解法

> 本文是《Way.md 逐节精讲》第 4 章进阶部分（4.9、4.10）的独立展开版：上篇把四种专业消冲突技巧逐个讲透并配代码案例；下篇把"输入无法预取、只能严格串行"的 Span 兜底问题做成完整的解法手册——七级解法每一级都有原理、代码案例、算账和边界。文中代码均为 **Ascend C 风格示意代码**（函数名、标志位用法按公开编程模型书写，用于表达结构，落地时以目标 CANN 版本文档为准）；所有定量结论来自文中标注的步模型实验（实验 D-11，参数为教学示意值，排序由结构决定，真机以 msprof 标定为准）。

---

# 上篇 · 专业消冲突技巧集

## 0. 前置回顾（30 秒版）

教学模型：UB 由 32 个 Bank 组成，按每 32 字节一块轮流映射，$\text{Bank 号} = \lfloor \text{字节地址}/32 \rfloor \bmod 32$。同一拍挤到同一个 Bank 的请求要排队，**冲突因子 = 同一 Bank 挤的请求数**。

**GCD 定理**：固定块步长 $s$ 的访问流，冲突因子 $= \gcd(s, 32)$。推论：块步长为奇数 ⇒ 无冲突。

**基线招（Padding）**：每行补 1 个块宽（FP16 补 16 个元素），让行块步长变奇数。代价：每行多 1 块空间，行越长占比越小（行长 256 块步长 16→17，代价 6.25%；行长 2048 时只 0.78%）。

下面四种技巧是 Padding 之外的专业工具箱，按"改什么"分类：**改映射（Swizzle）、改排布（Skew）、改访问（绕开）、改相位（错开）**。

## 技巧 1 · XOR Swizzle（改映射）：零空间代价的打散

### 1.1 公式与证明

存取第 $r$ 行第 $c$ 块时，不用物理块号 $c$，而用：

$$\text{物理块号} = c \oplus (r \bmod 32)$$

$\oplus$ 是按位异或。为什么有效（一行证明）：固定列 $c$、遍历行 $r$，物理块号为 $c \oplus r$；异或同一常数是**双射**（$r_1 \neq r_2 \Rightarrow c \oplus r_1 \neq c \oplus r_2$，因为再异或一次 $c$ 就还原），所以 32 行恰好落进 32 个不同 Bank，逐列访问冲突因子 = 1。且**不花一字节额外空间，行长不必为奇数**——这是它对 Padding 的核心优势。

### 1.2 数字实例（实算）

取列 $c = 5$、行 $r = 0..7$，Bank 号（块号 mod 32，此处块号 < 32 故即块号本身）：

| 行 r | 无变换 | XOR Swizzle：$5 \oplus r$ | Skew（技巧 2）：$(5 + r) \bmod 32$ |
|---|---|---|---|
| 0 | 5 | 5 | 5 |
| 1 | 5 | 4 | 6 |
| 2 | 5 | 7 | 7 |
| 3 | 5 | 6 | 8 |
| 4 | 5 | 1 | 9 |
| 5 | 5 | 0 | 10 |
| 6 | 5 | 3 | 11 |
| 7 | 5 | 2 | 12 |

无变换时 8 个请求全挤 Bank 5（冲突 8）；两种变换都把它们摊到 8 个不同 Bank（冲突 1）。注意 Swizzle 的序列是"乱序摊开"（5,4,7,6,1,0,3,2），Skew 是"平移摊开"——记住这个差别，1.4 会用到。

### 1.3 代码案例：swizzle 化的存与取

```cpp
// 示意代码：UB 内一块 [rows][rowBlocks] 的 FP16 缓冲，块 = 32 字节 = 16 个 FP16
// 物理块偏移：第 r 行第 c 块 → c ^ (r & 31)
__aicore__ inline int SwzBlock(int r, int c) { return c ^ (r & 31); }

// 存入第 r 行（整行向量写，逐块落位）
__aicore__ void StoreRowSwizzled(LocalTensor<half> ub, int r,
                                 LocalTensor<half> src, int rowBlocks) {
    for (int c = 0; c < rowBlocks; ++c) {
        // 把 src 的第 c 块写到 ub 第 r 行的第 SwzBlock(r, c) 块
        DataCopy(ub[(r * rowBlocks + SwzBlock(r, c)) * 16],
                 src[c * 16], 16);
    }
}

// 逐列读第 c 列（原本冲突最重的访问）→ 每行落到不同 Bank
__aicore__ void LoadColumnSwizzled(LocalTensor<half> ub, int c,
                                   LocalTensor<half> dst, int rows, int rowBlocks) {
    for (int r = 0; r < rows; ++r) {
        dst.SetValue(r, ub.GetValue((r * rowBlocks + SwzBlock(r, c)) * 16));
    }
}
```

逐点说明：

1. **存取必须同公式**：`StoreRowSwizzled` 与 `LoadColumnSwizzled` 用同一个 `SwzBlock`。任何一处漏改，读到的就是别人的块——这类 bug 不报错、只错数据，必须靠"公式只写一处、存取共用"来防。
2. **粒度是块**：swizzle 换的是块与块的位置，块内 16 个元素顺序不动。所以它只影响"以块为单位的访问模式"（逐列、步长访问），块内连续读不受影响。
3. **代价**：每个块多一次异或（标量算术，可忽略量级）；真正的代价在 1.4。

### 1.4 代价与边界（什么时候别用）

- **矩形块访问被打散**：swizzle 后一行内相邻块的物理位置不再相邻（看 1.2 的乱序序列）。若后续要把一整行/一整块矩形用一次 DMA 搬出，突发（burst）会被切碎，DMA 效率受损。**判据**：这块缓冲的消费者是"逐列/步长向量访问" → Swizzle 合适；消费者是"整块 DMA 进出" → 别用，用 Padding 或 Skew。
- **布局必须自有**：与 Padding 同条件——存取双方都由你掌控时才能改映射。输入张量是外部给定的原始布局时，Swizzle 只能用在"你自己在 UB 里建的中间缓冲"上。
- **行数 > 32 时**：公式里是 $r \bmod 32$，第 32 行与第 0 行同相位——逐列读 64 行时冲突因子是 2 不是 1（每 Bank 两行）。要更强，可用 $r$ 的更高位参与异或（如 $c \oplus (r \bmod 32) \oplus ((r/32) \bmod 32)$ 之类），但先确认访问流真的跨 32 行同拍发出，再决定要不要加复杂度。

## 技巧 2 · 倾斜存储 Skew（改排布）：行内旋转，零空间代价

### 2.1 公式与直觉

第 $r$ 行整体旋转 $r$ 块存储：第 $r$ 行第 $c$ 块存到物理列 $(c + r) \bmod W$（$W$ = 行宽块数）。逐列访问时第 $r$ 行的物理块号 $= c + r$，随 $r$ 遍历全部余数 → 冲突 1（数字实例见 1.2 的右列）。与 Swizzle 的差别：Skew 是**平移**不是乱序——一行内的块序只是被旋转，相对顺序保持。所以它对"整行连续读"友好得多：最多被切成两段（尾段 + 头段）。

### 2.2 代码案例：旋转存入与两段读出

```cpp
// 示意代码：第 r 行存入时旋转 r 块（W = rowBlocks，要求 W >= 32 才能摊满全部 Bank）
__aicore__ void StoreRowSkewed(LocalTensor<half> ub, int r,
                               LocalTensor<half> src, int rowBlocks) {
    int shift = r % rowBlocks;                    // 本行旋转量
    int first = rowBlocks - shift;                // 第一段长度（块）
    // 物理布局：[src 的后 shift 块 ][ src 的前 first 块 ]，即逻辑块 c 落到 (c + shift) % W
    DataCopy(ub[(r * rowBlocks + shift) * 16], src, first * 16);
    if (shift > 0) {
        DataCopy(ub[r * rowBlocks * 16], src[first * 16], shift * 16);
    }
}

// 逐列读第 c 列：第 r 行的物理块 = (c + r) % W
__aicore__ half LoadElemSkewed(LocalTensor<half> ub, int r, int c, int rowBlocks) {
    int phys = (c + r) % rowBlocks;
    return ub.GetValue((r * rowBlocks + phys) * 16);
}
```

逐点说明：

1. **存入是两段 DMA**：旋转的本质是把一行拆成"后段搬到前面"。`shift = 0` 时退化成一段（第 0 行不旋转）。
2. **整行读出也是两段**（与存入对称，代码略）：先读物理 $[shift, W)$ 再读 $[0, shift)$。两段都是连续突发，DMA 效率基本无损——这是 Skew 对 Swizzle 的优势所在。
3. **行尾回绕是最容易写错的地方**：所有下标都要过 $(c + r) \bmod W$，漏一个取模就是越界或读串行。把取模封装进唯一的寻址函数（同 1.3 第 1 点）。

### 2.3 三种改排布手段的总对照

| 手段 | 空间代价 | 地址代价 | 整行/块 DMA | 逐列访问 | 主要风险 |
|---|---|---|---|---|---|
| Padding（补 1 块） | 每行 +1 块 | 无 | 友好（仍连续） | 冲突 1 | 浪费 UB；行宽全链路要一致 |
| Skew（行内旋转） | 0 | 取模 + 两段搬运 | 基本友好（两段） | 冲突 1 | 回绕下标易写错 |
| XOR Swizzle | 0 | 每块一次异或 | **不友好**（被打散） | 冲突 1 | 存取公式必须一致；块 DMA 碎裂 |

## 技巧 3 · 改访问，不改布局（绕开冲突）

布局由外部决定（输入张量、上下游约定）动不了时，不要硬改排布——改你访问它的形状。三招：

### 3.1 先转置、再计算

```cpp
// 示意代码：用二维 DataCopy 把 GM 中的 tile 以转置朝向搬进 UB
// 原始访问若直接在 GM/UB 上逐列算，每步都是大步长；转置后向量侧永远单位步长
DataCopyParams p;
p.blockCount = cols;          // 搬 cols 条
p.blockLen   = 1;             // 每条 1 个数据块（按元素类型换算）
p.srcStride  = (rows - 1);    // GM 侧：相邻条之间隔一整行 → 等价于逐列取
p.dstStride  = 0;             // UB 侧：紧挨着放 → 转置完成
DataCopy(ubTile, gmTile, p);  // 冲突/步长问题被 DMA 的突发模式吸收，不进计算
// 之后所有向量计算都在 ubTile 上以单位步长进行
```

要点：步长落在 DMA 参数里，由搬运引擎按突发处理；向量单元看到的永远是连续数据。代价是多一次转置搬运（通常远小于冲突的代价），且需要一块 tile 大小的 UB。

### 3.2 大步长 gather 拆成"连续搬 + UB 内重排"

逐个标量 `GetValue` 去 GM 上 gather，是最贵的访问（每次一整段 GM 延迟且阻塞标量流水，见下篇解法 2 的账）。专业写法：先把源区域**整段连续**搬进 UB（一次 DMA），再在 UB 内用向量/标量按索引重排——UB 内的随机访问便宜几个数量级。下篇解法 2 的"搬计划进 UB"是同一思想用在索引上。

### 3.3 合并小访问

冲突的定义是"同一拍挤在同一 Bank 的请求数"。若同一拍要读同行的 4 个元素且它们恰在同 Bank，拆成 4 次读就是 4 路冲突；合并成一次宽读（读整个块）再在寄存器里分发，请求数变 1。**能合并的请求先合并，再谈改布局**——这是成本最低的一招，检查顺序应排在改排布之前。

## 技巧 4 · 相位错开（改起始偏移）

GCD 定理只看步长、不看**起始相位**：两个各自无冲突的访问流，若起始块号相同且同拍交错，仍会撞 Bank。多流/多核共享 UB 区域时，给每个流的行起始加递增块偏移：

```cpp
// 示意代码：S 个流访问同一 UB 区域的不同行段，第 k 个流整体偏移 k 块
// 流 k 的第 r 行第 c 块物理位置 = base + k（块） + r * rowBlocks + c
__aicore__ inline int StreamOff(int stream, int r, int c, int rowBlocks) {
    return stream + r * rowBlocks + c;   // 只多一个加法，不改变任何步长
}
```

数字直觉：两个流同时逐列读 $c = 5$ 列，无错开时每拍两个请求同落 Bank 5（冲突 2）；流 1 偏移 1 块后落 Bank 6，与流 0 的 Bank 5 错开（冲突 1）。代价：一行缓冲的头部要多留 $S - 1$ 块的错位空间，且偏移量要写进 tiling 让所有流一致。**与技巧 2 同源**（Skew 是单流内按行错相位，相位错开是多流之间错相位）。

## 上篇选型流程（实战顺序）

1. 先查访问能不能合并（技巧 3.3）与转置（技巧 3.1）——不改布局的招先用；
2. 布局自有 → Padding（最简单、可验算）；
3. UB 空间紧 → Skew（还要整行 DMA）或 Swizzle（纯步长访问）；
4. 多流并行 → 叠加相位错开；
5. 每改一处，用 msprof 对照一次（看 Vector/MTE 利用率与流水气泡，不只看总时间），改动留 A/B 记录。

---

# 下篇 · 严格串行（Span 兜底）的专业解法

## 6. 问题背景：Span 是怎么来的

一类按形状分模式的内核（模式名如 Copy / Resident / Outer / Affine / Batch）会给每个模式设准入条件：rank、padding 规整度、width、行数等。形状不满足任何一条准入——rank 高、多轴混合 padding、width 不规整、行数太少——就落到"正确性优先"的兜底模式 Span；批量模式里单行项数超限（如超过 `kMaxRowTerms`）的行也会被退回 Span。Span 的执行形态是教科书式的严格串行：

```
读 → 等 → 算 → 等 → 读 → 等 → 算 → …   （没有任何重叠）
```

它的前提是"输入无法预取"：下一步读什么地址，依赖刚读回来的数据（索引、begin/strides、每行的项表都属于这类），所以不能像规则形状那样提前把下一块 DMA 发出去。本篇的解法阶梯就是对这个前提的逐层拆解。

## 7. 先把一拍迭代的时间拆开

Span 的一个迭代（处理一行/一项）由四段串起来：

$$T_{\text{iter}} = T_{\text{idx}} + T_{\text{addr}} + T_{\text{dma}} + T_{\text{comp}}$$

- $T_{\text{idx}}$：标量读索引/计划（`GetValue` 类 GM 标量读）。关键性质：**它会阻塞标量流水**——值没回来，后面的标量指令全停。一次就是一整段 GM 延迟。
- $T_{\text{addr}}$：由索引算地址的标量算术，便宜，但排在阻塞读后面，只能干等完才开始。
- $T_{\text{dma}}$：把数据 DMA 进 UB 的延迟 + 传输；发完立刻 `WaitFlag` 的话，延迟全额暴露。
- $T_{\text{comp}}$：向量计算，通常是四段里**最小**的一段。

严格串行时四段全额相加，总时间 $\approx N \times T_{\text{iter}}$。用下篇统一的教学参数（索引 200、地址 10、DMA 就绪 200、计算 40）代入：每项 450，其中计算只占 40（8.9%）。**优化的全部空间都在"让四段互相重叠、或把某段从循环里搬出去"，计算本身几乎没得压。**

## 8. 分清真假串行（动手前先归类）

| 类别 | 代码指纹（怎么认出来） | 能不能治 |
|---|---|---|
| 真依赖 | 下一项的**数据地址**由刚读回的索引决定（间接寻址/gather 本体） | 数据本身不能预取；但**索引流通常是顺序的**，可预取索引、提前算地址（→ 解法 2） |
| 假串行 A：同步过粗 | 每步后面跟 `PipeBarrier<PIPE_ALL>` | 能治：换成成对 `HardEvent` 标志（→ 解法 5） |
| 假串行 B：等待过早 + 在飞数 1 | `DataCopy` 后紧跟 `WaitFlag`/`DeQue`；队列深度 = 1 | 能治：迟等待 + 加深在飞数（→ 解法 1、3） |

现场经验：落到 Span 的代码里三类往往叠在一起，但**大头通常是假串行**。先归类再动手，避免对着真依赖死磕、或对着假串行改算法。

## 解法 1 · 迟等待（split-phase）：把等待搬到第一次使用之前

### 原理

DMA 硬件天生异步：`DataCopy` 发出即返回，数据在后台飞行；串行代码在发出后马上等待，亲手把异步退货成同步。迟等待只做一件事：**把等待点从"发出之后"搬到"第一次使用之前"**。等待语义先说清：`SetFlag<HardEvent::MTE2_V>(id)` 在搬入流水上打标记；`WaitFlag<HardEvent::MTE2_V>(id)` 只拦**向量流水**（标量流水、MTE2 都不受影响）——这正是空隙能被标量工作填满的硬件原因。

### 反例（Span 原样）与时间账

```cpp
// 示意代码：Span 式串行循环
for (int64_t i = 0; i < n; ++i) {
    int64_t idx = idxGm.GetValue(i);            // ① 标量读 GM：阻塞标量流水，一整段 GM 延迟
    int64_t addr = base + idx * rowElems;       // ② 算地址：便宜，但只能排在阻塞读后面
    DataCopyPad(buf, dataGm[addr], extParams);  // ③ 发 DMA：发出即返回（硬件本来是异步的）
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);      // ④ 立刻等：把异步又改回了同步，延迟全额暴露
    ComputeRow(buf, out, i);                    // ⑤ 计算：四段里最短的一段
}
```

```
标量流水: [①读索引 200][②地址 10]                                  [①下一项…]
MTE2:                  [③发 20]····飞行 180····
向量流水:                                     [④干等][⑤计算 40]
每项合计 = 200 + 10 + 200 + 40 = 450
```

### 改造一：等待点下移（填空隙）

把发出与第一次使用之间的无关工作（输出地址准备、循环记账、**上一项结果的搬出**，走 MTE3 与本次搬入无依赖）挪到等待之前：

```cpp
    DataCopyPad(buf, dataGm[addr], extParams);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    PrepareOutAddr(i);              // 与 buf 无关的标量工作
    StorePrevResult(i - 1);         // 上一项搬出（MTE3），在 DMA 飞行期间完成
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);   // 第一次用到 buf 之前，才等
    ComputeRow(buf, out, i);
```

诚实算账：可填工作 $W$、DMA 就绪延迟 $L$ → **暴露等待 $= \max(0, L - W)$**。本例 $W$ 只有几十、$L = 200$，每项仍暴露约 150–190。改造一是卫生习惯，不是主力——它把等待点放对位置，为改造二铺路。

### 改造二：一级前看（完全体）

真正的独立工作在**下一项**里。软件流水化：进入第 $i$ 轮先做第 $i+1$ 项的标量工作并发起它的 DMA，再回头等、算第 $i$ 项（它已经飞了整整一轮）：

```cpp
// 示意代码：一级前看（双缓冲槽 slot = i & 1，标志位随槽轮换）
// —— 序幕（prime）：先把第 0 项的 DMA 发出去，循环里才有东西可等
int64_t addr0 = base + idxGm.GetValue(0) * rowElems;
DataCopyPad(buf[0], dataGm[addr0], extParams);
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

for (int64_t i = 0; i < n; ++i) {
    const int cur = i & 1, nxt = cur ^ 1;
    if (i + 1 < n) {
        // 阶段 A（与第 i 项数据无关）：算第 i+1 项地址并发起它的 DMA
        int64_t addrN = base + idxGm.GetValue(i + 1) * rowElems;
        DataCopyPad(buf[nxt], dataGm[addrN], extParams);
        SetFlag<HardEvent::MTE2_V>(nxt == 0 ? EVENT_ID0 : EVENT_ID1);
    }
    // 阶段 B：这时才等第 i 项 —— 它已经飞了整整一轮迭代
    WaitFlag<HardEvent::MTE2_V>(cur == 0 ? EVENT_ID0 : EVENT_ID1);
    ComputeRow(buf[cur], out, i);   // 阶段 C：计算（同时第 i+1 项在飞）
    StoreResult(out, i);            // 搬出走 MTE3，与下一轮搬入互不阻塞
}
```

要点：① 双缓冲是前提（在飞数 = 2 是解法 3 的起点）；② **两个在飞 DMA 绝不能共用一个 EVENT_ID**——第二次 `SetFlag` 会让第一次的等待失去对象，症状是偶发读错数据；③ 序幕不可省，没 prime 就等是等空标志。稳态账：每项 $\approx \max(\text{标量段 } 210, \text{计算 } 40, \text{DMA 占用 } 20) = 210$；实验 D-11 的 A2 行实测 6960（217.5/项），比严格串行快 2.07 倍。**瓶颈搬家**：改造后瓶颈从 DMA 延迟变成标量读索引链（210 里 200 是 `GetValue`）——这正是解法 2 的入口。

## 解法 2 · 预取计划，而不是预取数据（主力解法）

### 原理

对"无法预取"最关键的澄清：不能预取的是**数据**，但给出地址的**计划**（indices、begin/strides、每行项表）几乎总是小而顺序的。把整份计划（或本核负责的那一片）用**一次 `DataCopy`** 搬进 UB，之后所有地址计算都读 UB：本地访问、几个周期、不阻塞。对比逐项 `GetValue`：每项付一整段 GM 延迟且阻塞标量流水，链越长越致命——第 7 节的账里，$T_{\text{idx}} = 200$ 是四段中最大的一段，解法 2 就是把它整段删掉。

### 代码案例：批量搬计划 + UB 内算地址

```cpp
// 示意代码（核内）：计划先行，数据随后
// GM 侧计划：本核负责的 indices 切片（int32），长度 planLen（由 tiling 给出）
// 1) 一次 DMA 把计划搬进 UB
LocalTensor<int32_t> planUb = ubBuf.Get<int32_t>();
DataCopyPad(planUb, idxGm[coreOff], planParams);       // planLen 个 int32，一次搬完
SetFlag<HardEvent::MTE2_S>(EVENT_ID2);                  // 标量流水要读这块 UB → 等 MTE2_S
WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);

// 2) 主循环：地址全部由 UB 内的计划算出（本地读，几个周期，不阻塞）
for (int64_t i = 0; i < n; ++i) {
    int32_t idx = planUb.GetValue(i);                   // UB 标量读：与 GM 读是两个数量级
    int64_t addr = base + static_cast<int64_t>(idx) * rowElems;
    IssueDataDma(i, addr);                              // 发起（与解法 1/3 的流水骨架衔接）
}
```

注意第 1 步的同步是 `MTE2_S` 不是 `MTE2_V`：**读计划的是标量流水**，等待必须点名"搬入 → 标量"这一对（解法 5 的原则在自家门口的应用）。漏了它，标量流水可能读到未落地的计划——又是一个不报错、只错数据的竞态。

### 分界线：什么时候保留逐项标量读

| 计划长度 | 逐项 `GetValue` 代价 | 一次 DMA 搬计划代价 | 选择 |
|---|---|---|---|
| ≤ 8 | ≤ 8 × 200，且小形状里这点时间常被其他固定开销淹没 | DMA 发起 + 飞行 ≈ 一段完整延迟 + 同步开销，省不回来 | **保留标量读** |
| 几十项起 | 每项 200 全额串行相加（32 项 = 6400） | 一次飞行（可与序幕重叠）+ 每项几个周期的 UB 读 | **批量搬计划** |
| 几百项 | 线性爆炸 | 计划本身要分片搬（按核切片/分块），仍远胜逐项读 | 批量 + 分片 |

把这条判据写进 **tiling 的模式选择**（按 planLen 选路径），而不是在核里凭感觉分支——判据属于"形状知识"，形状知识属于主机侧（这也是解法 7 的思想前身）。

## 解法 3 · 让多个 DMA 同时在飞（深度流水）

### 原理

解法 1 的改造二只有 2 个在飞。若单项计算时间短、DMA 飞行时间长，2 个仍不够：槽位在数据回来之前就被复用，等待重新暴露。把在飞数提到 $K$：发出第 $i$ 项时，等的是第 $i-(K-1)$ 项。

### K 的取法（带数字）

槽位复用间隔 $= K \times T_{\text{cycle}}$，要求它 ≥ DMA 飞行延迟 $L$，其中 $T_{\text{cycle}}$ 是稳态每项周期 $= \max(T_{\text{comp}}, T_{\text{dma 占用}})$。代入教学参数：$L = 200$，$T_{\text{cycle}} = \max(40, 20) = 40$ → $K \ge 200/40 = 5$。$K$ 再大只是多占 UB（每槽一份 tile 缓冲），没有收益。**先算再写**，不要拍脑袋给深度。

### 代码案例：K 槽轮换流水

```cpp
// 示意代码：在飞深度 K（地址已由解法 2 提前算好，存于 addrOf(i)）
constexpr int K = 5;                       // 由 K >= L / T_cycle 算出（见上）
for (int64_t i = 0; i < n + K - 1; ++i) {
    if (i < n) {
        int s = i % K;
        DataCopyPad(buf[s], dataGm[addrOf(i)], extParams);   // 发：第 i 项进槽 s
        SetFlag<HardEvent::MTE2_V>(EvtOf(s));
    }
    if (i >= K - 1) {
        int j = i - (K - 1), s = j % K;
        WaitFlag<HardEvent::MTE2_V>(EvtOf(s));               // 等：第 j 项已飞满 K-1 轮
        ComputeRow(buf[s], out, j);
        StoreResult(out, j);
    }
}
```

逐点：① 循环多跑 $K-1$ 轮是**收尾（drain）**——把最后 $K-1$ 项算完，漏了就丢尾巴数据；② 每槽一个事件 ID（`EvtOf(s)`），与解法 1 的"标志位随槽轮换"同一纪律，$K$ 个在飞就要 $K$ 个 ID 轮换（事件 ID 数量有限时，用 `FetchEventID` 动态取）；③ 若用 `TQue` 实现，队列深度直接设 $K$——深度写 1 的"流水"是假流水（实验 D-11 的 B1 行：6650 vs B 行 1690，差 3.9 倍，量的就是这个坑）。

## 解法 4 · 多链交错（用指令级并行补内存级并行不足）

### 与解法 3 的区别

解法 3 是**同一条链**的流水化（项与项之间接力）；解法 4 是**多条独立链**（如多行）在一个核内轮转推进：A 链在等 DMA 时，B 链在算、C 链在发。当单链可流水的段数不够（例如每项的地址必须等本项索引、链内前看深度受限），或 $K$ 被 UB 容量卡住时，用链数补深度。总在飞量 $\approx$ 链数 × 每链在飞数，两条路线乘在一起用。

### 代码案例：K 行轮转

```cpp
// 示意代码：一个核同时推进 K 行（chain = 行），先齐发、再轮流等与算
for (int64_t row0 = 0; row0 < rows; row0 += K) {
    int chains = (rows - row0 < K) ? (rows - row0) : K;      // 尾巴不足 K 行
    for (int k = 0; k < chains; ++k) {                        // 阶段 1：K 条链的 DMA 全发出去
        int64_t addr = AddrOfRow(planUb, row0 + k);           // 地址来自 UB 计划（解法 2）
        DataCopyPad(buf[k], dataGm[addr], extParams);
        SetFlag<HardEvent::MTE2_V>(EvtOf(k));
    }
    for (int k = 0; k < chains; ++k) {                        // 阶段 2：轮流等与算
        WaitFlag<HardEvent::MTE2_V>(EvtOf(k));                // 等 k 时，k+1.. 的还在飞
        ComputeRow(buf[k], out, row0 + k);                    // 算 k 的 40 周期里，其余链继续飞行
        StoreResult(out, row0 + k);
    }
}
```

账：等第 0 行时其余 $K-1$ 行已同时在飞；算一行 40 周期，又给后面的行续了 40 周期飞行。$K$ 的下限同解法 3 的公式（$K \times T_{\text{comp}} \gtrsim L$，本例 $K \ge 5$）。代价：$K$ 份缓冲 + $K$ 套链状态（地址、进度），寄存器与 UB 压力随 $K$ 线性涨；链长不齐时（各行项数不同）轮转会出现空转，项数差太大先按项数排序/分组再交错。

## 解法 5 · 同步细化（一道屏障只点名两条流水）

### 原理

`PipeBarrier<PIPE_ALL>` 的语义是"所有流水等所有流水"。在 Span 代码里它把解法 1、3 制造的重叠又按回去：标量流水本来在 DMA 飞行时算下一项地址，全屏障一落，标量也停。专业纪律：**每个同步点先写清"谁等谁"，再选对应的成对事件**。

### 依赖 → 事件对照表

| 真实依赖 | 事件 | 出现位置 |
|---|---|---|
| 搬入（MTE2）完成 → 向量计算读 UB | `MTE2_V` | 解法 1/3/4 的等待点 |
| 搬入（MTE2）完成 → 标量读 UB（读计划） | `MTE2_S` | 解法 2 第 1 步 |
| 向量计算完成 → 搬出（MTE3）读结果 | `V_MTE3` | 每次 StoreResult 前 |
| 搬出完成 → 该缓冲被下一轮搬入复用 | `MTE3_MTE2` | 双缓冲/K 槽复用处 |
| 标量算完地址 → DMA 使用该地址 | （寄存器依赖，硬件保序；地址经 UB 中转时用 `S_MTE2`） | 发起 DMA 前 |

### 代码案例：改前/改后

```cpp
// 改前：每步一道全屏障（假串行 A 的典型指纹）
DataCopyPad(buf, dataGm[addr], extParams);
PipeBarrier<PIPE_ALL>();              // MTE2、Vector、Scalar 全部互等
ComputeRow(buf, out, i);
PipeBarrier<PIPE_ALL>();
DataCopyPad(outGm, out, extParams);
PipeBarrier<PIPE_ALL>();

// 改后：三道成对标志，各等各的
DataCopyPad(buf, dataGm[addr], extParams);
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);        // 只拦 Vector 等 MTE2
ComputeRow(buf, out, i);
SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);        // 只拦 MTE3 等 Vector
DataCopyPad(outGm, out, extParams);
SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);     // 下一轮复用 buf 前，只拦 MTE2 等 MTE3
```

注意改后版本里，若再叠加解法 1 的前看，`MTE2_V` 的 Wait 还要继续下移——同步细化与迟等待是同一方向的两次用力：先把"等谁"写对，再把"在哪等"放对。

## 解法 6 · 换并行维度（核内串行、系统并行）

### 原理

单核内的链必须串行，不等于整个 kernel 串行。行数够时按行分核，每核一条串行链，系统吞吐 = 核数 × 单链吞吐。行数太少（常见落 Span 原因之一）就沿列或沿**项**再切一刀。典型场景：单行项数超限被退回 Span 的行——把它的项拆给两个核各算一半。

### 代码案例（主机 tiling 侧）：超限行拆项

```cpp
// 示意代码（主机 tiling）：决定每行由几个核分担
for (int64_t r = 0; r < rows; ++r) {
    int64_t terms = rowTerms[r];
    if (terms <= kMaxRowTerms) {
        AssignRow(r, /*cores=*/1);                    // 正常走 Batch
    } else {
        int parts = CeilDiv(terms, kMaxRowTerms);     // 拆成 parts 份
        AssignRowSplit(r, parts);                     // 每份 ≤ kMaxRowTerms，重新满足 Batch 准入
    }
}
```

拆完之后分两种情形：

- **各份写不相交的输出**（如 scatter 到不同位置）：拆分免费，一次归约都不用——这是首选，tiling 里优先按输出不相交的方式切；
- **各份是同一输出的部分和**（归约型）：每份写自己的 partial 缓冲，最后加一个轻量归约（第二个小核/第二趟）合并。判据：省下的串行时间 > partial 写回 + 归约的成本，且拆开后每份仍满足对齐要求。用第 7 节的账估：超限行 24 项全串行 24 × 450 = 10800；拆 2 核 + 解法 2/3 后每核约 410（填充）+ 12 × 40 = 890，归约成本几百量级——账面完胜（综合案例节有完整推演）。

## 解法 7 · 主机侧计划编译（消灭兜底本身）

### 原理

最深也最治本的一招。Span 存在的原因，是"决定怎么读"的逻辑只能在核内运行时做——而这份逻辑的输入（shape、indices 的结构、每行项数）在**主机侧全部已知**。把决策提前到 tiling 阶段：主机（或一个极小的前置核）预先把访问计划编译成一张紧凑的**运行表（run table）**放进 GM，核内主循环退化成"按表连续搬运 + 计算"——原本不满足 Affine/Batch 准入的形状，因为计划已被编译成规则表，重新满足准入。等于把模式准入边界向外推，Span 只留给真正极端的不规则残余。

### 运行表格式（设计要点）

```cpp
// GM 中的运行表项（16 字节/项，一次顺序读完）
struct RunEntry {
    int32_t gmOff;    // 源数据在 GM 的偏移（元素）
    int32_t len;      // 本 run 的连续长度（元素）
    int32_t outOff;   // 输出偏移（元素）
    int32_t flags;    // 位域：是否需要 padding、是否归约、数据类型提示等
};
```

设计要点：① 表项定长、紧凑，核内一次 DMA 即可整表（或整片）搬进 UB——它本身就是解法 2 的"计划"，只是计划的粒度从"索引"升级成"可直接执行的 run"；② 地址全部预先算成偏移，核内零决策、零标量 GM 读；③ 表格式带版本号（tiling 结构里放 `planVersion`），格式演进时新旧核不混用。

### 主机侧构建（伪代码）

```cpp
// 主机 tiling：把原来核内 Span 运行时做的决策，提前在这里做一遍
std::vector<RunEntry> runs;
for (int64_t r = 0; r < rows; ++r) {
    WalkRowStructure(r, [&](int64_t gmOff, int64_t len, int64_t outOff, int32_t flags) {
        runs.push_back({(int32_t)gmOff, (int32_t)len, (int32_t)outOff, flags});
    });   // WalkRowStructure = 原 Span 的地址逻辑，搬到主机、只跑一次
}
WriteToGm(runs);                 // 随 tiling 数据一起下发
tiling.runCount = runs.size();   // 核内主循环只认 runCount
```

### 核内执行器（退化成规则流）

```cpp
// 示意代码（核内）：执行器与形状无关 —— 按表流式执行，天然可套解法 1/3 的流水
LoadRunTableToUb();                       // 解法 2：整表一次搬入
for (int64_t j = 0; j < runCount; ++j) {
    RunEntry e = runUb.GetValue(j);       // UB 本地读
    IssueRun(e, SlotOf(j));               // DataCopy(gmOff, len) + 按 flags 处理 padding
    WaitAndComputeDue();                  // 解法 3 的 K 槽等待/计算节拍
}
DrainPipeline();
```

### 什么时候值得做

代价：主机侧多一遍计划构建、GM 多一份表、表格式要版本管理、调试链变长（先查表对不对，再查核对不对）。收益：兜底路径从"全串行"变成"与规则路径同速"，且**一次投入、所有落 Span 的形状受益**。判据：Span 形状在评测集里占比不低、或单个 Span 形状耗时占比大时做；只占一两个边角点时，解法 1–6 的性价比更高。

## 实验 D-11 · 步模型实测（四种调度的真实输出）

用带依赖的列表调度步模型在 CPU 上模拟 $N = 32$ 项的 Span 循环。教学参数：标量 GM 读延迟 200 且阻塞标量流水；地址计算 10/项；数据 DMA 占用 MTE2 20、发出后 200 就绪；向量计算 40/项。

```
A  strict serial (Span-like)            total =  14400 cycles   per item =  450.0
A2 = A + one-stage lookahead (Sol.1)    total =   6960 cycles   per item =  217.5
B1 = B but only 1 DMA in flight         total =   6650 cycles   per item =  207.8
B  batch-index + addresses ahead        total =   1690 cycles   per item =   52.8
    compute-only floor                  total =  1280 cycles   per item =   40.0
```

读法：A 的 450 = 200 + 10 + 200 + 40 四段全额相加；A2（只加解法 1）拿回 2.07 倍，瓶颈搬到标量读索引链；B1 与 B 只差"在飞数"一项，差 3.9 倍；B（解法 1+2+3 合体）只比纯计算下限多 32%，多出的 410 是流水填充。**串行的代价几乎全部可以拿回来，而且不需要预取任何数据——预取的是计划，在飞的是 DMA，提前的是地址。**参数是示意值，四条调度的排序（A ≫ A2 > B1 ≫ B ≈ 下限）由结构决定；真机每段周期数用 msprof 标定。

## 综合案例 · 一行 24 项的超限行，全程推演（模型估算）

背景：一行有 24 个项，超过 `kMaxRowTerms`，被退回 Span。参数同 D-11。

| 阶段 | 做法 | 估算总时（周期） | 相对原始 |
|---|---|---|---|
| 原始 Span | 逐项 标量读索引 → 等 DMA → 算 | 24 × 450 = **10800** | 1× |
| + 解法 1（A2 式前看） | 序幕 + 下一项先行发出 | 450 + 23 × 210 = **5280** | 2.0× |
| + 解法 2、3 | 计划一次搬入 + K 槽在飞 | 410（填充）+ 24 × 40 = **1370** | 7.9× |
| + 解法 6（拆 2 核） | 每核 12 项 + 一次小归约 | 410 + 12 × 40 ≈ **890**（墙钟） | ≈12× |

推演要点：每一步的收益都能在动手前用步模型算出来（先算账、再改代码、最后 msprof 对账）；解法 6 的归约成本未计入 890（输出不相交时为 0，相交时另加几百量级，判据见解法 6）；若这一行在评测集里反复出现且占比高，再上解法 7 把这类行整体移出 Span。

## 下篇要点与落地顺序

- Span 慢不在算，在等：先把 $T_{\text{idx}} + T_{\text{addr}} + T_{\text{dma}} + T_{\text{comp}}$ 拆开量，再动手。
- "无法预取"只对数据成立；计划（索引/项表/运行表）几乎总能整份搬进 UB——这是整条阶梯的地基。
- 迟等待、深在飞、多链交错是同一思想的三档：让等待与工作重叠。在飞数 = 1 的流水是假流水；深度先算（$K \ge L / T_{\text{cycle}}$）再写。
- 屏障只点名有依赖的两条流水；`PIPE_ALL` 是串行代码的隐形税。等计划落地用 `MTE2_S`、等数据落地用 `MTE2_V`，别用错流水。
- 核内串行不可怕：换并行维度（行/列/项分核）让系统并行；占比高时用主机侧计划编译把形状推进规则模式，消灭兜底本身。
- **动手顺序**：归类（真/假串行）→ 解法 5、1（零成本先行）→ 解法 2、3（主力）→ 解法 4、6（并行补强）→ 解法 7（治本，占比高时才做）。每步用步模型算预期、msprof 验收、A/B 留档。
