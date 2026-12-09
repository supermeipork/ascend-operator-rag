# 第八题 QuantUpdateScatter 深度讲解（R2 版）

> 讲解对象：`QuantUpdateScatter_1185619_R2_______20261114.zip`（提交号 1185619，R2，2026-11-14）
> 开发版本基线：**CANN 9.1.0**（按你的确认；`samples/reference.py` 的注释也写明语义对齐 cann-9.1.0 内置内核源码）
> 阅读方式：从公式讲起，先讲清"算什么"，再讲 host 怎么切分、kernel 怎么执行。每条关键结论都有可复现的 CPU 实验支撑（第 6 章）；没有 NPU 的环境里无法验证的内容会明确标注。

---

## 第 0 章 先把数学讲清楚：这个算子到底在算什么

### 0.1 一句话定义

QuantUpdateScatter 做两件事，合成一个输出：

1. **复制**：输出先等于输入的 int8 大矩阵 `var`；
2. **量化散射更新**：把浮点更新块 `updates` 逐元素**量化成 int8**，再按 `indices` 指定的位置**覆盖**写进输出的若干整行。

它在框架里对应的接口是 `aclnnInplaceQuantScatter`（原地版本），这个包实现的是带独立输出 `var_out` 的版本，语义与内置 AscendC 内核（cann-9.1.0 的 `quant_update_scatter_regbase.h`）一致——参考实现 `samples/reference.py` 就是按内置源码加实测探针确定的。

### 0.2 量化公式：全篇唯一的一条"计算"

对 updates 中的每一个元素 $u$，它所在**列** $j$ 有一对量化参数：缩放因子 $s_j$（`quant_scales`）和零点 $z_j$（`quant_zero_points`，可选）。量化结果是：

$$
q \;=\; \operatorname{clip}\!\Big(\operatorname{rint}\big(\tfrac{u}{s_j} + z_j\big),\; -128,\; 127\Big)
$$

逐项拆开看：

- **除以 scale**：把浮点数换算到"整数格子"的尺度上。$s_j$ 是**逐列**的（量化轴 `quant_axis = -1` 固定为最后一维），同一列的所有行共用一个 $s_j$ 和 $z_j$；
- **加 zero_point**：平移格子的原点。注意顺序——先除、再加、**最后才取整**，零点必须在取整之前加进去（第 4 章会看到 kernel 严格保持这个顺序）；
- **$\operatorname{rint}$**：就近取整，恰好落在 `.5` 上时取**偶数**（ties-to-even，银行家舍入）。例如 $\operatorname{rint}(11.5) = 12$，$\operatorname{rint}(10.5) = 10$；
- **$\operatorname{clip}$**：把结果压进 int8 的范围 $[-128, 127]$，超出的取边界值。

有一个变体由属性 `reciprocal_scale` 控制：为真时公式变成乘法形式 $q = \operatorname{clip}(\operatorname{rint}(u \cdot \frac{1}{s_j} + z_j))$，即先把 scale 取倒数再乘（内置内核的 `DivMode=MUL` 分支）。本包 kernel 两条路径都实现了这个开关，但 host 侧有一个坑，见第 8 章。

注意量化**只跟 updates 自己的值有关**，和 var 里原位置上的旧值毫无关系——这不是累加（scatter-add），是纯覆盖（reduce 属性固定为 `"update"`）。

### 0.3 散射公式：写到哪里去

设 var 的形状为 $[\ldots]$，把视角固定在最后两维：`axis = -2` 是"行块"维，最后一维是列。记：

- $R$ = var 在 axis 维的长度（每组行数 `rowsPerGroup`）；
- $K$ = updates 在 axis 维的长度（每组写入的行数 `kRows`）；
- $C$ = 最后一维长度（`cols`，同时也是 scale/zero_point 的长度）。

`indices` 是一维整数数组，第 $p$ 个元素 $\mathrm{idx}_p$ 指定 updates 的第 $p$ 个"块"写进 var 的第 $p$ 个分片、从第 $\mathrm{idx}_p$ 行开始的位置。完整的写规则是：

$$
\mathrm{out}[p, \ldots, \mathrm{idx}_p + k, \; j] \;=\; q\big(\mathrm{updates}[p, \ldots, k, \; j]\big),
\qquad k = 0, \ldots, K-1
$$

没被任何块覆盖的位置，`out` 保持 var 的原值。用初学者的话说：**indices 决定每个 updates 块的"落点行号"，块内的 K 行顺次往下铺，每一行整行（C 列）都被量化后的值覆盖。**

三个边界规则（都由代码确认过）：

- **有效块数**：$P = \min(\text{indices 长度},\ \text{updates.dim0},\ \text{var.dim0})$。indices 比 updates 长时，多出来的下标直接忽略（不会越界去读 updates）；
- **落点必须装得下**：输入契约要求 $\mathrm{idx}_p + K \le R$；kernel 对违规输入做了防御性裁剪（第 4、8 章）；
- **中间维度**：dim0 与 axis 之间的维度逐维对齐（updates 与 var 在这些维上形状相同），不做广播。

### 0.4 "组"（group）：理解全包代码的钥匙

把 var 的 dim0 和中间维度合起来看：var 一共可以切成 $G$ 个**组**，每组是一个 $R \times C$ 的二维矩阵：

$$
G \;=\; \text{var.dim0} \times \prod(\text{var.dim1} \ldots \text{var.dim}_{\text{axis}-1})
\;=\; \text{groupsTotal}
$$

第 $g$ 个组对应 $p = \lfloor g / \text{innerProd} \rfloor$（`innerProd` 是中间维度的乘积）。同一个 $p$ 的 `innerProd` 个组共用同一个下标 $\mathrm{idx}_p$。把 var 整体摊平，就是一个 $(G \cdot R) \times C$ 的大矩阵——**"行视角"**：全包的 tiling 和 kernel 都是在这个 $(行数) \times C$ 的二维视角上工作的，tiling 数据结构文件开头的注释把这个视角写得很清楚。

### 0.5 手算例子（实验 E-1b，真实运行通过）

取 var $= [1, 2, 4]$ 全零（1 组、$R=2$ 行、$C=4$ 列），indices $= [1]$，updates $= [1, 1, 4]$ 全为 $3.0$（$K=1$），逐列 scale $= [2, 1, 0.5, 4]$，zero_point $= [10, -10, 0, 1]$。落点：写第 1 行。逐列算：

| 列 $j$ | $u/s_j + z_j$ | $\operatorname{rint}$ | 结果 |
|---|---|---|---|
| 0 | $3/2 + 10 = 11.5$ | 12（.5 取偶） | 12 |
| 1 | $3/1 - 10 = -7$ | $-7$ | $-7$ |
| 2 | $3/0.5 + 0 = 6$ | 6 | 6 |
| 3 | $3/4 + 1 = 1.75$ | 2 | 2 |

输出第 1 行 $= [12, -7, 6, 2]$，第 0 行保持全零。实验 E-1b 的实际输出与此逐位一致。

### 0.6 公开样例的解剖

`samples/case.json` 的样例：var 是 $[1, 2, 32]$ 的 int8（随机值），indices $= [0]$，updates 是 $[1, 1, 32]$ 的 fp16（$[-10, 10]$ 随机），scale 是 $[0.5, 1, 2, 4]$ 循环的 32 个 fp32，zero_point 是 $[-2, -1, 0, 1, 2]$ 循环的 32 个 int32。按公式：只有 1 组、$R = 2$、$K = 1$、$C = 32$；下标 0 表示 updates 的唯一一行量化后覆盖 var 的第 0 行，第 1 行原样复制。输出与 var 同形同 dtype（int8），校验容差是 **rtol = atol = 0——逐位精确**，这也是为什么取整方式（rint）和运算顺序必须与内置内核一丝不差。

---

## 第 1 章 输入、输出与四种 dtype 组合

### 1.1 五个输入、一个输出（`op_host/quant_update_scatter_def.cpp`）

| 角色 | 名称 | dtype（按组合） | 说明 |
|---|---|---|---|
| 输入 0 | var | int8 | 被复制、被覆盖的底稿 |
| 输入 1 | indices | int32 / int64 | 一维，下标数组 |
| 输入 2 | updates | fp16 / bf16 | 待量化的浮点更新块 |
| 输入 3 | quant_scales | fp32 / bf16 | 逐列 scale，长度 = $C$ |
| 输入 4 | quant_zero_points | int32 / bf16（**可选**） | 逐列 zero_point，缺省按全 0 处理 |
| 输出 0 | var_out | int8 | 与 var 同形 |

def 用四列平行列表声明了 **4 种合法组合**，编号即后面到处出现的 `dtypeMode`：

| dtypeMode | updates | scales / zero_points | indices | 备注 |
|---|---|---|---|---|
| 0 | fp16 | fp32 / int32 | int32 | 样例用的就是这个 |
| 1 | fp16 | fp32 / int32 | int64 | 只差 indices 宽度 |
| 2 | bf16 | bf16 / bf16 | int32 | 注意 scales 也是 bf16 |
| 3 | bf16 | bf16 / bf16 | int64 | |

目标平台 `ascend910b`，所有张量 ND 格式、自动连续化（`AutoContiguous`）。

### 1.2 四个属性：两个是摆设，一个有坑

- `reduce`（字符串）：只有 `"update"` 一种语义，kernel 根本不读它；
- `axis`（默认 0）、`quant_axis`（默认 1）：**默认值和真实语义对不上**——真实语义固定是 axis = −2、quant_axis = −1（最后两维），host tiling 和 kernel 都按最后两维硬编码拆解形状，这两个属性从头到尾没人读。初学者读 def 时不要被默认值误导；
- `reciprocal_scale`（默认 false）：第 0.2 节的乘法变体开关。它的问题单独放在第 8 章讲。

### 1.3 InferShape：只做一件事

`quant_update_scatter_infershape.cpp` 全文只有一个动作：`var_out` 的形状 = `var` 的形状，dtype 由 def 固定为 int8。不读任何张量数据（也不需要——输出形状与更新内容无关）。

---

## 第 2 章 Host 侧 Tiling：把问题翻译成 18 个数

tiling 的产物是 `QuantUpdateScatterTilingData` 的 **18 个 int64 字段**，外加一个 blockDim 和一个 tilingKey。kernel 的一切行为都由这 18 个数决定，所以这一章是全包的"总开关"。

### 2.1 形状拆解（从 var/updates 的 shape 到六个基本量）

$$
C = \text{var 最后一维},\quad R = \text{var 倒数第二维},\quad K = \text{updates 倒数第二维}
$$

$$
\text{innerProd} = \prod \text{var 的中间维度},\quad G = \text{var.dim0} \times \text{innerProd},\quad P = \min(\text{indices 长度}, \text{updates.dim0}, \text{var.dim0})
$$

形状不可用（维度不足、$C \le 0$ 等）时把六个量全部清零——kernel 见到零就直接返回，什么都不搬，这是全包统一的"空转"约定。

### 2.2 按行分核与整组均衡

默认切分是**按行均分**：总行数 $G \cdot R$ 除以核数（910B 取 AIV 核数），得 `copyRowsPerCore`（每核负责的连续行数），blockDim $= \min(\text{核数}, \text{总行数})$。

另有一条**整组均衡**分支 `groupCores`：当列宽适中（$C \le 1024$ 且 32 对齐）、中间维度大于 1、有效组数足够多、且每核的行数不少于一组（或者 $K$ 够大）时，改为**按整组分配**——每核拿 $\lfloor G / \text{blockDim} \rfloor$ 组、余数前几核多拿一组，保证任何一组不被两个核劈开。这样每个核内部的下标读取和命中计算都更整齐。kernel 的 `Process` 里有一段专门按这个规则重算行区间（第 4 章）。

### 2.3 单分片路径的准入（colsPerCore）：小问题的快速通道

当 `copyRowsPerCore == 1`（核多到每核最多一行）时，tiling 会尝试把问题交给第 5 章的**单分片路径**，两条准入分支：

- **整行分支**：$C \le 512$ 且（$C$ 是 32 的倍数，或总共只有 1 行），并且 UB 预算 $ \lceil C/32 \rceil \times 32 \times 31 + 320 \le \text{可用 UB}$ 通过 → `colsPerCore = C`，一核一整行；
- **列条纹分支（stripe）**：$C \ge 1024$、总行数不超过核数一半、列对齐到 64 → 把一行沿列切成若干宽约 512 的条纹，`colParts` 是条纹数，blockDim 改为 $\text{总行数} \times \text{colParts}$。64 列对齐的原因写在注释里：输出是 int8，64 列为界可以保证两个核不会写进同一个输出扇区（sector），避免写冲突。

这里出现的常数 **31**（`VEC_BYTES_PER_ELEM`）是作者给"每个量化元素在 UB 里占的字节数"定的规划值：量化路径同时需要 updates 输入、scale、zero_point、5 个 fp32 工作区和输出队列，按元素摊下来约三十字节量级；它不是精确求和，个别检查里还会再 $+3$ 留余量。用它做准入判断，宁可保守也不能让 kernel 在 UB 里爆掉。

### 2.4 UB 预算：两个 tile 大小是怎么夹出来的

通用路径有两个核心参数（910B 的 UB 按平台读取，A2 物理 UB 192 KB 时预留 8 KB + 256 B）：

- `vecTileElems`（向量分片元素数，上限 4096）：先按形状估算——整行能装下时希望一个分片装 $\text{rowsInTile}$ 整行（$\text{rowsInTile}$ 由 $K$、$R$、每核行数夹取），再向上对齐到 32；然后被"留给 copy 分片之后的剩余容量"反向夹一遍；
- `copyTileBytes`（复制分片字节数，名义 32 KB）：按每核实际拥有的字节数估算，再被"留出至多 1024 个量化元素空间后的容量"夹住；在 192 KB UB 且量化分片满 4096 时有一条专门规则，优先保住完整的 4096 元素量化分片、copy 分片让路——注释说这是为了避免宽行多搬一次尾块。

这套"先估算、再互相夹"的写法初看绕，但目的只有一个：**copy 和 quant 两套缓冲要同时存在**（同一核既要复制又要量化），任何一套都不能按"我独占 UB"来定尺寸。

### 2.5 槽位数的自适应：copySlots 与 quantSlots

R2 的一个鲜明特征是把**队列深度也做成 tiling 决策**：

- `copySlots`：默认 2；当每核要复制的量至少有 4 个完整 copy 分片、且 4 槽的预算装得下时升到 4——复制越长，预取越深；
- `quantSlots`：默认 1；当确有量化工作、且（每核多行或行宽超过一个向量分片）、预算装得下时升到 2——开启第 4 章的双槽预取流水。

单分片路径被选中时（`colsPerCore > 0`）两者保持默认，因为那条路径不用这些队列。

还有一个字段要特别说明：`scatterRowsPerCore` 在 R2 里**只是 host 侧的估计值，kernel 根本不读它**（tiling_data.h 的注释明说了"保留为 Host 侧更新行数估计"）。读代码时不要以为它参与 kernel 切分。

### 2.6 tilingKey 与 dtypeMode：双保险分派

`schMode` 的编码：bit0 = indices 是 int64，bit1 = bf16 组合，得到 0–3 四个值（`quant_update_scatter_tiling_key.h` 里声明为 2 位模板参数，四个枚举值）。host 把同一个值**写两份**：一份做 tilingKey 选二进制，一份写进 tilingData 的 `dtypeMode` 字段。kernel 入口以 `dtypeMode` 为准做运行期分派（第 3 章），注释写得很直白：这样即使二进制选错了，也不会跑错 dtype 分支。

### 2.7 样例的 tiling 全程走一遍（实验 E-3 验证）

样例 var $[1,2,32]$、updates $[1,1,32]$：$C=32$、$R=2$、$K=1$、innerProd $=1$、$G=1$、$P=1$，总行数 2。

- blockDim $= \min(64, 2) = 2$（UT 配置）或 $\min(48, 2) = 2$（910B），copyRowsPerCore $= 1$；
- 整组均衡条件里 innerProd $> 1$ 不成立 → groupCores $= 0$；
- 单分片整行分支：$C = 32 \le 512$、32 的倍数 ✓、预算 $32 \times 31 + 320 = 1312$ 字节远小于可用 UB ✓ → **colsPerCore = 32**、colParts = 1；
- vecTileElems：workRows $= \min(K, R) = 1$，rowsInTile $= 1$，vecElems $= 32$ → 32；copyTileBytes：每核拥有 $1 \times 32 = 32$ 字节 → 32；
- 槽位保持 2/1。

最终 18 个字段（按结构体顺序）：`32 2 1 1 1 1 1 1 32 32 1 0 0 32 1 0 2 1`，与 host UT 的期望字符串**逐字段一致**；实验 E-3 的忠实移植在 UT 配置（64 核 / 256 KB UB）和设备配置（48 核 / 192 KB UB）下都复现了这串数，blockDim 都是 2——样例最终由 **2 个核走单分片路径，一核一行**完成。

---

## 第 3 章 Kernel 入口：模板只是门面，运行期分派才是真的

`op_kernel/quant_update_scatter.cpp` 的入口函数带模板参数 `schMode`，但函数体第一件事就是 `(void)schMode`——它只用于让构建系统按 tilingKey 生成四个二进制。真正的分派在运行期：

1. 读 `tilingData.dtypeMode`，越界（不在 0–3）回落到 0；
2. 按 mode 实例化四种模板组合之一（updates/scale/zp/idx 的 C++ 类型随之确定）；
3. 进入统一的 `QuantUpdateScatterRun`：**`colsPerCore > 0` 走单分片路径，否则走通用路径**。

这种"编译期选二进制 + 运行期选分支"的双层设计在第 2.6 节 host 侧是对应的：host 同样把 mode 写了两份。好处是 tilingKey 与实际执行的 dtype 永远不会打架。

---

## 第 4 章 通用路径：一行只有一个主人

`op_kernel/quant_update_scatter.h`（460 行）是全包最重的部分。它的设计起点是一条所有权原则：

> **每个输出行只归一个核负责**（按行切分的结果），所以结构上不存在跨核写同一行的冲突，不需要原子、不需要加锁。

### 4.1 Process 总流程：先量化，后补复制

每个核拿到自己的行区间 $[\text{rowStart}, \text{rowEnd})$ 后：

1. **量化阶段** `QuantizeRanges`：只处理命中行（被 updates 覆盖的行），把量化结果直接写到 var_out 对应行；
2. **复制阶段**（仅当 var 与 var_out 不是同一地址，即非原地）：把区间内**未命中**的行从 var 复制到 var_out。`CopyRowsRange` 用一个游标扫过各组的命中区间，命中间隙逐段复制——相邻未命中行会合并成一次连续复制。

原地（inplace，var == var_out）时复制阶段整段跳过：未命中行本来就在原地，不需要动。还有一个单行特例：区间只有 1 行且该行未命中时才单独复制它；命中行已在第 1 步写全（量化阶段按列分片循环写满整行），不会漏。

两个阶段的缓冲都是**懒初始化**：量化缓冲在第一次真有命中行时才 `InitQuantBuffers`，复制队列在第一次真要复制时才建。一个核如果只复制不量化（或反过来），就不为另一套缓冲付启动成本——这与你在其他题里见过的"小形状启动开销"主题是同一件事。

### 4.2 GetUpdateRange：每组只读一次下标

对第 $g$ 组，先算 $p = \lfloor g / \text{innerProd} \rfloor$，再**标量读** GM 里的 `indices[p]`（`GetValue`）。同一个 $p$ 会被 innerProd 个组共用，所以 kernel 用一对成员变量做了**一元缓存**（`cachedP_`/`cachedIdx_`）：$p$ 没变就不再读 GM。

下标随后被钳制到 $[0, R]$，命中行区间是：

$$
\big[\, gR + \mathrm{idx}_p,\;\; gR + \mathrm{idx}_p + \min(K,\; R - \mathrm{idx}_p) \,\big) \;\cap\; [\text{rowStart}, \text{rowEnd})
$$

交集非空才算命中；updates 里的源行号是 $\text{source} = gK + (\text{first} - \text{start})$。注意这里对违规输入的防御：下标为负按 0 处理，下标超过 $R$ 则命中为空，块尾超出组界会被 $\min(K, R - \mathrm{idx}_p)$ 剪掉——第 0.3 节说的"输入契约"在 kernel 里是软着陆而不是崩溃。

### 4.3 QuantizeRanges：整行批处理与跨组多块 DMA

量化按列分片循环：当 $C \le$ vecTileElems 且 32 对齐时，一次分片可以装 $\lfloor \text{vecTileElems} / C \rfloor$ **整行**（`rowsInTile`），命中行按整行批量处理；行太宽时退化为一列分片一行。

最值得看的是**跨组批处理**：当某个组的命中行整段落在本核区间内、且行数不超过 rowsInTile 时，kernel 会尝试把**连续多个组**的命中行合并成一次 `DataCopyPad`——用 blockCount（块数）和 src/dst 间隔（gap）描述"源端每块隔着 $K - \text{rows}$ 行、目的端每块隔着 $R - \text{rows}$ 行"的跳跃布局，一次 DMA 搬完。合并的块数被三重夹取：rowsInTile 的容量、剩余组数、以及**不跨 $p$ 边界**（`innerProd - group % innerProd`，因为跨了 $p$ 下标就变了）。合并不了时走 `QuantContiguous` 的逐分片路径。

### 4.4 参数（scale/zero_point）的装载、转换与"位复制扩展"

逐列参数有个天然难题：参数只有 $C$ 个，但一个分片里有 $\text{行数} \times C$ 个元素要算。kernel 的处理分三步：

1. `IssueParams`：把当前列分片的 scale（和 zero_point，如有）搬进 UB；
2. `PrepareParams`：一次性转成 fp32 存进 TBuf（fp32 的 scale 用 `Adds +0` 做恒等搬运，bf16/int32 用 Cast）；没有 zero_point 时用 `Duplicate` 填 0；
3. `ExpandParams`：当分片行数大于 1、需要把参数"铺"到多行时，用**按位复制**扩展：把 fp32 参数按 uint16 通道用 `Or(x, x, x)` 自我复制（二倍、二倍地长），位模式原样复制、不经过任何浮点运算——因为 scale 是要精确复用的常数，不能让它在扩展时被任何算术碰一下。

参数只装一次（`paramsReady` 标志贯穿整个列分片的所有组），这是"逐列参数"语义带来的天然复用：同一列分片内所有行共用同一套 $s_j, z_j$。

### 4.5 FinishTile：量化链的精确实现

每个分片的计算链（顺序与内置内核一致，逐位精确靠的就是它）：

$$
u \xrightarrow{\text{Cast}} \text{fp32} \xrightarrow{\text{Div（或 Mul）}} \div s_j \xrightarrow{\text{Add}} + z_j \xrightarrow{\text{Maxs/Mins}} \text{clip 到 } [-128, 127] \xrightarrow{\text{CAST\_RINT}} \text{int16} \xrightarrow{\text{CAST\_RINT}} \text{half} \xrightarrow{\text{CAST\_RINT}} \text{int8}
$$

最后这条**三段 Cast 链**初看很怪：为什么不直接从 fp32 转 int8？文件头注释给出了证明思路：进入 Cast 之前数值已经被 clip 到 $[-128, 127]$，rint 之后是这个范围内的整数，而这些整数在 int16 和 half 里都能**精确表示**，所以后两段 Cast 不会再产生任何舍入——整条链严格等价于**一次** ties-to-even 取整，不存在二次舍入误差。这条链是照着内置 kernel 的做法复刻的（内置就是这么写的），为的是逐位对齐而不是图省事。

细节里还有一处缓冲复用：half 中转张量 `qh` 直接借用 `updF32Buf_` 的存储——因为此时 fp32 的 updates 已经被消费完了。UB 紧张时这种"尸体复用"很常见，读代码时看到类型对不上（half 借 float 的 TBuf）不要惊讶，要看的是生命周期是否真不重叠。

### 4.6 双槽预取流水（quantSlots == 2）

`QuantContiguous` 在 quantSlots 为 2 且行数多于一个分片时走预取版：先发出第一片的 `LoadUpdate`，之后每轮**先发下一片的搬入，再算当前片**（`FinishTile`），让 MTE2 搬运和向量计算重叠。quantSlots 为 1 时是老实的"搬一片、算一片"串行版。是否开启由第 2.5 节的 tiling 规则按预算决定。

### 4.7 CopyRows：复制侧的预取队列

复制走 `TQueBind` 直通队列：`CopyRows` 先按槽位深度把分片**预装**进队列（填满 copySlots 个槽），再逐个 DeQue 写出——同样是让搬入跑在写出前面的小流水。槽位是 2 还是 4 由 tiling 决定（第 2.5 节），队列模板深度上限写 4。

---

## 第 5 章 单分片路径：一核一行（或一条列条纹），手工排布 UB

`op_kernel/quant_update_scatter_single_tile.h`（160 行）服务第 2.3 节选中的小问题。它的风格与通用路径截然不同：**不用 TPipe、不用队列**，全部缓冲是手工算偏移的裸 `LocalTensor`（绝对地址），同步用一对 HardEvent 旗标打天下。

### 5.1 每核的工作量：恰好一行或一条条纹

由 block 号反推：`row = block / colParts`，`col = (block % colParts) × colsPerCore`，元素数 `count = min(colsPerCore, C − col)`，向上对齐到 32 字节得 `tile`。样例里 colParts = 1，于是 block 0 管第 0 行、block 1 管第 1 行，与 UT 注释"两个核各负责一行"吻合。

### 5.2 先决定这一行要不要量化

每核**标量读**自己这行所属组的下标（一次 DataCopyPad 读一个数 + `MTE2_S` 同步 + `GetValue`），按第 4.2 节同样的区间公式判断本行是否命中、命中的话对应 updates 的哪一行（`updateRow`）。三种结局：

- **未命中且原地**（var == var_out）：**直接返回**，这一行连搬都不搬——原地语义下未命中行本来就是对的；
- **未命中且非原地**：走复制支路，把这一行（或条纹）从 var 搬到 var_out；
- **命中**：走量化支路（5.3）。

### 5.3 手工 UB 排布与 +32B 错峰

量化支路要 9 个缓冲（输出、updates、scale、zero_point、四个 fp32 中间量、int16 与 half 中转——实际排布里 quantHalf 与输出等共 9 段）。排布方式是**每段之间垫一个 32 B 的 datablock**，代码注释写明了目的：

> *Stagger buffer starts by one datablock to put the operands of Div/Add in different UB bank groups.*

即让 Div/Add 的两个源操作数落在不同的 **bank group** 里——这正是你在真实硬件 bank 冲突话题里学到的错峰手法（还记得 PadV3Grad 的分析结论吗：那道题的 kernel 里找不到这种错峰，而这一题的作者在单分片路径里**主动做了**）。每元素总字节数由各 dtype 尺寸求和（fp16 组合是 $1 + 2 + 4 + 4 + 4\times4 + 2 + 2 = 31$ 字节——注意，这正是第 2.3 节 tiling 里那个规划常数 31 的来历，两边是同一笔账），并用一条 `static_assert` 在编译期钉死：最大 4096 元素时总占用不超过 128 KB。

### 5.4 量化与写回

计算链与通用路径完全一致（Cast 到 fp32 → Div 或 Mul → Add → clip → int16 → half → int8 三段 RINT 链），差别只在搬运：装载用对齐感知的小工具 `QusSingleTileLoad`（32B 对齐且偏移对齐时用 `DataCopy`，否则 `DataCopyPad`），写回 `QusSingleTileStore` 同理二选一，并在写后加一条 `PipeBarrier<PIPE_ALL>` 保证落盘。整个路径没有队列周转，一行数据进来、算完、写回，干脆利落——这正是它对小形状快的原因：**启动成本只有一次下标读取和几条同步**。

---

## 第 6 章 实验：哪些结论是跑出来的

以下实验全部在本机（无 NPU）用 Python 完成，脚本在 `~/workspace/qus_r2/exp/exp_all.py`，可直接复跑。

**E-1a 参考实现自带探针**：`reference.py` 的 `__main__` 里有两组按内置实测结果写的断言（整块覆盖、scale = 2/zp = 10 的组合），运行输出"探针对拍通过"。

**E-1b 手算用例**：第 0.5 节的例子逐位通过，特别确认了 $\operatorname{rint}(11.5) = 12$ 的 ties-to-even 行为——如果实现用的是"四舍五入"，$11.5$ 也会得到 12，但 $\operatorname{rint}(10.5) = 10$ 与四舍五入的 11 不同，这类点正是逐位校验（rtol = 0）时翻车的地方。

**E-2 随机对拍**：用一个逐元素三重循环的独立慢实现（不与参考共享任何代码路径）对拍参考实现：200 个随机用例，覆盖 2–4 维形状、indices 长于 dim0、zero_point 有/无、reciprocal 开/关，**0 处不一致**。过程中还发现一个输入契约问题：我的生成器最初造出了 $\mathrm{idx} + K > R$ 的用例，参考实现直接索引越界报错——这证实了第 0.3 节的契约是真实存在的（kernel 对此是裁剪软着陆，见第 8 章）。

**E-3 Tiling 忠实移植**：把 `quant_update_scatter_tiling.cpp` 的全部算术（形状拆解、整组均衡条件、单分片双分支准入、UB 预算夹取、槽位规则）逐行移植成 Python，对样例在两种配置下运行，都精确复现 host UT 的期望字符串 `32 2 1 1 1 1 1 1 32 32 1 0 0 32 1 0 2 1`，blockDim 均为 2。也就是说第 2.7 节的走读不是我猜的，是算出来的。

**样例数据生成**：`samples/sample.py generate` 可正常生成样例的二进制输入与黄金输出；`verify` 需要先有 kernel 实际运行产出的输出文件才能比对，这一步只能在你的 910B 上完成。

**没有验证的**：本机没有 CANN/NPU，这个包没有被编译过、没有在 910B 上跑过、没有任何耗时数据。包名里的提交号 1185619 是它在平台上的提交记录，但包内没有附带成绩或自验证报告，性能结论要等你那边的运行结果。

---

## 第 7 章 与 11 月 18 日那版的关系（版本谱系）

你 11 月 18 日让我优化的 `code.rar` 是这个算子更早的一份代码；这份 R2（11 月 14 日提交）是**你自己的后续版本**，两者不是同一条线，对比着看能看出 R2 的改进方向：

| 方面 | 11-18 的 code.rar 版 | 本 R2 版 |
|---|---|---|
| 单分片准入 | 条件很窄（要行数大于 2×核数），样例反而走通用路径 | 改为"每核至多一行"时准入，另加列条纹分支，样例正确走单分片 |
| 列切分 | 旧逻辑在 parts ≥ 2 时会算出非正的 count（潜在越界，我当时修了） | 条纹宽度 64 对齐、parts 由核数夹取，无此问题 |
| 分核 | 单纯按行 | 增加整组均衡分支 |
| 队列深度 | 写死 | copySlots/quantSlots 由 tiling 按预算自适应 |
| 参数复用 | — | 增加 ExpandParams 位复制扩展与跨组多块 DMA |

而我在 11-18 优化版里修的那个问题——**`reciprocal_scale` 属性被 host 硬编码为 0**——在 R2 里**依然存在**，见下一章。

---

## 第 8 章 注意事项与疑点清单

1. **`reciprocal_scale` 被静默丢弃（真实缺陷）**：def 声明了这个属性，参考实现实现了它，两条 kernel 路径也都按 `tiling->reciprocalScale` 实现了 Div/Mul 分支——唯独 host tiling 里写死 `tiling->reciprocalScale = 0;` 且**从头到尾不读属性**。图模式下若调用方设了 `reciprocal_scale = true`，结果会按除法算错且不报错。缓解因素：参考实现注释说 aclnn 接口没有这个开关，样例里也是 false，所以平台用例大概率测不到它；但这是"声明了却没实现"的完整链条，修法也简单（tiling 里读 attr 填字段），我在 11-18 的优化版里正是这样修的。
2. **负下标的语义分歧**：kernel 把负下标钳到 0（当作命中块从第 0 行开始），参考实现走 numpy 索引会回绕到尾部——两者对非法输入的行为不同。对合法输入（$0 \le \mathrm{idx}_p$ 且 $\mathrm{idx}_p + K \le R$）没有影响，但这说明负下标在内置语义里本就是未定义输入，不要依赖任何一边的行为。
3. **块越界同理**：$\mathrm{idx}_p + K > R$ 时 kernel 剪掉超出组界的行，参考实现直接报错（E-2 实测）。契约之内无区别。
4. **`scatterRowsPerCore` 是摆设**：只在 host 侧算出来存着，kernel 不读。改 tiling 时别指望动它能影响 kernel 行为。
5. **def 的属性默认值会误导读代码的人**：`axis` 默认 0、`quant_axis` 默认 1 与固定语义（−2、−1）对不上，且根本没人读这两个属性；`reduce` 同理。判断行为以 tiling/kernel 的硬编码为准。
6. **UT 覆盖很薄**：host UT 只有样例一个用例，kernel UT 的数据目录里也只有样例规格；整组均衡、列条纹、双槽流水、bf16 组合这些分支都没有 UT 兜底，改动这些地方时要自己补用例验证。
7. **UT 配置 ≠ 设备配置**：host UT 用 64 核 / 256 KB UB，910B 是 48 核 / 192 KB。样例的 tiling 在两种配置下恰好相同（E-3 已验证），但换个形状就未必了——在本机推 tiling 结论时记得用设备配置复核。

---

## 附录 A 实验索引

| 编号 | 内容 | 结论 |
|---|---|---|
| E-1a | reference.py 自带探针 | 通过（"探针对拍通过"） |
| E-1b | 手算用例（含 11.5 的 ties-to-even） | 输出 $[12, -7, 6, 2]$，逐位一致 |
| E-2 | 独立慢实现 vs 参考实现，200 随机用例 | 0 处不一致；顺带证实 $\mathrm{idx}+K\le R$ 契约 |
| E-3 | tiling 算术忠实移植，两种平台配置 | 精确复现 UT 期望的 18 个字段，blockDim = 2 |

## 附录 B 文件地图

| 文件 | 作用 |
|---|---|
| `op_host/quant_update_scatter_def.cpp` | 4 种 dtype 组合、属性、ascend910b 配置 |
| `op_host/quant_update_scatter_infershape.cpp` | 输出形状 = var 形状 |
| `op_host/quant_update_scatter_tiling.cpp` | 第 2 章的全部切分与预算算术 |
| `op_kernel/quant_update_scatter_tiling_data.h` | 18 字段 tiling 结构体（带行视角注释） |
| `op_kernel/quant_update_scatter_tiling_key.h` | schMode 2 位模板参数（4 个枚举） |
| `op_kernel/quant_update_scatter.cpp` | 入口：运行期按 dtypeMode 分派、按 colsPerCore 选路径 |
| `op_kernel/quant_update_scatter.h` | 通用路径（第 4 章） |
| `op_kernel/quant_update_scatter_single_tile.h` | 单分片路径（第 5 章） |
| `samples/reference.py` | 语义参考实现（对齐 cann-9.1.0 内置源码 + 实测探针） |
| `samples/case.json` / `sample.py` | 公开样例定义与数据生成/校验 |
| `tests/ut/op_host/test_quant_update_scatter_tiling.cpp` | 样例的期望 tiling 字符串（第 2.7 节） |
