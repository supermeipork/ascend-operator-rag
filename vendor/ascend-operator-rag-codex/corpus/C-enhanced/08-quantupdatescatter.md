# 第八题 QuantUpdateScatter（CANN 9.1.0 / Ascend 910B）

> 版本谱系：本文主体是 R2 版（提交号 1185619，2026-11-14）；另有 2026-11-18 优化版（只改 tiling + 单分片 kernel 守卫，见 5.5）。验证状态：语义与 tiling 算术经 CPU 实验对拍（E-1～E-3、随机 200 例、60/60 随机 + 216 配置网格）；**本包从未在 910B 上编译或计时，无任何设备耗时数据**；本题真实 TBest 未知（4.13 / 4.06 / 4.42 / 4.41 / 4.83 µs 是 MultilabelMarginLoss 的榜单，不要混用）。

## 1. 算子定义与数学语义

QuantUpdateScatter 做两件事合成一个输出：先把 int8 大矩阵 `var` 复制为输出，再把浮点更新块 `updates` 逐元素**量化成 int8**、按 `indices` 指定的位置**覆盖**写入。对应框架接口 `aclnnInplaceQuantScatter` 的带独立输出版本，语义与 CANN 9.1.0 内置内核（`quant_update_scatter_regbase.h`）一致。

**量化公式**（全算子唯一的一条「计算」）：对 updates 中每个元素 $u$，其所在**列** $j$ 有一对参数：scale $s_j$（`quant_scales`）与 zero_point $z_j$（`quant_zero_points`，可选）：

$$q = \operatorname{clip}\Big(\operatorname{rint}\big(\tfrac{u}{s_j} + z_j\big),\; -128,\; 127\Big)$$

- 量化轴固定为最后一维（quant_axis = −1）：scale / zero_point **逐列**，同列所有行共用；
- 顺序不可换：先除、再加 zero_point、**最后才取整**；
- `rint` 是就近取整、`.5` 取偶（ties-to-even）：rint(11.5) = 12、rint(10.5) = 10。本题校验容差 rtol = atol = 0（**逐位精确**），取整方式差一点就全错；
- 属性 `reciprocal_scale = true` 时变为乘法形式 $q = \operatorname{clip}(\operatorname{rint}(u \cdot \frac{1}{s_j} + z_j))$（内置内核的 `DivMode=MUL` 分支）。

**散射公式**：固定最后两维看：axis = −2 是行块维，$R$ = var 在 axis 维的长度（`rowsPerGroup`），$K$ = updates 在 axis 维的长度（`kRows`），$C$ = 最后一维长度（`cols`，也是 scale/zp 的长度）。`indices` 第 $p$ 个元素 $\mathrm{idx}_p$ 指定 updates 第 $p$ 个块写入 var 第 $p$ 个分片的起始行：

$$\mathrm{out}[p, \ldots, \mathrm{idx}_p + k, \; j] = q\big(\mathrm{updates}[p, \ldots, k, \; j]\big), \quad k = 0, \ldots, K-1$$

未被覆盖的位置保持 var 原值。量化只与 updates 自身的值有关，**不是 scatter-add，是纯覆盖**（`reduce` 属性固定 `"update"`）。

**「组」（group）**：var 可切成 $G = \text{var.dim0} \times \prod(\text{中间维})$ 个 $R \times C$ 矩阵；第 $g$ 组对应 $p = \lfloor g / \text{innerProd} \rfloor$，同一 $p$ 的 innerProd 个组共用同一 $\mathrm{idx}_p$。全包 tiling 与 kernel 都在 $(G \cdot R) \times C$ 的「行视角」上工作。

输入输出与 dtype 组合（def 用四列平行列表声明，编号即 `dtypeMode`）：

| dtypeMode | updates | scales / zero_points | indices |
| --- | --- | --- | --- |
| 0 | fp16 | fp32 / int32 | int32 |
| 1 | fp16 | fp32 / int32 | int64 |
| 2 | bf16 | bf16 / bf16 | int32 |
| 3 | bf16 | bf16 / bf16 | int64 |

输入：var（int8）、indices（一维）、updates、quant_scales（长度 C）、quant_zero_points（可选，缺省全 0）；输出 var_out 与 var 同形同 dtype（int8）。属性：`reduce`（只有 "update" 语义，kernel 不读）、`axis` / `quant_axis`（默认值 0 / 1 与真实固定语义 −2 / −1 对不上，且**无人读**，以 tiling/kernel 硬编码为准）、`reciprocal_scale`（见第 6 节缺陷）。

## 2. 参考实现与边界情况

参考实现 `samples/reference.py` 按内置源码 + 实测探针确定语义。公开样例：var $[1,2,32]$ int8，indices $[0]$，updates $[1,1,32]$ fp16，scale 为 $[0.5,1,2,4]$ 循环的 32 个 fp32，zero_point 为 $[-2,-1,0,1,2]$ 循环的 int32；只有第 0 行被量化覆盖，第 1 行原样复制；rtol = atol = 0。

边界规则（均经代码与实验确认）：

- **有效块数** $P = \min(\text{indices 长度}, \text{updates.dim0}, \text{var.dim0})$：indices 更长时多出的下标直接忽略；
- **输入契约**：要求 $\mathrm{idx}_p + K \le R$。参考实现对违规输入直接索引越界报错（E-2 实测证实契约真实存在）；kernel 是**防御性裁剪软着陆**（见下）；
- **kernel 的钳制**：下标钳到 $[0, R]$，命中行区间 $[\,gR + \mathrm{idx}_p,\; gR + \mathrm{idx}_p + \min(K, R - \mathrm{idx}_p)\,)$ 与本核行区间求交；下标为负按 0 处理，超过 $R$ 命中为空，块尾超组界被剪掉；
- **负下标语义分歧**：kernel 把负下标钳到 0（命中块从第 0 行开始），参考实现走 numpy 索引会回绕到尾部——两者对非法输入行为不同，合法输入（$0 \le \mathrm{idx}_p$ 且 $\mathrm{idx}_p + K \le R$）下无区别；负下标在内置语义里是未定义输入，不要依赖任何一边；
- 中间维度逐维对齐，不做广播。

手算例（E-1b 逐位通过）：var $[1,2,4]$ 全零，indices $[1]$，updates 全 3.0（K=1），scale $[2,1,0.5,4]$，zp $[10,-10,0,1]$ → 输出第 1 行 $= [12, -7, 6, 2]$（其中 $3/2+10=11.5 \to \text{rint} = 12$），第 0 行保持全零。

## 3. 实现结构

### 3.1 Host tiling：18 个 int64 字段决定一切

tiling 产物是 `QuantUpdateScatterTilingData` 的 **18 个 int64 字段** + blockDim + tilingKey。kernel 的一切行为由这 18 个数决定。

**形状拆解**：$C$ = var 最后一维，$R$ = 倒数第二维，$K$ = updates 倒数第二维，innerProd = 中间维乘积，$G$、$P$ 如第 1 节。形状不可用时六个量全部清零，kernel 见零直接返回（全包统一的「空转」约定）。

**分核**：默认按行均分——总行数 $G \cdot R$ 除以 AIV 核数得 `copyRowsPerCore`，blockDim $= \min(\text{核数}, \text{总行数})$。另有**整组均衡**分支 `groupCores`：当 $C \le 1024$ 且 32 对齐、innerProd > 1、有效组数足够多、每核行数不少于一组（或 K 够大）时改为按整组分配（一组不被两个核劈开），kernel 的 `Process` 里有专门一段按此规则重算行区间。

**单分片准入**（`copyRowsPerCore == 1`，即核多到每核至多一行时）：

- 整行分支：$C \le 512$ 且（C 是 32 的倍数，或总共只有 1 行），且 UB 预算 $\lceil C/32 \rceil \times 32 \times 31 + 320 \le$ 可用 UB → `colsPerCore = C`，一核一整行；
- 列条纹分支（stripe）：$C \ge 1024$、总行数 ≤ 核数一半、列对齐到 64 → 一行沿列切成宽约 512 的条纹，blockDim = 总行数 × colParts。64 列对齐的原因：输出是 int8，64 列为界保证两个核不写进同一个输出扇区（sector），避免写冲突。

常数 **31**（`VEC_BYTES_PER_ELEM`）是「每个量化元素在 UB 里的规划字节数」：updates 输入、scale、zp、5 个 fp32 工作区与输出队列按元素摊约 31 字节（单分片路径的逐项求和也是 31，见 3.3，两边是同一笔账）；它是个保守规划值，个别检查再 +3 留余量。

**UB 预算（通用路径，互相夹）**：`vecTileElems`（向量分片，上限 4096）先按形状估（整行能装下时希望一个分片装 rowsInTile 整行，再向上对齐 32），再被「copy 分片之后的剩余容量」反向夹一遍；`copyTileBytes`（名义 32KB）按每核实际字节估算，再被「留出至多 1024 个量化元素空间后的容量」夹住。192KB UB 且量化分片满 4096 时有专门规则：优先保住完整的 4096 元素量化分片、copy 分片让路。目的只有一个：copy 与 quant 两套缓冲同时存在，谁都不能按独占 UB 定尺寸。

**槽位自适应**：`copySlots` 默认 2，每核复制量 ≥ 4 个完整 copy 分片且预算装得下时升 4；`quantSlots` 默认 1，有量化工作且（每核多行或行宽超过一个向量分片）且预算够时升 2（开启双槽预取）。单分片路径被选中时两者保持默认。注意 `scatterRowsPerCore` 只是 host 侧估计值，**kernel 根本不读它**。

**Key 双保险**：`schMode` 编码 bit0 = indices int64、bit1 = bf16 组合，得 0–3（2 位模板参数）。host 把同一值写两份：一份做 tilingKey 选二进制，一份写进 tilingData 的 `dtypeMode`；kernel 入口以 `dtypeMode` 为准做运行期分派——即使二进制选错也不会跑错 dtype 分支。

**样例 tiling（E-3 移植复现）**：var $[1,2,32]$ → C=32、R=2、K=1、G=1、P=1，总行数 2，blockDim=2，copyRowsPerCore=1，走单分片整行分支 colsPerCore=32、colParts=1。18 字段（结构体顺序）：

```
32 2 1 1 1 1 1 1 32 32 1 0 0 32 1 0 2 1
```

与 host UT 期望逐字段一致；CPU 移植在 UT 配置（64 核 / 256KB UB）与设备配置（48 核 / 192KB UB）下都复现此串，blockDim 均为 2——样例最终由 2 个核走单分片路径、一核一行完成。

### 3.2 通用路径（`quant_update_scatter.h`，460 行）

设计起点是一条所有权原则：**每个输出行只归一个核负责**，结构上不存在跨核写同一行，不需要原子、不需要加锁。入口分派：`colsPerCore > 0` 走单分片路径，否则走通用路径。

每核拿到行区间 $[rowStart, rowEnd)$ 后两阶段：

1. **量化阶段** `QuantizeRanges`：只处理命中行，量化结果直接写到 var_out 对应行；
2. **复制阶段**（仅非原地时）：用游标扫过各组命中区间，把区间内未命中行逐段复制（相邻未命中行合并成一次连续复制）。原地（var == var_out）时整段跳过。

两阶段缓冲都是**懒初始化**：量化缓冲在第一次真有命中行时才建，复制队列在第一次真要复制时才建——只复制不量化的核不为另一套缓冲付启动成本。

关键机制：

- **下标一元缓存**：同一 $p$ 被 innerProd 个组共用，kernel 用 `cachedP_`/`cachedIdx_` 缓存标量读回的 `indices[p]`，p 不变不再读 GM；
- **整行批处理**：$C \le$ vecTileElems 且 32 对齐时，一个分片装 $\lfloor \text{vecTileElems}/C \rfloor$ 整行，命中行按整行批量处理；
- **跨组多块 DMA**：某组命中行整段落在本核区间且行数 ≤ rowsInTile 时，把连续多组的命中行合并成一次 `DataCopyPad`（blockCount + src/dst gap 描述「源端每块隔 K−rows 行、目的端每块隔 R−rows 行」）。合并块数被三重夹取：rowsInTile 容量、剩余组数、不跨 $p$ 边界（跨了下标就变）；
- **参数装载与位复制扩展**：逐列参数只装一次（`paramsReady` 标志贯穿整个列分片的所有组）；`PrepareParams` 一次性转成 fp32（bf16/int32 用 Cast，fp32 用 `Adds +0` 恒等搬运，无 zp 时 `Duplicate` 填 0）；分片行数 > 1 时 `ExpandParams` 用**按位复制**扩展参数（fp32 参数按 uint16 通道 `Or(x,x,x)` 自我复制、二倍生长）——scale 是要精确复用的常数，不能让它在扩展时被任何算术碰一下。

**量化链（FinishTile，与内置内核逐位对齐）**：

$$u \xrightarrow{\text{Cast}} \text{fp32} \xrightarrow{\text{Div（或 Mul）}} \div s_j \xrightarrow{\text{Add}} + z_j \xrightarrow{\text{Maxs/Mins}} [-128,127] \xrightarrow{\text{CAST\_RINT}} \text{int16} \xrightarrow{\text{CAST\_RINT}} \text{half} \xrightarrow{\text{CAST\_RINT}} \text{int8}$$

三段 Cast 链不是多余：进入 Cast 前数值已被 clip 到 $[-128,127]$，rint 后是该范围内的整数，这些整数在 int16 与 half 里都能精确表示，后两段 Cast 不再产生舍入——整条链严格等价于**一次** ties-to-even 取整，无二次舍入误差。half 中转张量借用 `updF32Buf_` 的存储（fp32 updates 已被消费完，生命周期不重叠）。

### 3.3 单分片路径（`quant_update_scatter_single_tile.h`，160 行）

不用 TPipe、不用队列：全部缓冲是手工算偏移的裸 `LocalTensor`，同步只用一对 HardEvent 旗标。每核由 block 号反推 `row = block / colParts`、`col = (block % colParts) × colsPerCore`，恰好管一行或一条条纹。

流程：先**标量读**本行所属组的下标（一次 DataCopyPad 读一个数 + `MTE2_S` + `GetValue`），按同样的区间公式判断：

- 未命中且原地 → **直接返回**，这一行连搬都不搬；
- 未命中且非原地 → 复制支路搬这一行；
- 命中 → 量化支路（计算链与通用路径完全一致）。

手工 UB 排布的关键细节：9 个缓冲段**每段之间垫一个 32B datablock**，注释写明目的——*Stagger buffer starts by one datablock to put the operands of Div/Add in different UB bank groups*：让 Div/Add 的两个源操作数落在不同 bank group 里（这是真实硬件 bank 冲突的错峰手法；对照第六题 PadV3Grad：那道题找不到可错峰的带步长访问点，本题作者在单分片路径里主动做了段间错峰）。每元素总字节由各 dtype 尺寸求和（fp16 组合 $1+2+4+4+4\times4+2+2 = 31$ 字节，正是 3.1 的规划常数 31），`static_assert` 在编译期钉死：最大 4096 元素时总占用 ≤ 128KB。装载/写回用对齐感知小工具：32B 对齐用 `DataCopy`，否则 `DataCopyPad`；写后加一条 `PipeBarrier<PIPE_ALL>` 保证落盘。整条路径启动成本只有一次下标读取和几条同步——这是它对小形状快的原因。

## 4. 性能瓶颈分析

1. **小形状下启动成本主导**：样例只有 2 行数据，通用路径的双套缓冲初始化、队列建立都是纯固定开销——这正是单分片路径（无队列、懒判断、未命中原地直接返回）存在的理由，也是 tiling 准入要把「每核至多一行」的小问题分流出去的原因。
2. **逐组标量读下标的往返**：通用路径每组要标量读一次 `indices[p]` 并同步；没有一元缓存时，innerProd 大的形状会把这笔开销放大 innerProd 倍。
3. **搬运与计算不重叠（单槽时）**：quantSlots=1 时「搬一片、算一片」串行；copy 侧同理。槽位升上去的前提是 UB 预算——两套缓冲互相夹尺寸，宽行形状下预算先紧。
4. **参数扩展与装载**：参数只装一次已是最优，但 `ExpandParams` 的位复制扩展在行数多时仍是一笔向量开销；跨组多块 DMA 合并被「不跨 p 边界」夹住，innerProd=1 的形状（每组一个下标）天然合并不了几组。
5. **复制阶段的碎片化**：命中行把未命中区间切碎时，复制段数变多；相邻合并只能救连续段，命中行密集交错时复制 DMA 条数上升。

## 5. 专业优化方法

### 5.1 双槽预取流水（quantSlots == 2）

`QuantContiguous` 在 quantSlots 为 2 且行数多于一个分片时走预取版：先发出第一片的 `LoadUpdate`，之后每轮**先发下一片的搬入、再算当前片**（FinishTile），让 MTE2 搬运与向量计算重叠；quantSlots 为 1 时是串行版。是否开启由 tiling 按预算决定（见 3.1）——改动时注意这是 tiling 决策，不要在 kernel 里写死。

### 5.2 复制侧预取队列（copySlots 2 → 4）

复制走 `TQueBind` 直通队列：`CopyRows` 先按槽位深度把分片预装进队列（填满 copySlots 个槽），再逐个 DeQue 写出——让搬入跑在写出前面。槽位由 tiling 在「每核复制量 ≥ 4 个完整分片且预算装得下」时升到 4。

### 5.3 跨组多块 DMA 合并

把连续多组命中行合并为一次 `DataCopyPad`（blockCount + 双侧 gap），把 $O(\text{组数})$ 条 DMA 压成常数条。条件：每组命中行整段在本核区间内、行数 ≤ rowsInTile；夹取：rowsInTile 容量、剩余组数、`innerProd - group % innerProd`（不跨 p）。风险：gap 描述错一位就是整片写错位置，改动后必须用多组不同下标的用例对拍。

### 5.4 参数一次装载 + 位复制扩展

逐列参数在整个列分片内只装一次、只转一次 fp32；多行扩展用按位复制（`Or(x,x,x)` 自我复制）而非算术广播——保证 scale 的位模式原样复用，不引入任何浮点舍入。这是「常数精确复用」的通用手法：凡是要逐位复用的参数，扩展只能走位操作，不能走计算。

### 5.5 2026-11-18 优化版的两处改动（CPU 验证）

对更早一版代码的优化包只改两个文件：

- **tiling：重写单分片选择**——`colsPerCore` 改为按分片宽度 align32 取值（旧版准入条件过窄，样例反而走通用路径；旧版列切分在 parts ≥ 2 时还会算出非正 count，有潜在越界）；同时在该版里修了 reciprocal_scale 读取（见第 6 节）；
- **kernel：单分片路径加 early-out 守卫**——行越界 / count ≤ 0 直接返回。

验证（全部 CPU）：新 tiling 的 Python 精确移植复现 host UT 期望的 18 字段；60/60 随机用例与 `reference.py` 语义一致；216 配置网格零回归；另有 167 个单分片形状配置通过覆盖/计数/tile 检查。**未做设备编译与计时。**

### 5.6 优化纪律

- 改 tiling 分支（整组均衡、列条纹、双槽流水、bf16 组合）前先自备对拍用例：包内 UT 只覆盖样例一个用例（见第 6 节），这些分支没有 UT 兜底；
- 在本机推 tiling 结论时用**设备配置**（48 核 / 192KB UB）复核，不要用 UT 配置（64 核 / 256KB）——样例在两种配置下恰好相同，换个形状未必。

## 6. 常见坑与 UT 陷阱

1. **`reciprocal_scale` 被静默丢弃（R2）**：def 声明了该属性，参考实现实现了它，两条 kernel 路径都按 `tiling->reciprocalScale` 实现了 Div/Mul 分支——唯独 host tiling 写死 `tiling->reciprocalScale = 0` 且从不读属性。图模式下调用方设 `reciprocal_scale = true` 会按除法**算错且不报错**。缓解因素：aclnn 接口没有这个开关、样例里也是 false，平台用例大概率测不到。
- **修复（已交付，host 侧验证）**：只改 `quant_update_scatter_tiling.cpp` 一处——用 `context->GetAttrs()` + `GetAttrPointer<bool>(3)` 读属性（属性声明顺序 reduce(0) / axis(1) / quant_axis(2) / reciprocal_scale(3)，host UT 压栈顺序相同，索引 3 正确）；attrs 或 attr 指针为空时保持 0（空安全）。样例属性为 false 时写入 0，与原行为一致，所以 **host UT 期望串 `32 2 1 1 1 1 1 1 32 32 1 0 0 32 1 0 2 1` 不变**（reciprocalScale 是第 12 个字段）；为 true 时写 1，kernel 走 Mul 分支，kernel 侧无需改动。验证方式：翻转 UT 的第 4 个属性为 true，确认第 12 个 tiling 字段变 1。修复未在本环境编译（无 CANN）。
2. **def 属性默认值误导**：`axis` 默认 0、`quant_axis` 默认 1 与固定语义（−2、−1）对不上且无人读；`reduce` 同理。判断行为以 tiling/kernel 硬编码为准，不要按 def 默认值推语义。
3. **`scatterRowsPerCore` 是摆设**：只在 host 侧算出存着，kernel 不读；改 tiling 时别指望动它影响 kernel。
4. **UT 覆盖很薄**：host UT 只有样例一个用例，kernel UT 数据目录也只有样例规格；整组均衡、列条纹、双槽流水、bf16 组合都没有 UT 覆盖。
5. **UT 配置 ≠ 设备配置**：host UT 用 64 核 / 256KB UB，910B 是 48 核 / 192KB UB。样例 tiling 在两配置下恰好相同（E-3 已验证），但这是样例的巧合，不是一般结论。
6. **取整方式是逐位校验的翻车点**：rtol = 0 时，rint 的 ties-to-even 与「四舍五入」只在.5 点上不同（如 10.5 → 10 vs 11），这类点最容易漏检——对拍用例要专门构造 $u/s_j + z_j$ 恰为 x.5 的输入。
7. **量化顺序不可交换**：先加 zero_point 再取整、先 clip 再 Cast；把 clip 挪到 Cast 之后或用单次 fp32→int8 直转都会引入二次舍入，与内置内核逐位对不齐。

## 7. 910B 验证清单

环境：CANN 9.1.0、Ascend 910B。先 `source set_env.sh`，装 Python 依赖 `numpy`、`ml_dtypes`（reference 若 import 再加 `torch`/`tensorflow`）。

1. **Build**：`bash build.sh -j4`。成功标志：`build/op_kernel/ascendc_kernels/binary/ascend910b/` 下有 kernel `.o`，且有非空 `build/custom_opp_*.run`。
2. **Host UT（`-u`）**：`NLOHMANN_JSON_INCLUDE_DIR=... GTEST_SOURCE_DIR=... bash build.sh -j4 -u`。**成功标志**：样例 $[1,2,32]$ 产出 18 字段 tiling 串 **`32 2 1 1 1 1 1 1 32 32 1 0 0 32 1 0 2 1`**，且 `colsPerCore=32, colParts=1`（走单分片路径）。对 2026-11-18 优化版：旧代码在此处产出 `0, 1`（走错路径），所以这一条 UT 通过就是单分片修复落地的直接证据。若同时应用了 reciprocal_scale 修复，期望串**不变**（样例属性 false → 第 12 字段仍 0）。
3. **Kernel UT**：`-u` 内含 `sample.py generate` → `verify` 的 CPU 往返；注意它只验样例规格。
4. **Device 示例（`-e`）**：`DEVICE_ID=0 bash build.sh -j4 -e`——构建 RUN 包、装到 `build/packages/`、在 device 0 跑 aclnn 示例并与 `reference.py` 比对（逐位精确口径）。失败时保留完整日志：失败阶段（build / UT / -e verify）直接指向两个改动文件中的哪一个先查。
5. **提交后回传**：CANNJudge 逐点 µs 时间与本题排行榜截图——本题真实 TBest 尚无记录，第一次提交即建立基线；不要拿 MultilabelMarginLoss 的 TBest（4.13 / 4.06 / 4.42 / 4.41 / 4.83 µs）当本题目标。
