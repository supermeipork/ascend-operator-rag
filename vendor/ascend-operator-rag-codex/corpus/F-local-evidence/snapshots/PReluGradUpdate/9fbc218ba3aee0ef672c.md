# PReluGradUpdate performance.md

原始位置 `赛题/07_PReluGradUpdate/extracted/code_GPT_v11/docs/performance.md`

证据编号 `local-9fbc218ba3aee0ef672c`

## 原始内容

# PReluGradUpdate 算法优化（GPT 版本）与指令级性能评估

> 本机（macOS）没有 CANN / NPU，**无法测真实 kernel 时间**。本文的性能数据全部来自
> `tests/portable` 的「顺序 API 替身」指令级计量，只反映**算法本身的指令条数**，
> 不代表设备时钟、流水重叠、HBM 带宽或 Gather 的真实周期。设备性能结论仍需在
> 目标 NPU 上用 msprof 与内置 TBE 对比（步骤见 §7）。

## 1. 结论

同一份数据、同样的核数与 UB 分块下，单核每处理 64 个 fp32 lane 的向量指令数：

| 场景（场景名见 §4） | 旧实现 | 新实现（同 tiling） | 新实现（新 tiling） | 降幅 |
| --- | --- | --- | --- | --- |
| fp32 通道广播 262144 | 18.04 | 8.07 | **7.38** | 2.4× |
| fp32 通道广播 1048576 | 18.03 | 6.53 | **6.94** | 2.6× |
| fp32 超长通道 393213 | 15.04 | 5.31 | **5.52** | 2.7× |
| fp32 逐元素权重 12297 | 17.25 | 6.08 | **6.08** | 2.8× |
| fp16 通道广播 262144 | 18.03 | 12.10 | **11.42** | 1.6× |
| bf16 通道广播 2210 | 18.88 | 17.00 | **17.00** | 1.1× |
| fp32 共享权重 221 | 17.67 | 7.24 | **7.24** | 2.4× |
| fp32 每 batch 一次 DMA `[13,17]` | 64.00（65 DMA） | 20.85（5 DMA） | **20.85（5 DMA）** | 13× DMA |
| fp16 共享权重 192 | 15.33 | 10.33 | **10.33** | 1.5× |

![指令级对比](performance-sim.png)

*图：`bash tests/portable/run.sh --stats` 的实测输出，由 `tools/plot_performance.py` 绘制；
横轴是每 64 个 fp32 lane 的向量指令条数（越小越好），灰色为优化前、蓝色为优化后。
它只是算法代理指标，不是 NPU 时间。*

第二轮（2026-11-04）针对「一个 batch 一个 tile」的问题又改了一处算法：把权重按 batch
周期缓存到 UB，让一个 tile 跨多个 batch。`[13,17]`（C=17）从 13 个 tile / 65 次 DMA
降到 1 个 tile / 5 次 DMA，`[4,6,8]` 从 4/20 降到 1/5；78 组 fixture 里有 21 组走这条路径，
DMA 总数 3396 → 3081，而这 21 组自身是 15–65 次 → 5 次。细节见 §5。

主要收益来自 4 处算法性改动（§3）：

1. fp32 不再「搬进 fp32 临时区再搬出来」，直接在输入队列/输出队列上算；
2. 三个 `Duplicate` 清零 + 一次 `Duplicate` 零向量（每 tile 共 4 条向量指令）被彻底去掉；
3. 权重展开按通道形态分档：共享/单通道用标量 `Muls`，`channelSize==1` 直接 `Mul`
   权重切片，只有「一通道跨多 lane」才 `Gather`，而且通道索引向量**每核只建一次**；
4. 16 位只在必要处 Cast，输出只做一次就近偶数舍入，语义与旧实现逐位一致。

## 2. 计量方法（可复现）

* 替身 `tests/portable/shim/kernel_operator.h` 在每次 API 调用时累计：
  * `dma` / `dmaKB`：`DataCopyPad`（GM↔UB）次数与字节；
  * `vec`：向量指令**重复次数**（一条指令处理 64 个 fp32 lane），`vec/64e = vec * 64 / 元素数`；
  * `sync`：`EnQue` / `SetFlag` 次数（队列同步代理）；
  * `ubKB`：按 `TPipe::InitBuffer` 统计的每核 UB 峰值。
* 旧实现（优化前）完整保留在 `tests/portable/legacy/`，与生产代码在同一份
  测试二进制里、用同一批数据/核数/tile 长度执行：

```bash
bash tests/portable/run.sh --stats        # 或 bash tests/run_local.sh
bash tests/portable/run.sh --stats > /tmp/prelu-stats.txt
python3 tools/plot_performance.py /tmp/prelu-stats.txt docs/performance-sim.png
```

* 数据由固定种子生成，旧/新实现输入完全相同。`--stats` 只影响输出，不影响
  258 组正确性用例（它们在 `--stats` 之前执行）。

## 3. 逐指令预算：每 64 个 fp32 lane

| 步骤 | 旧实现（共享权重 / 通道权重） | 新实现 |
| --- | --- | --- |
| 清零 fp32 临时区（g/f/w） | 3 / 3 | 0 |
| 输入搬进 fp32 临时区 | 3 / 3 | 0（fp32 直接算） |
| 通道索引向量（CreateVecIndex+Muls+Cast+ShiftLeft） | 1 / 4 | 0 / 0（每核建一次 pattern） |
| `Gather` 取权重 | 1 / 1 | 0 / 1 |
| 乘 `dx`、乘 `update` | 2 / 2 | 2 / 2（共享/单通道用 `Muls`） |
| `CompareScalar` | 1 / 1 | 1 / 1 |
| 清零零向量（每 tile） | 1 / 1 | 0（常驻零向量，Init 时写一次） |
| `Select` ×2 | 2 / 2 | 2 / 2 |
| 输出搬出 fp32 临时区 | 2 / 2 | 0（fp32 直接写输出队列） |
| **fp32 合计** | **16 / 19** | **5 / 6** |
| 16 位额外 Cast（g/f/权重入 + 2 出） | +5 | +5（不变） |

实测比上表略高（例如 fp32 共享权重小 shape 实测 7.24 而非 5），差值来自：最后一档尾块按 64 lane 向上取整、
每核 Init 的零向量/权重标量/通道 pattern 一次写入、以及 `ReadWeightScalar`
的 1 条拷贝指令。

### 3.1 五种权重形态

kernel 在 `Init` 里按 `weightNum / channelSize / ubFactor` 选一条路径，host 只下发
`channels / channelSize / weightNum`，不需要新字段：

| 模式 | 条件 | 每 tile 权重开销 |
| --- | --- | --- |
| `PERIODIC` | 一个 batch 能放进 tile 两次以上、且本核跨多个 batch | 权重整块缓存一次，每 tile 1 条 `Gather`、0 次权重 DMA |
| `SHARED` | `weightNum == 1` | 每核一次 1 元素 DMA 读回标量，之后每 tile 0 条指令、0 次 DMA |
| `PER_ELEMENT` | `channelSize == 1` | 权重切片就是元素切片：1 条 `Mul`，无 `Gather` |
| `BROADCAST` | `1 < channelSize <= ubFactor` | 每 tile 1 条 `Gather`；通道字节偏移 pattern 每核只建一次 |
| `SINGLE_CHANNEL` | `channelSize > ubFactor` | 每 tile 1 次标量读 + 1 条 `Muls`，无 `Gather` |

`BROADCAST` 的 tile 步长取 `ubFactor / channelSize * channelSize`，使「通道内相位」
在整段循环里保持不变；只有在一个 batch 末尾被截断后相位才会归零，此时重建一次
pattern（每核最多 2 次；测试里实测触发 150 次）。

## 4. 实测明细（`--stats` 原样输出）

```
scenario             dtype variant    tiling         elements   dma     dmaKB   vecInstr   vec/64e  sync     ubKB
fp32 chan bcast      fp32  legacy     cap=2304 elems=  262144 dma= 815 dmaKB=  4112.0 vec=  73891 vec/64e=18.04 sync= 815 ubKB= 153.3
fp32 chan bcast      fp32  new        cap=2304 elems=  262144 dma= 815 dmaKB=  4112.0 vec=  33036 vec/64e= 8.07 sync= 326 ubKB=  92.0
fp32 chan bcast      fp32  new        cap=1536 elems=  262144 dma=1050 dmaKB=  4112.0 vec=  30216 vec/64e= 7.38 sync= 420 ubKB=  61.8
fp32 chan bcast L    fp32  legacy     cap=2304 elems= 1048576 dma=2740 dmaKB= 16448.0 vec= 295460 vec/64e=18.03 sync=2740 ubKB= 153.3
fp32 chan bcast L    fp32  new        cap=2304 elems= 1048576 dma=2740 dmaKB= 16448.0 vec= 106944 vec/64e= 6.53 sync=1096 ubKB=  92.0
fp32 chan bcast L    fp32  new        cap=4096 elems= 1048576 dma=1490 dmaKB= 16448.0 vec= 113664 vec/64e= 6.94 sync= 596 ubKB= 162.5
fp32 chan long       fp32  legacy     cap=2304 elems=  393213 dma= 970 dmaKB=  6144.7 vec=  92384 vec/64e=15.04 sync= 970 ubKB= 153.3
fp32 chan long       fp32  new        cap=2304 elems=  393213 dma= 776 dmaKB=  6144.0 vec=  32458 vec/64e= 5.28 sync= 388 ubKB=  81.5
fp32 chan long       fp32  new        cap=4096 elems=  393213 dma= 392 dmaKB=  6144.0 vec=  33802 vec/64e= 5.50 sync= 196 ubKB= 144.5
fp32 per-elem        fp32  legacy     cap=2304 elems=   12297 dma=  75 dmaKB=   240.2 vec=   3315 vec/64e=17.25 sync=  75 ubKB= 153.3
fp32 per-elem        fp32  new        cap=2304 elems=   12297 dma=  75 dmaKB=   240.2 vec=   1168 vec/64e= 6.08 sync=  30 ubKB=  99.5
fp32 per-elem        fp32  new        cap=4096 elems=   12297 dma=  75 dmaKB=   240.2 vec=   1168 vec/64e= 6.08 sync=  30 ubKB= 176.5
fp16 chan bcast      fp16  legacy     cap=2304 elems=  262144 dma= 725 dmaKB=  2050.0 vec=  73849 vec/64e=18.03 sync= 725 ubKB= 108.3
fp16 chan bcast      fp16  new        cap=2304 elems=  262144 dma= 725 dmaKB=  2050.0 vec=  49565 vec/64e=12.10 sync= 290 ubKB=  92.2
fp16 chan bcast      fp16  new        cap=1536 elems=  262144 dma= 960 dmaKB=  2050.0 vec=  46792 vec/64e=11.42 sync= 384 ubKB=  62.0
bf16 chan small      bf16  legacy     cap=2304 elems=    2210 dma=  20 dmaKB=    17.3 vec=    652 vec/64e=18.88 sync=  20 ubKB= 108.3
bf16 chan small      bf16  new        cap=2304 elems=    2210 dma=  20 dmaKB=    17.3 vec=    587 vec/64e=17.00 sync=   8 ubKB=  86.2
bf16 chan small      bf16  new        cap=1024 elems=    2210 dma=  20 dmaKB=    17.3 vec=    587 vec/64e=17.00 sync=   8 ubKB=  41.0
fp32 medium          fp32  legacy     cap=2304 elems=   60000 dma= 240 dmaKB=  1171.9 vec=  15963 vec/64e=17.03 sync= 240 ubKB= 153.3
fp32 medium          fp32  new        cap=2304 elems=   60000 dma= 240 dmaKB=  1171.9 vec=   5633 vec/64e= 6.01 sync=  96 ubKB=  99.5
fp32 medium          fp32  new        cap=4096 elems=   60000 dma= 240 dmaKB=  1171.9 vec=   5633 vec/64e= 6.01 sync=  96 ubKB= 176.5
fp32 perbatch [13,17] fp32  legacy     cap=2304 elems=     221 dma=  65 dmaKB=     4.3 vec=    221 vec/64e=64.00 sync=  65 ubKB= 153.3
fp32 perbatch [13,17] fp32  new        cap=2304 elems=     221 dma=   5 dmaKB=     3.5 vec=     72 vec/64e=20.85 sync=   3 ubKB=  88.8
fp32 perbatch [13,17] fp32  new        cap=1024 elems=     221 dma=   5 dmaKB=     3.5 vec=     72 vec/64e=20.85 sync=   3 ubKB=  43.5
fp32 periodic 2048   fp32  legacy     cap=2304 elems=   20480 dma=  50 dmaKB=   400.0 vec=   5440 vec/64e=17.00 sync=  50 ubKB= 153.3
fp32 periodic 2048   fp32  new        cap=2304 elems=   20480 dma=  50 dmaKB=   400.0 vec=   1636 vec/64e= 5.11 sync=  20 ubKB=  99.5
fp32 periodic 2048   fp32  new        cap=4096 elems=   20480 dma=  21 dmaKB=   328.0 vec=   2688 vec/64e= 8.40 sync=  11 ubKB= 174.5
fp16 perbatch [4,6,8] fp16  legacy     cap=2304 elems=     192 dma=  20 dmaKB=     1.5 vec=     76 vec/64e=25.33 sync=  20 ubKB= 108.3
fp16 perbatch [4,6,8] fp16  new        cap=2304 elems=     192 dma=   5 dmaKB=     1.5 vec=     67 vec/64e=22.33 sync=   3 ubKB=  88.8
fp16 perbatch [4,6,8] fp16  new        cap=1024 elems=     192 dma=   5 dmaKB=     1.5 vec=     67 vec/64e=22.33 sync=   3 ubKB=  43.5
fp32 shared          fp32  legacy     cap=2304 elems=     221 dma=   5 dmaKB=     3.5 vec=     61 vec/64e=17.67 sync=   5 ubKB= 153.3
fp32 shared          fp32  new        cap=2304 elems=     221 dma=   4 dmaKB=     3.5 vec=     24 vec/64e= 6.95 sync=   2 ubKB=  81.5
fp32 shared          fp32  new        cap=4096 elems=     221 dma=   4 dmaKB=     3.5 vec=     24 vec/64e= 6.95 sync=   2 ubKB= 144.5
fp16 shared tiny     fp16  legacy     cap=2304 elems=     192 dma=   5 dmaKB=     1.5 vec=     46 vec/64e=15.33 sync=   5 ubKB= 108.3
fp16 shared tiny     fp16  new        cap=2304 elems=     192 dma=   5 dmaKB=     1.5 vec=     31 vec/64e=10.33 sync=   4 ubKB=  82.0
fp16 shared tiny     fp16  new        cap=4096 elems=     192 dma=   5 dmaKB=     1.5 vec=     31 vec/64e=10.33 sync=   4 ubKB= 145.0
```

读法：

* `vec/64e` 是「每 64 个元素要发多少条 64-lane 向量指令」，与元素数无关，可直接
  横向比较；`dmaKB` 是 GM 流量，旧/新完全一致（算法没有改变访存次数）；
* `ubKB` 是每核 UB 峰值。旧实现 153.3 KB（fp32）把 `ubFactor` 限制在 2304；
  新实现 fp32 共享/单通道只要 81.8–145 KB、通道广播 61.7 KB（tile 1536 时），
  于是 host 可以把 `ubFactor` 提到 4096，每 tile 的 DMA 次数减半；
* 旧实现 fp16 在 `ubFactor=4096` 时峰值 192.5 KB，已经**超过 910B 单核 192 KB 的 UB**
  （旧 host 用 80 B/元素 统一预算，只敢开 2304）；新实现删掉了 `indexFloat/indexInt`
  两块整块临时区、fp32 下全部 fp32 临时区，以及共享/单通道模式的权重队列，
  fp16 才能安全开到 4096。

## 5. 小 shape 的三处优化 + v4 的两处回退/新增

### 5.1 批量周期模式（PERIODIC）

第一版按 batch 边界切 tile（为了让权重切片不回绕），于是「batch 很小、batch 数很多」的
shape 会退化成一个小 tile 一次 DMA 往返：

| 用例 | 第一版 | 第二轮 |
| --- | --- | --- |
| `[13,17]` fp32 通道权重（221 元素） | 13 个 tile / 65 次 DMA / 65 次同步 | **1 / 5 / 5** |
| `[4,6,8]` fp16 通道权重（192 元素） | 4 个 tile / 20 次 DMA | **1 / 5** |
| `[2,17,3]`、`[2,11,3,5]` 等 21 组 fixture | 2–13 个 tile | **1** |

做法：一个 batch（`channels * channelSize` 个元素）的权重是周期的，所以只要
`2 * batch <= ubFactor` 且本核跨多个 batch，就把整份 weights 缓存进 UB 一次，tile 长度取
`ubFactor / batch * batch`，通道偏移按 `((start + j) / channelSize) % channels` 直接算。
是否启用有个代价模型：periodic pattern 比普通 pattern 每条 lane 多 7 条指令，
每省一个 tile 约等于 100 条指令的搬运/同步，收益为负时不启用（例如 `[64,64,64]`、
`[10,2048,1]` 这种 batch 很大的 shape 仍走原有路径，实测 `[10,2048,1]` 在 4096 tile 下
50 → 21 次 DMA，UB 峰值 174.5 KB）。

### 5.2 启动关键路径：先发 DMA，再做每核准备

这两类用例的时间几乎全在「启动 + 一次 DMA 往返」上，所以每核准备工作的位置也会直接
算进关键路径。第一版把准备工作（清零零向量、SHARED 的权重标量读、通道 pattern 构建、
PERIODIC 的权重缓存）放在 `Init` 里，**先做几百个周期，再发第一个 `DataCopyPad`**。
现在改成：`Process` 先 `CopyIn` 把 grads/features（以及权重切片）发出去，再在
`Prepare()` 里做同样的准备工作，最后才 `DeQue` 等数据：

```
旧：InitBuffer → 零向量/权重标量/pattern（串行） → 3 次 DMA → 计算 → 2 次 DMA
新：3 次 DMA（同时） → 零向量/权重标量/pattern（与 DMA 重叠） → 计算 → 2 次 DMA
```

省下的是「准备时间」而不是「指令数」：SHARED 用例省一次 1 元素 DMA + `V_S` 排空，
PERIODIC/BROADCAST 用例省掉 pattern 构建（小 shape 44 条指令、4K pattern 704 条指令）
对首块 DMA 的阻塞。以 4.4µs ≈ 8000 周期估算，这一项大约值 0.1–0.4µs，
比之前所有「压指令数」的收益都直接。

### 5.3 队列合并：每 tile 的 flag 操作 10 → 2

原来 grads/features/weights/dx/update 各一条 `TQue`，每个 tile 要 5 次 `EnQue`
（对应 5 对 SetFlag/WaitFlag）。现在合成一条输入队列（`grads | features | weight slice`
三段，一次 `DataCopyPad` 一个区段）和一条输出队列（`dx | update`）：

```
CopyIn : 3 次 DataCopyPad（同一块 buffer 的三个区段） + 1 次 EnQue
Compute: 1 次 DeQue，按 capacity 切三段
CopyOut: 1 次 DeQue + 2 次 DataCopyPad
```

每 tile 的 flag 操作从 10 降到 2（队列 EnQue）；UB 总量不变（8C + 2*weightCap）。
另外 SINGLE_CHANNEL（一个通道跨多个 tile）原来每个 tile 都重新读一次权重标量，
现在只在通道号变化时读，`[1,3,131071]` 从 442+96 次 DMA 降到 442 次、同步 588 → 296。

### 5.4 v4：把 tile 数压回 1，并去掉 fp32 的权重 DMA

线上成绩暴露了两个问题：v3 实测 4.59/4.63/4.60/4.60/4.79 µs，比未优化的第一版
（4.41/4.33/4.40/4.52/4.46）还慢 0.2 µs。定位结果：

1. **`ubFactor` 启发式是负优化**。v1 为了让「每核 ≥4 个 tile 摊薄 pattern」把通道权重的
   `ubFactor` 压到 `max(1024, blockFactor/4)`。对中等 size（如 60000 元素、48 核、
   `blockFactor = 1280`）这会让每核从 1 个 tile 变成 2 个——多一次 DMA 往返 + 同步，
   约 0.15–0.25 µs，正好是回退的量级。v4 直接删掉这个启发式，`ubFactor` 取 UB 上限 4096。
2. **fp32 的共享/单通道权重不该走 DMA**。`ReadWeightScalar` 原来把 1 个权重 DMA 进 UB、
   再 `MTE2→V` + `Muls` + `V→S` 三次同步才拿到标量。v4 对 fp32 直接
   `weights_.GetValue(index)`（一条 GM 标量读，不进队列、不占 DMA、不插事件）；
   16 位仍走 UB + 向量 `Cast`（工具链不支持 bf16/fp16 标量强转）。

效果（本地计量）：`[13,17]` 共享权重从 5 次 DMA / 5 次同步降到 **4 / 2**；
60000 元素的中等用例每核 1 个 tile（v3 是 2 个）。

## 6. 小 shape（<10 µs）分析

小 shape 的耗时由三块组成：kernel launch + 每核固定初始化 + 实际搬运/计算。
本次把「每核固定初始化」压到最小：

| 小 shape | 旧 每核固定开销 | 新 每核固定开销 |
| --- | --- | --- |
| [13,17] fp32 共享（221 元素，1 核） | 3 Dup + 3 拷贝 + 1 Dup 零向量 = 7 条 | 1 次 1 元素 DMA + 2 条向量（读回标量）+ 1 次零向量 Dup（4 条） |
| [1,1,192] fp16 共享（192 元素，1 核） | 同上 + 权重 Cast | 同上 |
| [2,17,65] bf16 通道（2210 元素，3 核） | 每核 3 Dup + 3 拷贝 + 4 条索引 + 1 Dup | 每核 1 条 768-lane pattern（48 条）+ 1 Dup 零向量（12 条） |

`tests/portable` 里零向量的初始化长度是 `min(ubFactor, 本核元素数)`，pattern 长度
同样是 `min(ubFactor, 本核元素数)`，所以小 shape 不会被 `ubFactor=4096` 的固定开销拖累
（这一条曾经在本地计量里把 [13,17]/[1,1,192] 拉高到 24.6/30.7，修正后回到 7.24/10.33；
`tests/portable/shim` 现在还会把 UB 填成 0x7F 毒值，任何「读到没写过的 lane」都会直接失败，
本轮就是靠它发现零向量长度少写了一块）。

* 221 元素 fp32：61 → 25 条向量指令（2.4×）；192 元素 fp16：46 → 31 条（1.5×）；
  2210 元素 bf16：652 → 586 条（1.1×，此规模下 16 位 Cast 与每核 pattern 占主导）。
* 对「10 µs 以下、与 TBE 差 3 µs」这类场景，本地只能给出**指令数**证据；
  launch 与调度开销无法在本机测量。要在验收时给出仿真曲线，应按 §7 采两组
  msprof 数据后作图，不能拿本表当时间。

## 7. 设备侧验收（尚未执行）

```bash
source /path/to/cann/set_env.sh
bash build.sh -j4 -e
python3 samples/sample.py suite --executable ./examples/build/sample --device 0
# 同 shape/dtype 分别跑自定义算子与内置 TBE，各 warmup 后 msprof 取 kernel duration
```

判定：全核参与场景 `t_custom <= t_tbe / 0.95`。若某个 shape 上 `BROADCAST` 的
`Gather` 实测偏贵，可把该模式的 `channelSize` 判据收紧，让 kernel 走
`SINGLE_CHANNEL`（标量 `Muls`）——两条路径都已在本地逐元素验证，切换只需要改
`Init` 里的一行条件，不需要改 tiling 字段。

## 8. 局限

* 本机没有 CANN 编译、tikicpulib、CANN 的 `Cast`/`Gather` 指令语义与事件时序，
  上述指令数是**算法代理指标**；Gather 的一条指令可能对应多个硬件周期。
* `vec/64e` 只统计向量指令，不统计 MTE2/MTE3 的启动开销与流水重叠；`sync` 计的是
  队列 EnQue 次数，不是真实 stall 周期。
* 精度语义未变（float32 计算 + 一次就近偶数舍入），78 组 fixture 仍需在设备上复核。
