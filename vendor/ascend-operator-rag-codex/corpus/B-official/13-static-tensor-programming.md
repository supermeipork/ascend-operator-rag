# 静态 Tensor 编程（LocalTensor 手工内存/同步管理）

- 来源： https://www.hiascend.com/doc_center/source/zh/canncommercial/900/programug/Ascendcopdevg/atlas_ascendc_10_00019.html
- 文档版本： CANN 商用版 9.0.0（Ascend C 算子开发指南 / 编程模型）
- 抓取日期： 2026-12-07

在基于 Pipe 进行算子开发的方式中，由 Pipe（TPipe 类）统一管理 Device 端内存等资源，开发者无需感知内存管理、DoubleBuffer 流水、同步等处理，只需要按照计算流编写算子即可，但由此也带来了一些运行时开销（如 TPipe 创建、InitBuffer 等）。

基于以上原因，Ascend C 提供了静态 Tensor 编程方式，相比基于 Pipe 的编程方式，这种方式避免了 TPipe 内存管理初始化过程（约数百纳秒），从而减少了运行时开销，更有助于开发者实现极致性能。通过直接构造指定地址和存储位置的 LocalTensor，并将其传递给计算、搬运等 API 进行编程，提供了更高的灵活性。然而，这种编程方式也带来了更高的开发复杂性，需要开发者自行管理 DoubleBuffer 和同步流水，并且只能使用 Ascend C 的基础 API，而非全部功能。

## 编程范式

- AI Core 包括多种内存单元，比如用于矢量计算的 Unified Buffer 和用于矩阵计算的 L1 Buffer、L0A Buffer、L0B Buffer、L0C Buffer 等内存资源。开发者完全自主管理 AI Core 上的所有内存资源，创建 Tensor 分配地址时管理内存大小、内存复用关系并确保分配的地址有效性。
- AI Core 包括多种指令流水类型，比如 Vector/Cube/Scalar 计算流水，MTE1、MTE2、MTE3 搬运流水等，每条流水并行执行，它们之间的依赖关系通过同步事件来协调。开发者调用 Ascend C 提供的搬运或者计算类 API 编写算子并根据数据依赖关系插入对应的同步事件，以达成最优性能。

## 内存管理

静态 Tensor 编程方式下，开发者可以使用两种方式创建 Tensor：

- 通过 LocalMemAllocator 指定硬件位置进行 Tensor 分配。LocalMemAllocator 是一种线性内存分配器，开发者可以调用 Alloc 方法进行内存分配，地址分配从 0 开始，根据调用次序依次向后进行线性分配，LocalMemAllocator 只是一个简单的线性分配器，并不提供内存释放以及其它内存管理的能力。在不关注 Bank 冲突场景或者算子初始功能开发时，可以使用 LocalMemAllocator 简化算子编写，在后续性能优化时切换到使用 LocalTensor 进行地址分配的方式。
- 通过 LocalTensor 构造函数创建 Tensor，极致性能场景推荐使用此方式。开发者可以使用 LocalTensor 构造函数直接指定内存地址，实现内存的完全自主管理（本质上无需申请和释放内存）。使用时，需根据需求合理指定地址（不超过物理存储上限），并在保证功能正确的前提下进行内存复用。如果需要通过规避 Bank 冲突或者复用内存来获得极致性能时，推荐使用该方式。

```cpp
// 方式1：使用LocalMemAllocator进行内存分配
AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
AscendC::LocalTensor<float> xLocalPing = ubAllocator.Alloc<float, TILE_LENGTH>();
AscendC::LocalTensor<float> yLocalPing = ubAllocator.Alloc<float, TILE_LENGTH>();
AscendC::LocalTensor<float> zLocalPing = ubAllocator.Alloc<float, TILE_LENGTH>();

// 方式2：直接使用LocalTensor构造函数构造Tensor
AscendC::LocalTensor<float> xLocalPing(AscendC::TPosition::VECCALC, xAddrPing, TILE_LENGTH);
AscendC::LocalTensor<float> yLocalPing(AscendC::TPosition::VECCALC, yAddrPing, TILE_LENGTH);
AscendC::LocalTensor<float> zLocalPing(AscendC::TPosition::VECCALC, zAddrPing, TILE_LENGTH);
```

## 同步管理

根据硬件架构，AI Core 内部异步并行计算存在多条流水（包括矢量计算、矩阵计算、数据搬入、数据搬出等），多条流水之间存在数据依赖时，需要插入对应的同步事件。静态 Tensor 编程方式下，开发者使用 SetFlag/WaitFlag(ISASI) 和 PipeBarrier(ISASI) 手动插入同步，事件的类型和事件 ID 由开发者自行管理，但需要注意事件 ID 不能使用 6 和 7（可能与内部使用的事件 ID 出现冲突，进而出现未定义行为）。另外由于需要使用 SetFlag/WaitFlag/PipeBarrier 底层同步接口（属于 ISASI 硬件体系结构相关的接口），无法保证跨硬件版本兼容。

在同步依赖中，根据数据依赖和指令执行关系，存在两种依赖关系，即正向同步（循环内依赖）与反向同步（循环间依赖）：

- 正向同步：在本次数据搬入和计算之间，插入 MTE2_V（矢量计算流水等待 MTE2 搬运流水）同步事件，确保数据搬入之后再进行计算；在本次数据计算和搬出之间，插入 V_MTE3（MTE3 搬运流水等待矢量计算流水）同步事件，确保数据计算完成后再进行搬出。
- 反向同步：在上一次的数据计算和本次数据搬入之间，插入 V_MTE2（MTE2 搬运流水等待矢量计算流水）同步事件，确保上一次的数据计算完成后，本次的数据再进行搬入，防止本次的数据会覆盖掉上一次未计算完成的数据；在上一次的数据搬出和本次数据计算之间，插入 MTE3_V（矢量计算流水等待 MTE3 搬运流水）同步事件，确保上一次的数据搬出后，再进行本次数据的计算，防止本次的数据会覆盖掉上一次未搬出的数据。

上述的同步逻辑在使用 Pipe 编程框架时，框架会使用 EnQue/DeQue/AllocTensor/FreeTensor 进行封装。

```cpp
AscendC::LocalTensor<float> xLocal(AscendC::TPosition::VECCALC, xAddr, TILE_LENGTH);
AscendC::LocalTensor<float> yLocal(AscendC::TPosition::VECCALC, yAddr, TILE_LENGTH);
AscendC::LocalTensor<float> zLocal(AscendC::TPosition::VECCALC, zAddr, TILE_LENGTH);
for (int i = 0; i < loopCount; i++) {
    // dependency of PIPE_V & PIPE_MTE2 caused by xLocal/yLocal between 2 sequential loops
    if (i != 0) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }
    AscendC::DataCopy(xLocal, xGm[i * TILE_LENGTH], TILE_LENGTH);
    AscendC::DataCopy(yLocal, yGm[i * TILE_LENGTH], TILE_LENGTH);
    // dependency of PIPE_MTE2 & PIPE_V caused by xLocal/yLocal in one single loop
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    if (i != 0) {
        // dependency of PIPE_MTE3 & PIPE_V caused by zLocal between 2 sequential loops
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
    AscendC::Add(zLocal, xLocal, yLocal, TILE_LENGTH);
    if (i != (loopCount - 1)) {
        // dependency of PIPE_V & PIPE_MTE2 caused by xLocal/yLocal between 2 sequential loops
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }
    // dependency of PIPE_V & PIPE_MTE3 caused by zLocal in one single loop
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopy(zGm[i * TILE_LENGTH], zLocal, TILE_LENGTH);
    if (i != (loopCount - 1)) {
        // dependency of PIPE_MTE3 & PIPE_V caused by zLocal between 2 sequential loops
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
}
```

## 流水优化（手动 Double Buffer）

在基于 TPipe 的编程范式中，开发者只需要在 InitBuffer 时指定 buffer 数量为 2，即可自动开启 Double Buffer。但是静态 Tensor 编程方式下，开发者需要手动开启 Double Buffer。多数情况下，采用 DoubleBuffer 能有效提升 Vector 的时间利用率，缩减算子执行时间。

```cpp
// ping
AscendC::LocalTensor<float> xLocalPing(AscendC::TPosition::VECCALC, xAddrPing, TILE_LENGTH);
AscendC::LocalTensor<float> yLocalPing(AscendC::TPosition::VECCALC, yAddrPing, TILE_LENGTH);
AscendC::LocalTensor<float> zLocalPing(AscendC::TPosition::VECCALC, zAddrPing, TILE_LENGTH);
// pong
AscendC::LocalTensor<float> xLocalPong(AscendC::TPosition::VECCALC, xAddrPong, TILE_LENGTH);
AscendC::LocalTensor<float> yLocalPong(AscendC::TPosition::VECCALC, yAddrPong, TILE_LENGTH);
AscendC::LocalTensor<float> zLocalPong(AscendC::TPosition::VECCALC, zAddrPong, TILE_LENGTH);

// double buffer
AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
for (int i = 0; i < loopCount; i++) {
    int32_t eventID = (i % 2 == 0 ? EVENT_ID0 : EVENT_ID1);
    AscendC::LocalTensor<float> &xLocal = (i % 2 == 0 ? xLocalPing : xLocalPong);
    AscendC::LocalTensor<float> &yLocal = (i % 2 == 0 ? yLocalPing : yLocalPong);
    AscendC::LocalTensor<float> &zLocal = (i % 2 == 0 ? zLocalPing : zLocalPong);
    // dependency of PIPE_MTE3 & PIPE_MTE2 caused by xLocal/yLocal between 2 sequential loops
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventID);
    AscendC::DataCopy(xLocal, xGm[i * TILE_LENGTH], TILE_LENGTH);
    AscendC::DataCopy(yLocal, yGm[i * TILE_LENGTH], TILE_LENGTH);
    // dependency of PIPE_MTE2 & PIPE_V caused by xLocal/yLocal in one single loop
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventID);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventID);
    AscendC::Add(zLocal, xLocal, yLocal, TILE_LENGTH);
    // dependency of PIPE_V & PIPE_MTE3 caused by zLocal in one single loop
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventID);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventID);
    AscendC::DataCopy(zGm[i * TILE_LENGTH], zLocal, TILE_LENGTH);
    // dependency of PIPE_MTE3 & PIPE_MTE2 caused by zLocal between 2 sequential loops
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventID);
}
AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
```

## 使用约束和限制

静态 Tensor 编程方式需要遵循以下约束和限制：

- 开发者不能使用 TPipe/TQue/TQueBind/TBufPool 等框架接口，和上述框架接口混用可能会出现未定义行为。
- 只能使用部分 API。具体支持的 API 列表见支持的 API 范围。因为不在列表范围内的 API 内部依赖 TPipe 分配事件 ID，可能会和开发者定义的事件 ID 产生冲突。
- 同步事件需要由开发者使用 SetFlag/WaitFlag(ISASI) 和 PipeBarrier(ISASI) 手动插入，事件的类型和事件 ID 由开发者自行管理，但需要注意事件 ID 不能使用 6 和 7（可能与内部使用的事件 ID 出现冲突，进而出现未定义行为）。
- 由于需要使用 SetFlag/WaitFlag/PipeBarrier 底层同步接口（属于 ISASI 硬件体系结构相关的接口），无法保证算子跨硬件版本兼容。
- Kernel 入口处需要开发者手动调用 InitSocState 接口用来初始化全局状态寄存器。因为全局状态寄存器处于不确定状态，如果不调用该接口，可能导致算子执行过程中出现未定义行为。在 TPipe 框架编程中，初始化过程由 TPipe 完成，无需开发者关注。

## 支持的 API 范围

**表1 针对 Atlas 推理系列产品 AI Core，支持的 API 范围**

| 接口分类 | 接口名称 |
| --- | --- |
| 基础API > 标量计算 | ScalarGetCountOfValue、ScalarCountLeadingZero、ScalarCast、CountBitsCntSameAsSignBit、ScalarGetSFFValue |
| 基础API > 矢量计算 > 基础算术 | Exp、Ln、Abs、Reciprocal、Sqrt、Rsqrt、Relu、VectorPadding、Add、Sub、Mul、Div、Max、Min、BilinearInterpolation、Adds、Muls、Maxs、Mins、LeakyRelu |
| 基础API > 矢量计算 > 逻辑计算 | Not、And、Or |
| 基础API > 矢量计算 > 复合计算 | Axpy、CastDeq、AddRelu、AddReluCast、AddDeqRelu、SubRelu、SubReluCast、MulAddDst、MulCast、FusedMulAdd、FusedMulAddRelu |
| 基础API > 矢量计算 > 比较与选择 | Compare、Compare（结果存入寄存器）、CompareScalar、GetCmpMask、SetCmpMask、Select、GatherMask |
| 基础API > 矢量计算 > 类型转换 | Cast |
| 基础API > 矢量计算 > 归约计算 | WholeReduceMax、WholeReduceMin、WholeReduceSum、BlockReduceMax、BlockReduceMin、BlockReduceSum、PairReduceSum、RepeatReduceSum、GetReduceMaxMinCount |
| 基础API > 矢量计算 > 数据转换 | Transpose、TransDataTo5HD |
| 基础API > 矢量计算 > 数据填充 | Duplicate |
| 基础API > 矢量计算 > 排序组合 | ProposalConcat、ProposalExtract、RpSort16、MrgSort4、GetMrgSortResult |
| 基础API > 矢量计算 > 离散与聚合 | Gather、Scatter |
| 基础API > 矢量计算 > 掩码操作 | SetMaskCount、SetMaskNorm、SetVectorMask、ResetMask |
| 基础API > 矢量计算 > 量化设置 | SetDeqScale |
| 基础API > 数据搬运 > DataCopy | 基础数据搬运 |
| 基础API > 同步控制 > 核内同步 | SetFlag/WaitFlag、PipeBarrier |
| 基础API > 缓存控制 | DataCachePreload、DataCacheCleanAndInvalid、ICachePreLoad |
| 基础API > 系统变量访问 | GetBlockNum、GetBlockIdx、GetDataBlockSizeInBytes、GetArchVersion、GetTaskRatio、InitSocState、GetProgramCounter、CheckLocalMemoryIA |
| 基础API > 原子操作 | SetAtomicAdd、SetAtomicNone |
| 基础API > 矩阵计算 | InitConstValue、LoadData、SetAippFunctions、LoadImageToLocal、LoadUnzipIndex、LoadDataUnzip、SetLoadDataBoundary、SetLoadDataPaddingValue、Mmad |

**表2 针对 Atlas A2 训练系列产品 / Atlas A2 推理系列产品，支持的 API 范围**

| 接口分类 | 接口名称 | 备注 |
| --- | --- | --- |
| 基础API > 标量计算 | ScalarGetCountOfValue、ScalarCountLeadingZero、ScalarCast、CountBitsCntSameAsSignBit、ScalarGetSFFValue、ToBfloat16、ToFloat | - |
| 基础API > 矢量计算 > 基础算术 | Exp、Ln、Abs、Reciprocal、Sqrt、Rsqrt、Relu、Add、Sub、Mul、Div、Max、Min、BilinearInterpolation、Adds、Muls、Maxs、Mins、LeakyRelu | - |
| 基础API > 矢量计算 > 逻辑计算 | Not、And、Or、ShiftLeft、ShiftRight | - |
| 基础API > 矢量计算 > 复合计算 | Axpy、CastDeq、AddRelu、AddReluCast、AddDeqRelu、SubRelu、SubReluCast、MulAddDst、MulCast、FusedMulAdd、FusedMulAddRelu | - |
| 基础API > 矢量计算 > 比较与选择 | Compare、Compare（结果存入寄存器）、CompareScalar、GetCmpMask、SetCmpMask、Select、GatherMask | - |
| 基础API > 矢量计算 > 类型转换 | Cast | - |
| 基础API > 矢量计算 > 归约计算 | WholeReduceMax、WholeReduceMin、WholeReduceSum、BlockReduceMax、BlockReduceMin、BlockReduceSum、PairReduceSum、RepeatReduceSum、GetAccVal、GetReduceMaxMinCount | - |
| 基础API > 矢量计算 > 数据转换 | Transpose、TransDataTo5HD | - |
| 基础API > 矢量计算 > 数据填充 | Duplicate、Brcb | - |
| 基础API > 矢量计算 > 排序组合 | Sort32、MrgSort、GetMrgSortResult | - |
| 基础API > 矢量计算 > 离散与聚合 | Gather、Gatherb | - |
| 基础API > 矢量计算 > 掩码操作 | SetMaskCount、SetMaskNorm、SetVectorMask、ResetMask | - |
| 基础API > 矢量计算 > 量化设置 | SetDeqScale | - |
| 基础API > 数据搬运 > DataCopy | 基础数据搬运 | 不支持 VECIN/VECCALC/VECOUT -> TSCM 通路的数据搬运。 |
| | 增强数据搬运 | 不支持 VECIN/VECCALC/VECOUT -> TSCM 通路的数据搬运。 |
| | 切片数据搬运 | - |
| | 随路转换 ND2NZ 搬运 / 随路转换 NZ2ND 搬运 / 随路量化激活搬运 | 不支持 VECIN/VECCALC/VECOUT -> TSCM 通路的数据搬运。 |
| 基础API > 数据搬运 | Copy、DataCopyPad、SetPadValue | - |
| 基础API > 同步控制 > 核内同步 | SetFlag/WaitFlag、PipeBarrier、DataSyncBarrier | - |
| 基础API > 同步控制 > 核间同步 | CrossCoreSetFlag、CrossCoreWaitFlag | - |
| 基础API > 缓存控制 | DataCachePreload、DataCacheCleanAndInvalid、ICachePreLoad、GetICachePreloadStatus | - |
| 基础API > 系统变量访问 | GetBlockNum、GetBlockIdx、GetDataBlockSizeInBytes、GetArchVersion、GetTaskRatio、InitSocState、GetProgramCounter、GetSubBlockNum、GetSubBlockIdx、GetSystemCycle、CheckLocalMemoryIA | - |
| 基础API > 原子操作 | SetAtomicAdd、SetAtomicType、SetAtomicNone、SetAtomicMax、SetAtomicMin、SetStoreAtomicConfig、GetStoreAtomicConfig | - |
| 基础API > 矩阵计算 | Mmad、MmadWithSparse、SetHF32Mode、SetHF32TransMode、SetMMLayoutTransform、SetFixPipeConfig、SetFixpipeNz2ndFlag、SetFixpipePreQuantFlag、InitConstValue、LoadData、LoadDataWithTranspose、SetAippFunctions、LoadImageToLocal、LoadDataWithSparse、SetFmatrix、SetLoadDataBoundary、SetLoadDataRepeat、SetLoadDataPaddingValue、Fixpipe | - |
| Utils API > C++标准库 > 算法 | max、min、index_sequence | - |
| Utils API > C++标准库 > 容器函数 | tuple、get、make_tuple | - |
| Utils API > C++标准库 > 类型特性 | is_convertible、is_base_of、is_same、enable_if、conditional | - |

**表3 针对 Atlas A3 训练系列产品 / Atlas A3 推理系列产品，支持的 API 范围**：与表2（Atlas A2）基本一致，差异包括：数据搬运分类下“增强数据搬运、切片数据搬运、随路转换/量化激活搬运、Copy/DataCopyPad/SetPadValue”独立成行（DataCopy 基础数据搬运同样不支持 VECIN/VECCALC/VECOUT -> TSCM 通路）；其余矢量计算、同步控制、缓存控制、系统变量访问、原子操作、矩阵计算的接口清单与 A2 相同。

**表4 针对 Atlas 350 加速卡，支持的 API 范围**：在 A2/A3 基础上扩展，差异包括：标量计算增加 GetBitCount、CountLeadingZero、Cast（float 转 half/int32_t、float 转 bfloat16_t、多类型转 float）、Nop、GetUintDivMagicAndShift、WriteGmByPassDCache、ReadGmByPassDCache；基础算术增加 Neg、Prelu、Mull 及“灵活标量位置”的 Adds/Muls/Maxs/Mins，并增加 Subs、Divs；逻辑计算增加 Ands、Ors 及 Tensor 位移；复合计算增加 MulAddRelu、AbsSub、FusedExpSub、MulsCast（无 CastDeq）；比较与选择增加 Compares；类型转换以 Truncate 列示；归约计算增加 ReduceMax、ReduceMin；数据填充增加 CreateVecIndex；离散与聚合增加 Scatter；核间同步增加 SyncAll；原子操作增加 AtomicAdd、AtomicMin、AtomicMax、AtomicCas、AtomicExch、DisableDmaAtomic；矩阵计算增加 Fill；系统变量访问增加 GetSpr、ClearSpr、SetCtrlSpr、GetCtrlSpr、ResetCtrlSpr。DataCopyPad 在该产品上不支持 VECIN/VECCALC/VECOUT -> TSCM 通路的数据搬运。
