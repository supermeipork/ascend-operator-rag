# 基于 TPipe 和 TQue 编程（编程范式）

- 来源： https://www.hiascend.com/doc_center/source/zh/canncommercial/900/programug/Ascendcopdevg/atlas_ascendc_10_00032.html
- 文档版本： CANN 商用版 9.0.0（Ascend C 算子开发指南 / 编程模型 / 编程范式）
- 抓取日期： 2026-12-07

**编程范式描述了算子核函数实现的固定流程，基于编程范式进行编程，可以快速搭建算子实现的代码框架。**

根据抽象硬件架构，AI Core 内部的执行单元异步并行地执行接收到的指令，各执行单元配合，以一种流水线的方式完成完整的算子执行过程。

流水并行示意：从输入数据到输出数据需要经过 3 个阶段任务的处理（T1、T2、T3），多个执行单元并行处理，每个执行单元只会专注于一个任务的处理，会处理所有的数据分片；执行单元完成对某个数据分片的处理后，将其加入到通信队列，下一个执行单元空闲时就会从队列中取出数据继续处理；可以类比为生产流水线中的工人只完成某一项固定工序，完成后就交由下一项工序负责人继续处理。

Ascend C 编程范式正是这样一种流水线式的编程范式，把算子核内的处理程序，分成多个**流水任务**，通过队列（TQue）完成**任务间通信和同步**，并通过统一的**资源管理**模块（TPipe）来统一管理内存、事件等资源。

下文从三种典型的算子类型出发，对这种基于 TPipe 和 TQue 的编程范式进行详细介绍：

- 矢量编程范式
- 矩阵编程范式
- 融合算子编程范式

## 矢量编程范式

矢量编程范式把算子的实现流程分为 3 个基本任务：CopyIn，Compute，CopyOut。

- **CopyIn** 负责搬入操作：将输入数据从 Global Memory 搬运到 Local Memory（VECIN 用于表达矢量计算搬入数据的存放位置），完成搬运后执行入队列操作；
- **Compute** 负责矢量指令计算操作：完成队列出队后，从 Local Memory 获取数据并计算，计算完成后执行入队操作；
- **CopyOut** 负责搬出操作：完成队列出队后，将计算结果从 Local Memory（VECOUT 用于表达矢量计算搬出数据的存放位置）搬运到 Global Memory。

上文中提到的 VECIN/VECOUT 是 TPosition 的概念。Ascend C 管理不同层级的物理内存时，用一种抽象的逻辑位置（TPosition）来表达各级别的存储，代替了片上物理存储的概念，达到隐藏硬件架构的目的。除了 VECIN/VECOUT，矢量编程中还会使用到 VECCALC，一般在定义临时变量时使用此位置。

从编程的角度来讲，具体流程（伪代码）如下：

```cpp
AscendC::TPipe pipe;                                // 创建全局的资源管理
AscendC::TQue<AscendC::TPosition::VecIn, 1> queIn;  // 创建CopyIn阶段的队列
AscendC::TQue<AscendC::TPosition::VecOut, 1> queOut;// 创建CopyOut阶段的队列

// Init 阶段
pipe.InitBuffer(queIn, 2, 1024);                    // 开启DoubleBuffer，将待处理的数据一分为二,实现流水并行
pipe.InitBuffer(queOut, 2, 1024);

for-loop {
    // CopyIn 阶段
    {
        auto tensor = queIn.AllocTensor<half>();    // 从Que上申请资源, 长度1024
        AscendC::DataCopy(tensor, gm, 1024);        // 搬运数据从GM到VECIN
        queIn.EnQue(tensor);
    }
    // Compute阶段
    {
        auto tensor = queIn.DeQue<half>();
        auto tensorOut = queOut.AllocTensor<half>();
        AscendC::Abs(tensorOut, tensor, 1024);      // 计算
        queIn.FreeTensor(tensor);
        queOut.EnQue(tensorOut);
    }
    // CopyOut 阶段
    {
        auto tensor = queOut.DeQue<half>();
        AscendC::DataCopy(gmOut, tensor, 1024);     // 搬运数据从VECOUT到GM
        queOut.FreeTensor(tensor);                  // 释放资源
    }
}
```

任务间数据传递使用到的内存、事件等资源统一由管理模块 Pipe 进行管理。TPipe 通过 InitBuffer 接口对外提供队列内存初始化功能，开发者可以通过该接口为指定的队列分配内存。

队列内存初始化完成后，需要使用内存时，通过调用 AllocTensor 来为 LocalTensor 分配内存，当创建的 LocalTensor 完成相关计算无需再使用时，再调用 FreeTensor 来回收 LocalTensor 的内存。

编程过程中使用到的临时变量内存同样通过 Pipe 进行管理。临时变量可以使用 TBuf 数据结构来申请指定 TPosition 上的存储空间。使用 TBuf 申请的内存空间只能参与计算，无法执行队列的入队出队操作。

按照上述编程范式进行编程即可实现单核上数据的并行处理。需要处理的数据被切分成 n 片，每个并行任务需要依次完成 n 个数据切片的处理。任务间的箭头表达数据间的依赖关系，比如 CopyIn 处理完第一个数据切片之后，Compute 才能对该切片进行处理。对于同一片数据，CopyIn、Compute、CopyOut 之间的处理具有依赖关系，需要串行处理；不同的数据切片，同一时间点，可以有多个任务在并行处理，由此达到任务并行、提升性能的目的。

## 矩阵编程范式

和矢量编程范式一样，同样也使用逻辑位置（TPosition）来表达数据流，Cube 编程范式中主要使用的逻辑位置定义如下：

- A1：代表设备上用于矩阵计算的逻辑内存，用于存放左矩阵，物理存储对应 AI Core 的 L1 Buffer。
- B1：代表设备上用于矩阵计算的逻辑内存，用于存放右矩阵，物理存储对应 AI Core 的 L1 Buffer。
- C1：代表设备上用于矩阵计算的逻辑内存，用于存放 Bias（偏置）数据，物理存储对应 AI Core 的 L1 Buffer 或 Unified Buffer。
- A2：代表设备上用于矩阵计算的逻辑内存，用于存放小块左矩阵（如经过分割、适配 L0A Buffer 容量的分块），物理存储对应 AI Core 的 L0A Buffer。
- B2：代表设备上用于矩阵计算的逻辑内存，用于存放小块右矩阵（如经过分割、适配 L0B Buffer 容量的分块），物理存储对应 AI Core 的 L0B Buffer。
- C2：代表设备上用于矩阵计算的逻辑内存，用于存放小块 Bias（偏置）数据（如经过分割、适配 BT Buffer 容量的分块），物理存储对应 AI Core 的 BT Buffer 或 L0C Buffer。
- CO1：代表设备上用于矩阵计算的逻辑内存，用于存放小块矩阵计算结果（如经过分割的矩阵计算结果分块），物理存储对应 AI Core 的 L0C Buffer。
- CO2：代表设备上用于矩阵计算的逻辑内存，用于存放矩阵计算结果（如原始矩阵的最终计算结果），物理存储对应 Global Memory 或 AI Core 的 Unified Buffer。
- VECIN：代表设备上用于矢量计算的逻辑内存，用于存放矢量计算的输入数据，物理存储对应 AI Core 的 Unified Buffer。
- VECCALC：代表设备上用于矢量计算的逻辑内存，用于存放临时变量，物理存储对应 AI Core 的 Unified Buffer。
- VECOUT：代表设备上用于矢量计算的逻辑内存，用于存放矢量计算的输出数据，物理存储对应 AI Core 的 Unified Buffer。

Cube 计算流程同样也可以理解为 CopyIn、Compute、CopyOut 这几个阶段，因为流程相对复杂，Matmul 高阶 API 提供对此的高阶封装，简化了编程范式。CopyIn 阶段对应 SetTensorA、SetTensorB、SetBias 接口；Compute 阶段对应 Iterate 接口；CopyOut 阶段对应 GetTensorC 接口。具体流程示例如下：

```cpp
// 创建Matmul对象 创建对象时需要传入A、B、C、Bias的参数类型信息， 类型信息通过MatmulType来定义，包括：内存逻辑位置、数据格式、数据类型。
typedef MatmulType<TPosition::GM, CubeFormat::ND, half> aType;
typedef MatmulType<TPosition::GM, CubeFormat::ND, half> bType;
typedef MatmulType<TPosition::GM, CubeFormat::ND, float> cType;
typedef MatmulType<TPosition::GM, CubeFormat::ND, float> biasType;
Matmul<aType, bType, cType, biasType> mm;

REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling); // 初始化

// CopyIn阶段：完成从GM到LocalMemory的搬运
mm.SetTensorA(gm_a);    // 设置左矩阵A
mm.SetTensorB(gm_b);    // 设置右矩阵B
mm.SetBias(gm_bias);    // 设置Bias

// Compute阶段：完成矩阵乘计算
while (mm.Iterate()) {
    // CopyOut阶段：完成从LocalMemory到GM的搬运
    mm.GetTensorC(gm_c);
}

// 结束矩阵乘操作
mm.End();
```

## 融合算子编程范式

支持 Vector 与 Cube 混合计算的算子称之为融合算子。Ascend C 提供**融合算子的编程范式**，方便开发者基于该范式表达融合算子的数据流，快速实现自己的融合算子。

**融合算子数据流**指融合算子的输入输出在各存储位置间的流向。以一个典型的 Cube 和 Vector 融合算子为例，逻辑位置间的数据流向如下（为了简化描述，没有列出 bias）：

- Cube 的输出可以作为 Vector 的输入：CO2->VECIN
- Vector 的输出可以作为 Cube 的输入：VECOUT->A1->A2、VECOUT->B1->B2

基于 Matmul 高阶 API 的融合算子编程范式：

1. 初始化一个 MatMul 对象，将输入数据从 Global Memory 搬运到 Cube 核上。
2. 进行 MatMul 内部的计算。
3. 将 MatMul 的计算结果搬运到 Vector 核上。
4. 进行 Vector 矢量计算。
5. 将输出结果搬运到 Global Memory 上。

整个过程的示例代码如下（伪代码）：

```cpp
template<typename aType, typename bType, typename cType, typename biasType>
__aicore__ inline void MatmulLeakyKernel<aType, bType, cType, biasType>::Process()
{
    // 步骤1：初始化一个MatMul对象，将输入数据从Global Memory搬运到Cube核上。
    uint32_t computeRound = 0;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), matmulObj);
    matmulObj.Init(&tiling);
    matmulObj.SetTensorA(aGlobal);
    matmulObj.SetTensorB(bGlobal);
    matmulObj.SetBias(biasGlobal);
    while (matmulObj.template Iterate<true>()) { // 步骤2：进行MatMul内部的计算。
        // 步骤3：将MatMul的计算结果搬运到Vector核上。
        reluOutLocal = reluOutQueue_.AllocTensor<cType>();
        matmulObj.template GetTensorC<true>(reluOutLocal, false, true);
        // 步骤4：进行Vector矢量计算。
        AscendC::LeakyRelu(reluOutLocal, reluOutLocal, (cType)alpha, tiling.baseM * tiling.baseN);
        reluOutQueue_.EnQue(reluOutLocal);
        // 步骤5：将输出结果搬运到Global Memory上
        reluOutQueue_.DeQue<cType>();
        ...
        AscendC::DataCopy(cGlobal[startOffset], reluOutLocal, copyParam);
        reluOutQueue_.FreeTensor(reluOutLocal);
        computeRound++;
    }
    matmulObj.End();
}
```
