# 通用约束：TPosition 与物理内存映射、各存储单元对齐要求

- 来源： https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/80RC3alpha003/apiref/opdevgapi/atlasascendc_api_07_0006.html
- 文档版本： CANN 社区版 8.0.RC3.alpha003（Ascend C 算子开发接口 / 通用约束）
- 抓取日期： 2026-12-07

Ascend C 管理不同层级的物理内存时，用一种抽象的逻辑位置（TPosition）来表达各级别的存储，代替了片上物理存储的概念，达到隐藏硬件架构的目的。TPosition 类型包括：VECIN、VECOUT、VECCALC、A1、A2、B1、B2、CO1、CO2，具体介绍请参考 TPosition。TPosition 与物理内存的映射关系如表1所示。

**表1 TPosition 与物理内存映射关系**

| TPosition | 物理内存 |
| --- | --- |
| GM | Global Memory |
| VECIN | Unified Buffer |
| VECCALC | Unified Buffer |
| VECOUT | Unified Buffer |
| A1 | L1 Buffer |
| A2 | L0A Buffer |
| B1 | L1 Buffer |
| B2 | L0B Buffer |
| C1 | Atlas 训练系列产品，Unified Buffer。Atlas 推理系列产品 AI Core，Unified Buffer。Atlas A2 训练系列产品/Atlas 800I A2 推理产品，L1 Buffer。 |
| C2 | Atlas 训练系列产品，L0C Buffer。Atlas 推理系列产品 AI Core，L0C Buffer。Atlas A2 训练系列产品/Atlas 800I A2 推理产品，BT Buffer。 |
| CO1 | L0C Buffer |
| CO2 | Atlas 训练系列产品，Unified Buffer。Atlas 推理系列产品 AI Core，Unified Buffer。Atlas A2 训练系列产品/Atlas 800I A2 推理产品，Global Memory。 |
| TSCM | L1 Buffer |
| SPM | Atlas 训练系列产品，L1 Buffer。Atlas 推理系列产品 AI Core，L1 Buffer。Atlas A2 训练系列产品/Atlas 800I A2 推理产品，Global Memory。 |
| C2PIPE2GM | Atlas A2 训练系列产品/Atlas A2 推理产品，Fixpipe Buffer。 |

Ascend C 内存管理模块在进行内存分配时会对起始地址进行对齐。各类存储单元的对齐要求如表2所示。

使用 Ascend C 数据计算和数据搬运接口时，目的操作数和源操作数地址偏移对齐要求和表2保持一致，如果 Ascend C 指令接口中已说明操作数起始地址对齐要求，则以具体指令中的说明为准。

**表2 不同存储单元的对齐要求**

| 存储单元 | 对齐要求 |
| --- | --- |
| Unified Buffer | Atlas 训练系列产品，要求 32Byte 对齐。Atlas 推理系列产品 AI Core，要求 32Byte 对齐。Atlas A2 训练系列产品/Atlas 800I A2 推理产品，要求 32Byte 对齐。 |
| L1 Buffer | 512Byte 对齐。 |
| L1OUT Buffer | half 类型数据要求 512Byte 对齐；float/int32_t/uint32_t 类型数据要求 1024Byte 对齐。 |
| Global Memory | 暂无对齐要求。 |
