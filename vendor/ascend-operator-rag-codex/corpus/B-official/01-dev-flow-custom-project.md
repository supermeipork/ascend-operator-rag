# 基于自定义算子工程的算子开发（Ascend C 简介与开发全流程）

- 来源： https://www.hiascend.com/document/detail/zh/canncommercial/80RC2/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0006.html
- 文档版本： CANN 商用版 8.0.RC2（Ascend C 算子开发 / 快速入门）
- 抓取日期： 2026-12-07
- 抓取说明： 该页为 JS 渲染页，正文经昇腾社区文档索引获取，内容与原页一致。

## Ascend C 简介

### 概述

面向算子开发场景的编程语言 Ascend C，原生支持 C 和 C++ 标准规范，最大化匹配用户开发习惯；通过多层接口抽象、自动并行计算、孪生调试等关键技术，极大提高算子开发效率，助力 AI 开发者低成本完成算子开发和模型调优部署。

### 使用须知

**当前 Ascend C 支持的产品型号为：**

- **Atlas 推理系列产品**
- **Atlas 训练系列产品**
- **Atlas A2 训练系列产品/Atlas 800I A2 推理产品**
- **Atlas 200I/500 A2 推理产品**

## 环境准备

进行环境准备前，需要了解如下基本概念：

- 开发环境：指编译开发代码的环境。
- 运行环境：指运行算子、推理程序、训练程序等的环境。运行环境必须带昇腾 AI 处理器。

进行 Ascend C 算子开发之前，需要安装驱动固件和 CANN 软件包，完成开发环境和运行环境的准备，驱动固件的安装步骤可参见《CANN 软件安装指南》的“安装 NPU 驱动固件”章节。

## 基于 Kernel 直调工程的算子开发

本入门教程将引导完成以下任务，体验 Ascend C 算子开发的基本流程：

1. 使用 Ascend C 完成 Add 算子**核函数开发**；
2. 使用 ICPU_RUN_KF CPU 调测宏完成算子核函数 **CPU 侧运行验证**；
3. 使用 <<<>>> 内核调用符完成算子核函数 **NPU 侧运行验证**。

在正式的开发之前，还需要先完成**环境准备**和**算子分析**工作。

### 算子分析

主要分析算子的数学表达式、输入、输出以及计算逻辑的实现，明确需要调用的 Ascend C 接口。

1. 明确算子的数学表达式及计算逻辑。Add 算子的计算逻辑是：Ascend C 提供的矢量计算接口的操作元素都为 LocalTensor，输入数据需要先搬运进 AI Core 的内部存储 Local Memory，然后使用计算接口完成两个输入参数相加，得到最终结果，再搬出到外部存储 Global Memory 上。
2. 明确输入和输出。
3. 确定核函数名称和参数。开发者可以自定义核函数名称，本样例中核函数命名为 add_custom。
4. 确定算子实现所需接口。

通过以上分析，得到 Ascend C Add 算子的设计规格（OpType、输入输出 name/shape/data type/format、核函数名称、使用的主要接口、算子实现文件名称）。

### 核函数开发

完成环境准备和初步的算子分析后，即可开始 Ascend C 核函数的开发。样例代码在 add_custom.cpp 中实现。

本样例中使用多核并行计算，即把数据进行分片，分配到多个核上进行处理。Ascend C 核函数是在一个核上的处理函数，所以只处理部分数据。分配方案是：数据整体长度 TOTAL_LENGTH 为 8 * 2048，平均分配到 8 个核上运行，每个核上处理的数据大小 BLOCK_LENGTH 为 2048。核函数只关注长度为 BLOCK_LENGTH 的数据应该如何处理。

## 基于自定义算子工程的算子开发

本节以一个简单算子为例，带您体验从算子工程创建、代码编写、编译部署到运行验证的开发全流程，此处以输入是动态 shape 的 Add 算子实现为例，为了与内置 Add 算子区分，定义算子类型为 AddCustom。

### 工程创建

CANN 软件包中提供了工程创建工具 msOpGen，开发者可以输入算子原型定义文件生成 Ascend C 算子开发工程。

1. 编写 AddCustom 算子的原型定义 json 文件。假设 AddCustom 算子的原型定义文件命名为 add_custom.json，存储路径为：$HOME/sample。
2. 使用 msOpGen 工具生成 AddCustom 算子的开发工程。
   - **${INSTALL_DIR}** 为 CANN 软件安装后文件存储路径，请根据实际环境进行替换。
   - -i：算子原型定义文件 add_custom.json 所在路径。
   - -c：ai_core-*<soc_version>* 代表算子在 AI Core 上执行，*<soc_version>* 为昇腾 AI 处理器的型号，可通过 **npu-smi info** 命令进行查询，基于同系列的 AI 处理器型号创建的算子工程，其基础功能能力通用。
   - -lan：参数 cpp 代表算子基于 Ascend C 编程框架，使用 C++ 编程语言开发。
3. 命令执行完后，会在 $HOME/sample 目录下生成算子工程目录 AddCustom，工程中包含算子实现的模板文件，编译脚本等。

### 算子核函数实现

在工程存储目录的“AddCustom/op_kernel/add_custom.cpp”文件中实现算子的核函数。算子核函数实现代码的内部调用关系为：核函数 → 算子类的 Init 和 Process；Process 中完成对**流水任务**“搬入、计算、搬出”的调用，开发者可以重点关注三个流水任务的实现。

1. 首先，进行**核函数的定义**，并在核函数中调用算子类的 Init 和 Process 函数。
2. 定义 KernelAdd 算子类，实现其成员及成员函数（Init、Process 以及 CopyIn/Compute/CopyOut 等流水任务）。

### Host 侧算子实现

核函数开发并验证完成后，下一步就是进行 Host 侧的实现，对应“AddCustom/op_host”目录下的 add_custom_tiling.h 文件与 add_custom.cpp 文件。

1. 修改“add_custom_tiling.h”文件，在此文件中进行 Tiling 参数的定义。
2. 修改“add_custom.cpp”文件，进行 Tiling 的实现：修改“TilingFunc”函数，实现 Tiling 上下文的获取，并通过上下文获取输入输出 shape 信息，并根据 shape 信息设置 TilingData、序列化保存 TilingData，并设置 TilingKey。
3. 在“add_custom.cpp”文件中实现 AddCustom 算子的 shape 推导。Add 算子的输出 shape 等于输入 shape，所以直接将输入 shape 赋给输出 shape，当前 msOpGen 工具生成的代码“InferShape”函数无需修改。
4. 修改“add_custom.cpp”文件中的算子原型注册，此函数为入口函数。

### 算子工程编译部署

编译 AddCustom 工程，生成自定义算子安装包，并将其安装到算子库中。

1. 编译自定义算子工程，构建生成自定义算子包。
   1. 修改 CMakePresets.json 中 **ASCEND_CANN_PACKAGE_PATH** 为 CANN 软件包安装路径。
   2. 在工程目录下执行编译脚本完成编译，生成自定义算子包（.run）。
2. 安装/部署自定义算子包到算子库，并进行运行验证。

（注：原页该节后半部分在抓取索引中被截断；编译与部署的完整官方说明另见本语料《算子工程编译与算子包部署》一文。）
