# cann-samples 入门样例：Vector Add（TQue / TPipe 向量加法）

来源 URL: https://github.com/hicann/cann-samples/tree/master/Samples/0_Introduction/vector_add
抓取日期：2026-12-07
来源类型：GitHub 官方仓库（hicann/cann-samples）

## 描述

本样例展示了如何在昇腾 AI 处理器的 VectorCore 硬件单元上使用 AscendC 编程语言实现向量加法操作。

## 关键特性

- **流水并行**：具备 DoubleBuffer 能力，开启流水并行。
- **参数可配**：支持自定义向量长度进行测试。
- **精度对比**：提供标准的 CPU 实现作为精度基准。

## 支持架构

NPU ARCH：`dav-2201`、`dav-3510`。

## 环境要求

CANN 版本：需使用 CANN 9.1.0 weekly（20260708）及以上版本。本样例使用了 `aclprofTensor` 等性能分析元信息上报 API。

## 参数说明

- `totalLength`：向量长度。
- 算子 Kernel 支持 Dtype 模板参数，目前支持 FLOAT32。

## 编译运行

1. 编译样例：从项目根目录启动构建（参考项目 README.md），指定 vector_add 的编译命令：

   ```bash
   cmake --build build --target vector_add
   ```

2. 运行样例：切换到可执行文件所在目录 `build/Samples/0_Introduction/vector_add/`，直接执行：

   ```bash
   cd ./build/Samples/0_Introduction/vector_add/
   ./vector_add
   ```

   成功时打印 `Vector add completed successfully!`；如果存在精度问题，则会打印错误数据，并显示 `Vector add failed!`。

## References

- torch_library_report_tensor（GitCode）：性能分析元信息上报参考样例。
