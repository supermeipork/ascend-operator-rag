# Ascend Samples 仓算子样例索引（github.com/Ascend/samples）

- 来源: https://github.com/Ascend/samples
- 抓取日期: 2026-12-07
- 备注: 该仓为 AscendCL 应用样例仓（master 分支，当前提交 fc2aea9）。其 `operator/` 目录在当前 master 仅含占位子目录（op_implementation、op_using，各仅有 .keep 文件）；新版 Ascend C 算子样例已迁移至 cann-samples 仓（路径形如 `samples/operator/ascendc/...`，见昇腾官方文档《msOpProf 典型案例》引用）。本文件收录该仓 README 中的算子相关索引信息。

---

## About Ascend Samples Repository

Ascend Computing Language (AscendCL) provides a collection of C language APIs for users to develop deep neural network apps for object recognition and image classification, ranging from device management, context management, stream management, memory management, to model loading and execution, operator loading and execution, and media data processing. You can call AscendCL APIs through a third-party framework to utilize the compute capability of the Ascend AI Processor, or encapsulate AscendCL into third-party libraries, to provide the runtime and resource management capabilities of the Ascend AI Processor.

This repository provides a wide range of samples developed based on AscendCL APIs. When developing your own samples, feel free to refer to the existing samples in this repository.

## Release Notes

- The current branch sample version adaptation: CANN version >= 5.1.RC2.alpha006.
- Historical versions are provided via tags v0.1.0–v0.7.0 on Gitee, matched to CANN 3.1.0–5.1.RC2 versions (see repo README for the full mapping table).
- Command line access to historical code:

```
# Command line download master code
git clone https://github.com/Ascend/samples.git
# Switch to the historical tag, take v0.1.0 as an example
git checkout v0.1.0
```

## Directory Structure

| directory | description |
| --- | --- |
| common | Sample warehouse public file directory |
| cplusplus | C++ sample directory of samples warehouse |
| python | samples warehouse python sample directory |
| st | Samples warehouse sample test case directory |

仓库根目录还包含：best_practices、docs、growthpath、inference、operator、training 等目录，以及 README_CN.md、README_WHOLE_SAMPLE_CN.md（全量样例说明）、CONTRIBUTING_CN.md / CONTRIBUTING_EN.md。

## Version and Product Support per Sample（算子相关条目）

| Sample Name | Language | Product | Description |
| --- | --- | --- | --- |
| Custom operator sample | c++ | >=5.0.4 | Custom operator operation verification, including Add operator/batchnorm operator/conv2d operator/lstm operator/matmul operator/reshape operator, etc. |
| DVPP interface sample | c++ | >=5.0.4 | Call the relevant interface of dvpp to realize image processing. Includes crop/vdec/venc/jpegd/jpege/resize/batchcrop/cropandpaste and other functions |

（其余条目为分类、检测、NLP、多线程等推理应用样例，详见仓库 README。）

## Sample Deployment

Deploy and run a sample by referring to the corresponding README file.

## Documentation

Obtain related documentation at Ascend Documentation（www.hiascend.com）。

## Contribution

Welcome to contribute to Ascend Samples. For more details, please refer to the Contribution Wiki in the repo (CONTRIBUTING_CN.md / CONTRIBUTING_EN.md).

## License

Apache License 2.0

---

## 附：新版 Ascend C 算子样例位置（据昇腾官方文档）

据昇腾社区官方文档《Typical Cases - Operator Tuning (msOpProf)》（MindStudio 26.0.0 开发文档，https://www.hiascend.com/en-sg/document/detail/en/mindstudio/2600/optools/Operatordevelopmenttools/docs/en/best_practices/typical_cases.md），新版样例仓中 Ascend C 算子样例位于 `samples/operator/ascendc/` 下，例如 Add 算子 Kernel Launch 样例路径为：

```
${git_clone_path}/samples/operator/ascendc/0_introduction/3_add_kernellaunch/AddKernelInvocationNeo
# 构建运行：
bash run.sh -r npu -v <soc_version>   # Operator running on Ascend devices
bash run.sh -r sim -v <soc_version>   # Operator running on the simulator
```

该文档同时说明：样例仓可通过 `git clone https://gitee.com/ascend/samples.git -b v1.9-8.3.RC1` 获取（版本分支示例）。
