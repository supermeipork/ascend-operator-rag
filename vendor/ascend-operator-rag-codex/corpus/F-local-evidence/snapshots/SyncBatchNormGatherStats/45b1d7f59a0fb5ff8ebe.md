# SyncBatchNormGatherStats README.md

原始位置 `影分身/赛题/10_SyncBatchNormGatherStats/10_SyncBatchNormGatherStar_Blank(1)/1_10_SyncBatchNormGatherStar_Blank/2_V_GPT/README.md`

证据编号 `local-45b1d7f59a0fb5ff8ebe`

## 原始内容

# SyncBatchNormGatherStats · V_GPT

基于同目录下的 `执行反馈_v5/code`。截图中可见的 5 点全部 Pass，总状态为 Wrong Answer。下载工程提供了第一个公开样例的生成器和参考计算，未提供失败点的输入或输出明细。

## 网页提交

若网页当前仍为 v5，整文件替换以下三项，三份配套使用。

1. `op_host/sync_batch_norm_gather_stats_tiling.cpp`
2. `op_kernel/sync_batch_norm_gather_stats_tiling_data.h`
3. `op_kernel/sync_batch_norm_gather_stats.h`

其余算子源文件与下载的 v5 相同。tiling 现在下发 momentum 和 1−momentum 的舍入余量。kernel 在更新运行方差时补偿乘法和加法误差，再落到 fp16 格点。int64 样本数修复了高 32 位为零、低 32 位符号位为一时的误读。核间输出边界统一到 16 个元素。

## 本地复验

在本目录执行，需要 C++17 编译器、Python 3、NumPy 和 ml_dtypes。

```sh
python3 tools/extract_tiling_plan.py
PYTHONDONTWRITEBYTECODE=1 python3 tests/portable/run.py
```

用相同的 344 例回放 v5，运行方差出现 25 个 fp16 格点差异，其中按原脚本的输出容差有 11 个超差。V_GPT 对这 344 例的四个输出均无格点差异。新增 41 例覆盖 int64 边界值和方差舍入，合计 385 例、1,076,727 个通道位置，四项输出在这次 CPU 仿真中均与参考值一致（同位置 NaN 视为一致）。新测试对各输出使用其声明 dtype 对应的容差，遇到一个超差元素即失败。

其中公开第一点由下载工程的 `samples/sample.py` 生成，并逐输出与 golden 文件核对；其余为本地构造。多设备用例采用逐设备累加的扩展参考。此处没有隐藏点输入，也没有 CANN 编译及 910B 运行结果。方差补偿采用逐通道标量计算，实际耗时需在设备上测量。

# 算子工程调测

加载 CANN 9.0.0 或 9.1.0 环境，安装 Python 参考实现需要的 numpy、ml_dtypes（以及参考文件实际使用的 torch/tensorflow）。

```bash
source /path/to/cann/set_env.sh
bash build.sh -j4       # 构建 RUN 包
DEVICE_ID=0 bash build.sh -j4 -e  # 构建并运行首个测试点、比较输出
NLOHMANN_JSON_INCLUDE_DIR=/path/to/json/include GTEST_SOURCE_DIR=/path/to/googletest bash build.sh -j4 -u # 本地 UT
```

GoogleTest 使用本地源码（建议1.14.0），nlohmann/json 头文件建议3.11.3（include目录下应有nlohmann/json.hpp），不自动下载。CPU 调测还需要工具链的 tikicpulib。修改 op_host、op_kernel，以及存在时的 op_api。kernel为空时输出校验失败是正常现象。samples 只包含第一个 NPU 测试点。输入按题目规范生成，比较前检查文件大小。

opapi 工程的完整结果由外层 NPU example 校验；内层 CPU UT 的 fixture 需要按实际内外层转换关系自行提供，不能直接套外层 GT。默认 -u 明确跳过内层数值断言。准备并编辑内层 fixture 后可使用 `ENABLE_INNER_KERNEL_UT=ON bash build.sh -u` 启用；其结果需按内层语义自行断言。API UT 需要设备上下文，默认明确跳过；先构建 RUN，再使用 `RUN_OP_API_UT=1 DEVICE_ID=0 bash build.sh -u` 执行外层 workspace 接口测试，该测试不代替 -e 的数值校验。若修改 tiling 结构，也需要同步调整 kernel UT 的 tiling fixture。
