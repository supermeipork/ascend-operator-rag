# QuantUpdateScatter README.md

原始位置 `影分身/赛题/08_QuantUpdateScatter/1_8_QuantUpdate/8_QuantUpdate/README.md`

证据编号 `local-b724d6bca4ad8d96c1af`

## 原始内容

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

## 本地验证（无 CANN/NPU 时）

```bash
python3 tests/portable/simulate.py   # 切分/索引映射与 samples/reference.py 对拍
python3 tests/portable/run.py        # 把 op_kernel 编译到 AscendC 替身并执行，再与 reference 对拍
```

`tests/portable/run.py` 会编译真实的 `op_kernel/quant_update_scatter.cpp`（4 种 dtype 组合），
覆盖官方样例与随机形状。

* 判题错误与修复过程：`修复说明.md`
* 网页端整文件替换代码（唯一来源，后续改动都在这里改）：`网页端提交代码.md`
