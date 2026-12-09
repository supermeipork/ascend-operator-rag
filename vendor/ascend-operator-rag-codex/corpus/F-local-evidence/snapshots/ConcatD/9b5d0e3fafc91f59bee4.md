# ConcatD README.md

原始位置 `影分身/赛题/01_ConcatD/5_01_ConcatD/01_ConcatD/README.md`

证据编号 `local-9b5d0e3fafc91f59bee4`

## 原始内容

# ConcatD Ascend C 参考答案

## 2026-11-02 原算法独立评测版

本轮已原地修正平台兼容性，保留原来的 TQueBind 深度 2、最高 64KiB tile、固定块长分核，以及连续片段/二维行搬运策略；没有替换成已通过的混合版本。

Host 的 Infer/Build 逻辑已放入官方允许的 cpp，不再依赖提交清单以外的 concat_d_plan.h；该头文件仅供本地测试保留。std::gcd 改为 C++11 可用的欧几里得算法；kernel 入口与已通过版本一样显式声明 AIV_ONLY，动态列表使用公开 Init 接口。

本轮 CPU DMA 模拟通过 770 个用例和 14 项形状/非法参数检查，含 166 个多核用例；修改前后每个用例的输出、DMA 次数、核数、分支选择完全相同。规划逻辑通过 C++11 严格语法检查。缺少 ml_dtypes，本轮测试覆盖 10 种 NumPy dtype，没有单独执行 BF16 用例；下文原有 11 类型和旧次数属于历史记录。CPU 模型不模拟设备流水耗时。

本轮供平台使用的文件包在本目录外：`../ConcatD_original_algorithm_CANN910_7files.zip`。其中只有官方允许的 7 个实现文件。完整工程包为 `../ConcatD_original_algorithm_CANN910_project.zip`，以官方原包为底，仅覆盖这 7 个文件。不要添加 concat_d_plan.h，也不要混用已通过版本的 tiling/kernel。

没有目标 CANN 编译或 NPU 性能数据，不能据此保证平台编译通过或判断优于混合版。对比说明与证据见 `outputs/ConcatD_原算法兼容修订与对比.md`（工作区根目录下）。下方旧“提交”段由本段替代。

已填充动态输入形状推导、Host Tiling、Kernel 和关联测试。目标为原模板的 Ascend910B、CANN 9.0.0/9.1.0、ND 格式及注册的 11 种类型。

## 环境与验证状态

本地已执行实际 C++ Host 规划代码及实际 Kernel 类的 CPU DMA 模拟测试；具体次数见工程外的 portable_test_result.json。该模拟检查值、越界、重复写入和跨核输出缓存行重叠，不是 CANN 编译器或 tikicpulib。

当前机器没有 CANN/NPU，未执行 CANN 编译、真实 packed TensorList 的设备运行、tikicpulib UT、NPU 泛化测试及 TBE 性能对比。不得将本地模拟结果写成实机通过。原题的全部 TBE 格式范围还需要按目标版本核对；本答案保留模板的 ND 注册，不声称支持额外物理格式。

## 实现

- 输入数量从动态输入实例信息获取，不固定为两个，也没有人为设置 256 个输入上限。
- 负轴归一化；校验秩、非拼接维度、dtype、输出 Shape；支持已知空张量。
- InferShape 支持 -1 维度和未知秩标记，运行时 Tiling 要求具体维度。
- 合并为 outer × concat × inner；按原始字节搬运，BF16 与 64 位整数不做数值转换。
- 连续输出分片以 32 字节边界分核；短行使用二维 DataCopyPad 批量搬运，分核边界按整行组对齐。
- TilingData 共 80 字节；单一模板 key 为 0；workspace 为 0；队列深度为 2。
- 空输出不执行 DMA；UB 分块和尾块使用真实字节数。
- 当前实现拒绝标量输入，与提供的 torch.cat 参考语义一致。

## CANN 构建与运行

在 Linux 昇腾环境中，进入本目录：

```bash
source /path/to/cann/set_env.sh
python3 -m pip install numpy ml_dtypes
bash build.sh -j4
DEVICE_ID=0 bash build.sh -j4 -e
NLOHMANN_JSON_INCLUDE_DIR=/path/to/json/include GTEST_SOURCE_DIR=/path/to/googletest bash build.sh -j4 -u
DEVICE_ID=0 bash examples/run_suite.sh
```

保留原 build.sh 与顶层 CMakeLists.txt。示例程序支持 case.meta；没有该文件时运行原 [3]+[5] 样例。泛化 NPU 套件为 11 种 dtype × 8 个场景，共 88 例；结果写入 samples/suite-data/npu_result.json。包含零长度输入的场景也用于检查实际 ACLNN 适配能力。

samples/reference.py 使用 NumPy 实现等价拼接，避免 torch.cat 对无符号类型的版本限制。传入 torch 张量时才按需导入 torch。原始 torch 参考程序可从未修改的题目模板包恢复。

## 无 NPU 的本地检查

```bash
python3 -m pip install numpy ml_dtypes
python3 tests/portable/run.py --compiler c++
# 或 --compiler /path/to/zig
```

模拟后端只用于开发验证，不参与算子实际编译。执行测试会生成 bridge 动态库和 JSON；打包脚本已排除动态库和临时输入输出。

## 性能验收

尚无 NPU 延迟或 TBE 基线数据，不能承诺达到 95%。在同一设备、CANN 版本、输入下，通过性能工具对比 TBE 与本实现。报告 shape、dtype、轴、输入数、核数、预热与重复次数、两者延迟及统计口径。记录原始 profiler 输出；针对小 shape 按原题要求提供仿真图及分析，不自行解释为豁免。

## 提交

使用上一级文件夹的 ConcatD_original_algorithm_CANN910_7files.zip，按路径替换全部 7 个文件。完整工程使用 ConcatD_original_algorithm_CANN910_project.zip，其顶层为 code/。平台不携带新增 Host 头文件，不能上传或依赖 concat_d_plan.h。
