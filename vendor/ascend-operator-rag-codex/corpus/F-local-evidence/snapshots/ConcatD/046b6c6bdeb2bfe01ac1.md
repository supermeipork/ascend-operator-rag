# ConcatD 验证结果.md

原始位置 `影分身/赛题/01_ConcatD/5_01_ConcatD/01_ConcatD/docs/验证结果.md`

证据编号 `local-046b6c6bdeb2bfe01ac1`

## 原始内容

# 本地验证结果

## 2026-11-02 兼容性修订复核

修订后现有 CPU DMA 模拟通过 770 例、14 项参数检查，含 166 个多核用例。修改前后报告逐项相同，DMA 次数、分支和核数均未变化。本轮缺少 ml_dtypes，只覆盖 10 种类型；下方 782 例和 BF16 为历史结果，不代表本轮重新执行。Host 规划逻辑通过 C++11 严格语法检查，但没有使用目标 CANN SDK 编译。当前版本独立于已通过的混合版，尚未在 NPU 上测量延迟。

平台提交包只包含规定的 7 个文件，Host 已不再依赖 concat_d_plan.h；本地保留此头文件仅供测试。详细对比见工作区 `outputs/ConcatD_原算法兼容修订与对比.md`。

验证日期：2026-11-02

- 实际交付的 C++ Host 规划代码和 Kernel 类：782 个用例通过。
- 形状推导与非法参数校验：14 项通过。
- 类型：float16, float32, int8, int16, int32, int64, uint8, uint16, uint32, uint64, bfloat16。
- 分支：连续输出分块、二维多行批量搬运。
- 多核模拟：163 个用例。
- 检查：输出逐字节正确、无越界读写、无重复写入、无跨核输出缓存行重叠。
- 随机种子：2322。
- 修复记录：TensorDesc 在 GetDesc 前设置形状缓冲区；mock 同时检查该调用约束。
- 本地参考实现检查：普通拼接、UINT64 极值和非法输入校验通过。
- NPU 测试套件：88 个测试场景的数据生成已运行；NPU 运算未执行。

## 验证边界

此结果来自 CPU 上的受检查 DMA 模拟器。该模拟器编译并执行交付的 C++ Host 规划头文件和 Kernel 类，但不替代 CANN Host 接口编译、Ascend C 设备编译、真实动态 TensorList 描述解析、tikicpulib 或 NPU 实测。

当前没有 CANN 编译日志、NPU 验收通过记录、TBE 性能对比或 95% 性能达标证据。
格式支持为模板注册的 ND；与原 TBE 的全部格式支持范围仍须在目标平台核对。

## 实机验证顺序

1. source 对应 CANN 环境，并进入 code 目录。
2. bash build.sh -j4，确认构建成功。
3. DEVICE_ID=0 bash build.sh -j4 -e，验证原样例。
4. 配置 GoogleTest 与 nlohmann/json 后执行 bash build.sh -j4 -u。
5. DEVICE_ID=0 bash examples/run_suite.sh，运行 88 个 NPU 泛化用例。
6. 在相同环境下完成 TBE 与本实现性能对比，保存日志和性能数据。
7. 根据平台编译或运行日志修正后重新测试、重新打包。
