# 昇腾算子开发 README.md

原始位置 `练习题/华为ICT算子赛道国赛四天集训_深度扩展版/03_高阶实战版/专题-BEST-Practices/README.md`

证据编号 `local-9dc5eb1ec0f3e9aaad8c`

## 原始内容

# BEST Practices：昇腾算子开发最佳实践、调试与性能优化

> 术语说明：本专题中的 BEST Practices 指“最佳实践”这一工程方法集合，不是某个调试器、分析器或昇腾专用命令。调试器、Profiler 和编译诊断仍按目标 CANN 版本的官方工具使用。

## 1. 适用范围与证据等级

本文覆盖算子工程目录、正确性合同、差分测试、故障定位、性能建模和交付检查。由于当前资料未提供目标芯片、CANN、驱动和赛题 ABI，设备 API、对齐数、UB 容量和实测吞吐不能在本目录中写成跨版本结论。

代码和结论分为三类：

* A 类：本目录中已在 Python/NumPy CPU 参考环境运行；
* B 类：按公开工程结构编写，需在目标 CANN/芯片上编译核验；
* C 类：流程或伪代码示意，不能直接提交设备。

## 2. 推荐工程结构

```text
operator/
  op_host/          # 参数、shape/dtype/format 校验，注册与 tiling 数据
  op_kernel/        # Device 计算；读写边界和同步责任清晰
  reference/        # Python/NumPy 数学参考
  tests/             # 固定、随机、边界、差分和回归测试
  profiling/         # 采集配置与原始结果，不提交伪造数据
  CMakeLists.txt     # 或目标版本提供的官方模板
  README.md
```

Host 侧拒绝非法 shape、dtype、format、属性和 workspace 需求；Device 侧仍必须保护尾块，不能把 Host 校验当作越界保护。接口合同应同时记录空张量是否允许、广播规则、NaN/Inf 语义和绝对/相对误差阈值。

## 3. 正确性合同与可运行差分测试

参考实现应先固定数学语义，再实现待测路径。下面脚本只验证 CPU 参考算法，属于 A 类；把 `candidate` 替换为设备调用适配器即可复用测试矩阵。

```python
# tests/differential_test.py
from __future__ import annotations
import numpy as np

def reference(x, scale, bias):
    return np.tanh(x.astype(np.float32)) * np.float32(scale) + np.float32(bias)

def check(candidate, seed=7):
    rng = np.random.default_rng(seed)
    cases = [(0,), (1,), (7,), (16,), (17,), (1025,), (3, 5)]
    for shape in cases:
        x = rng.uniform(-8, 8, size=shape).astype(np.float16)
        expected = reference(x, 0.75, -0.125)
        actual = np.asarray(candidate(x, 0.75, -0.125), dtype=np.float32)
        np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3)
    # 固定边界值：饱和区、符号边界和特殊值必须由接口合同决定
    x = np.array([-np.inf, -0.0, 0.0, np.inf], dtype=np.float16)
    actual = np.asarray(candidate(x, 1.0, 0.0), dtype=np.float32)
    np.testing.assert_allclose(actual[:1], [-1.0], atol=2e-3)
    np.testing.assert_allclose(actual[2:], [1.0, 1.0], atol=2e-3)

if __name__ == '__main__':
    check(lambda x, s, b: reference(x, s, b))
    print('differential cases: PASS')
```

通过这些用例只说明当前输入集合满足合同，不能证明任意 shape、dtype 或设备实现都正确。随机测试应固定 seed 并把失败输入落盘；回归测试应保留失败前后版本和最大误差位置。相对误差分母使用 `max(abs(expected), eps)`，避免零附近被夸大。

## 4. 从现象到根因的调试闭环

1. **编译失败**：记录完整命令、目标芯片、CANN 和首个错误；先做最小工程，确认头文件、链接库和模板版本，再判断语法问题。
2. **注册/参数失败**：打印最终传入的 shape、dtype、format、属性和 workspace；将框架输入与 Host 侧解析结果逐项对照。
3. **结果错误**：先缩到单元素、非整除长度和固定输入；检查索引区间、尾块 mask、初始化、类型转换和输出写回。
4. **偶发错误**：保留 seed 和最小复现；检查异步搬运完成、缓冲复用、跨任务写冲突及同步边界。报错文字只能给出候选原因，必须用实验确认。
5. **性能异常**：固定预热、同步点、重复次数和计时范围；分离启动、搬运、计算和尾块成本，再用目标版本支持的 Profile/trace 证据定位。
6. **跨环境差异**：收集硬件、驱动、固件、CANN、编译器和编译选项；先重现差异，再缩小到 API、对齐、算子注册或数值路径。

每次修复都要新增一个能复现原问题的回归用例，避免“改了参数后暂时通过”被误认为根因已解决。

## 5. 性能分析与决策树

对逐元素算子，先估算实际读写字节数 `B` 和运算数 `F`，用 `T >= max(B / BW_sustained, F / FLOP_sustained)` 做方向判断；带宽和吞吐必须来自目标设备测量或可信规格，不能用该式伪造实测。小张量还要单独测启动/同步固定成本。

发现慢 → 验证计时方法 → 核对中间张量读写 → 检查任务数/并行度 → 扫描 Tile → 检查尾块比例 → 用 trace 判断搬运/计算重叠 → 评估融合 → 全矩阵回归。一次只改变一个主要变量，报告中位数、P95、输入、预热、重复次数、误差和原始证据。

### 五个高级故障案例

* **非整除长度错误**：`N=1025` 正确、`N=1024` 正常，通常指向尾块 mask 或向下取整漏算；用 `N=block+1` 最小复现，检查最后任务的有效长度。
* **Tile 变大变慢**：可能增加片上占用、降低驻留并行度或扩大尾部浪费；固定任务数分组扫描 Tile，再查编译资源报告。
* **融合变快但误差超标**：融合改变计算顺序或中间 dtype；保存拆分版中间值，对每阶段误差和最终误差分别统计，按合同选择精度路径。
* **流水线偶发错误**：双缓冲复用早于消费完成；在教学分支加入阶段序号和显式依赖，先用单缓冲验证语义，再按目标 API 恢复重叠。
* **小张量落后 CPU/参考实现**：设备启动、同步和框架封装占主导；将小规模与大规模曲线分开，不能用大输入优化结论覆盖小输入。

## 6. 交付检查清单

* [ ] 数学语义、输入输出合同、误差阈值和特殊值行为已写明。
* [ ] 空/极小/非整除/大输入和每个支持 dtype 有固定回归用例。
* [ ] 每次读写范围都能证明不越界，尾块不依赖未初始化数据。
* [ ] 设备性能结论包含环境、计时方法、重复次数和原始 Profile；CPU 或模型数据没有冒充设备实测。
* [ ] 版本敏感 API、编译命令、对齐和同步语义已在目标环境核验或明确标记为 B/C 类。
* [ ] 修改可回滚，修复原因和新增回归用例已记录。
