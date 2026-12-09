# 昇腾算子开发 实验手册.md

原始位置 `练习题/华为ICT算子赛道国赛四天集训_深度扩展版/03_高阶实战版/OPT-11_融合收益分析/实验手册.md`

证据编号 `local-f21c4fdadfb671e429ca`

## 原始内容

# EXP-11 可跟随实验手册：融合收益分析

技巧：OPT-11；题目：Q-11；实验：EXP-11；日期：第3天；版本：v2（2026-10-26）。

[初学者导读](../../00_修改总览/初学者导读.md) · [源码逐段导读](../../00_修改总览/真实工程逐段导读.md) · [设备构建路线](../../00_修改总览/设备构建与验收.md)

## 1. 目标

结束后你应能手算本题例子、运行原理模型、解释关键变量、用反例检验校验器，并指出把设计落到真实Ascend工程时必须核实的接口。

## 2. 背景

模型常将激活、缩放、偏置串联。计算并不复杂，但每一步单独写出和读入整个张量会产生中间数据开销。

## 3. 前置知识

中间张量是上一步输出、下一步输入；GM读写需要搬运；Kernel启动包含调度开销；理论流量不是实测时间。

## 4. 原理

分步：a=tanh(x)，b=a*s，y=b+c。每一步FP16读取N、写出N元素，理想GM流量共12N字节。完全融合只读x写y，最低4N字节；两个中间张量可从GM消除，但Local里仍需保存计算结果。流量减少三倍不意味着时延加速三倍。

x=[-1,0,1]，s=0.5，c=0.25，tanh约[-0.761594,0,0.761594]，输出约[-0.130797,0.25,0.630797]。先把这个三元素计算算对，再讨论中间张量的去留。

## 5. 环境与文件

CPU层需要Python3与NumPy；设备层需要Linux、可访问的昇腾设备、与驱动匹配的CANN开发环境。模板配置ascend910b/cann-9.0.0，现场待确认。所有下述相对命令从**本OPT目录**执行；不要从scripts目录执行输出到意外位置。

```text
OPT-11_融合收益分析/
  练习题.md  讲解文档.md  参考答案.md  代码讲解.md
  教师讲解.md  实验手册.md  实验配置.json
  src/reference_model.py          # 本题独立原理参考
  src/README_reference_impl.cpp   # 历史注释占位，非解法
  scripts/lesson.py               # 数据/校验/统计工具
  scripts/run_linux.sh            # 运行CPU自测并说明边界
  results/                       # 运行时生成，不含伪造设备数据
```

## 6. 先准备，后操作

打开本目录终端：

```bash
python -c "import sys,numpy; print(sys.version); print(numpy.__version__)"
```

目的：确认解释器与依赖；正常：两行版本号；失败：若命令不存在选择已安装Python，若缺NumPy在独立虚拟环境安装。此时失败不涉及NPU。Linux命令可用python3替换python。

## 7. 先手算基础实现

不运行程序，写下：x=[-1,0,1]，s=0.5，c=0.25，tanh约[-0.761594,0,0.761594]，输出约[-0.130797,0.25,0.630797]。先把这个三元素计算算对，再讨论中间张量的去留。

然后执行：

```bash
python src/reference_model.py
```

正常应打印本题的数值、索引或预算表并退出0；逐个字段与手算比较。断言失败先检查逻辑/参数，不通过修改断言掩盖错误。完整函数和逐段推导在参考答案与代码讲解。

## 8. 实施本题优化

基线：三个合法单算子链、统一stream与同步范围，输出FP16。

候选：比较完整链的输出与总时间；融合只消除中间GM，不省略数学步骤。

工作位置与函数：op_runner.cpp::RunOp的单次调用位置与输入输出buffer；Kernel Compute链。原包并不存在三个算子的调用链。

先复制src/reference_model.py为你的学习实现，改变本题参数并保留原断言。再将设备设计写到真实工程work副本：依照参考答案的逐函数表补齐，查本机头文件确认签名、dtype、对齐、临时空间。当前资料未提供已完成设备Kernel，不能把注释文件作为可构建答案。

## 9. 分步骤验证工具

```bash
python scripts/lesson.py selftest
python scripts/lesson.py generate --shape 1031 --out results/case
```

第一条预期status=PASS并明确scope=CPU；覆盖长度、单点破坏、NaN、Inf和空数组。第二条预期生成三个文件，input_x.bin和golden.bin各2062字节，meta.json记录shape、seed、输入hash和数学模式。失败先检查当前目录、文件权限与shape参数。

## 10. 构建与运行真实设备版本

先读../../00_修改总览/设备构建与验收.md，执行环境核实、独立work副本、算子包构建、安装和调用端构建。进入work副本的TanhCustom目录执行：

```bash
cmake -S . -B build_out --preset=default -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
cmake --build build_out --target binary -j2
cmake --build build_out --target package -j2
```

这些命令只有在TODO已完成且SDK环境正确时才可能成功。预期产物为生成库与run包；失败查看第一处编译错误，记录是ASC查找、API签名、dtype还是Tiling布局。原build.sh会清理build_out，分步命令更便于保留日志。调用端使用实际execute_sigmoid_op，名字不影响Tanh语义。

## 11. 校验设备输出

原调用端固定8×2048；首次设备实验生成同规格并使用--n 16384。若运行1031规格，先同步修改CreateOpDesc并重建调用端。将设备输出复制到results/case/output_z.bin后，从本题目录运行：

```bash
python scripts/lesson.py verify --actual results/case/output_z.bin --golden results/case/golden.bin --n 1031
```

正常passed=true且退出0；容差失败退出1；输入/长度/非有限值异常退出2。不能把golden复制成output_z.bin后声称设备通过。融合题使用逐阶段FP16舍入golden，原纯Tanh输出不会通过本题。

## 12. 性能对比

计时分步的三次调用总范围，对比一次融合范围；两边包含相同输入准备/最终同步，不比较单个tanh与整条融合链。

新建results/timing.csv，字段必须是version,shape,dtype,scope,time_us,environment。每行一次真实正式样本，预热另存，至少30个正式样本。scope区分kernel、host_synchronized_call、process_end_to_end。时间列单位统一微秒。

```bash
python scripts/lesson.py summarize --csv results/timing.csv
```

没有真实样本时不要运行或填造数字。工具将不同版本/shape/环境/scope分组，不跨组自动给加速结论。中位数与P95都有意义；环境波动大时应重新控制条件，多轮复测。

## 13. 记录与解释

| shape/配置 | 正确性与来源 | 基线median/P95(us) | 候选median/P95(us) | 原始文件 | 结论 |
|---|---|---|---|---|---|
| 待设备测试 | 未测 | 空 | 空 | 空 | 不作性能判断 |

哪种规格改善？是否只在大N出现？小N是否更慢？依据tile数、搬运字节、并行分配、依赖或资源报告给出解释；没有指标的原因只能写假设。分步每一步舍入FP16，而融合可能只在最后舍入，输出存在数值差异。必须先约定中间精度；中间a若被另一个图分支使用，就不能直接删去其输出。

## 14. 故障定位

| 现象 | 先查哪一项 | 最小复现与处理 |
|---|---|---|
| ASC找不到 | 实际SDK路径/开发组件 | 单独cmake配置，不直接改Kernel |
| aclnn头或库缺失 | 算子包生成与安装位置 | 核对CUST_PKG_PATH、cust_opapi |
| 文件长度失败 | shape和FP16字节数 | N=1输入2字节，确认工作目录 |
| 仅尾部错 | offset/valid/对齐搬运 | T-1、T、T+1逐一运行 |
| 数值非有限 | golden算法/中间精度 | x=0、±1、±10，分阶段比对 |
| 重复运行偶发错 | buffer释放、同步、workspace | 固定输入多次，保存首个失败 |
| 速度不稳定 | 计时scope、环境、样本 | 同版本对照复测，勿挑最快一次 |

本题特有风险：分步每一步舍入FP16，而融合可能只在最后舍入，输出存在数值差异。必须先约定中间精度；中间a若被另一个图分支使用，就不能直接删去其输出。

## 15. 自验收

- 能独立解释本题小例子，标清元素与字节单位。
- reference_model与lesson自测通过，至少覆盖以下场景。

| 规格/场景 | 为什么测、怎样判断 |
|---|---|
| 1 | 启动开销为主 |
| 16 | 小链 |
| 255 | 短尾部 |
| 1031 | 非对齐 |
| 16384 | 流量账本 |
| 65536 | 常规链 |
| 1048576 | 大连续链 |

- 原理层、设备编译、设备正确性、设备性能分别标状态。
- 没有设备时明确未验证，不把CPU统计写入设备性能列。
- 若设备完成，附构建日志、输出hash、全规格校验与原始样本。

## 16. 思考与扩展

什么情况下融合不应删除中间a？

完成后再读参考答案中的解释：若a被额外消费者使用、被调试接口要求输出，或有不同精度/布局语义，就需保留a或明确改变图接口，不能只看线性链。

挑战：增加a的第二个消费者，重新画数据图并计算最小GM流量。验收：必须保留a写出，解释全消除中间张量假设失效。
