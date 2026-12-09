# ops-nn 官方文档：NPU Simulator 使用说明（docs/zh/debug/npu_sim.md）

来源 URL: https://github.com/hicann/ops-nn/blob/master/docs/zh/debug/npu_sim.md
抓取日期：2026-12-07
来源类型：GitHub 官方仓库（hicann/ops-nn）

## 简介

NPU Simulator 是一款面向算子开发场景的 SoC 级芯片仿真工具，用于分析运行在 AI 仿真器上的 AI 任务在各阶段的精度和性能数据（如指令执行情况等）。该工具有助于用户进行深度性能调优，使研发人员在无法获取或芯片资源紧缺的情况下，也能获得与真实芯片几乎一致的验证效果和性能反馈。

## 主要功能

该工具与板上运行保持二进制兼容（同一 kernel 可同时在仿真和 AI 处理器执行），主要用途如下：

- **精度仿真**：输出 bit 级精度结果，协助用户完成算子的精度验证。
- **性能仿真**：输出指令流水图，协助用户定位算子性能瓶颈问题。

## 使用约束

- 工具推荐环境配置：CPU 16 核，内存 32GB 以上。
- 本文中举例路径均需要确保运行用户具有读或读写权限；出于安全性和权限最小化考虑，建议使用普通用户权限执行本工具，避免使用 root 等高权限账户。
- 本工具依赖 CANN 软件包，在使用前请先安装 CANN 软件包，无需安装驱动和固件，并通过 source 命令执行 CANN 的 set_env.sh 环境变量文件。为确保安全，执行 source 命令后请勿修改 set_env.sh 中涉及的环境变量。
- 用户应遵循最小权限原则，例如给工具输入的文件要求 other 用户不可写，在一些对安全要求更严格的功能场景下还需确保输入的文件 group 用户不可写。
- 本工具为开发工具，不建议在生产环境使用。
- 工具的仿真功能仅支持单卡场景，无法仿真多卡环境，代码中只能设置为 0 卡。若修改可见卡号，将导致仿真失败。
- 仿真环境仅支持 AI Core 计算类算子（不支持 MC2 和 HCCL 类型的算子）。
- NPU Simulator 工具仅支持 Ascend950PR 和 Ascend950DT 芯片，建议仿真器运行环境配置为 16 核 CPU 和 32GB 以上内存。
- 目前不支持 arm 环境仿真。

> 名称变更通知：自 2026 年 7 月 30 号版本起，仿真器名称 cannsim 正式更名为 npusim，所有命令行工具名称同步变更。旧命令 cannsim 作为别名保留一段时间，建议尽快迁移到 npusim。

## 快速开始（以 add_example 为例）

### 算子编译

```bash
# 进入项目根目录，执行编译命令（仅供参考，详细见算子调用说明）
bash build.sh --pkg --soc=ascend950 --vendor_name=custom --ops=add_example

# 安装自定义算子包
./build_out/cann-ops-nn-${vendor_name}_linux-${arch}.run
```

再参考 aclnn 调用完成 `test_aclnn_add_example.cpp` 的编译，编出可执行文件 `test_aclnn_add_example`。

### 执行仿真命令

```bash
npusim record ./test_aclnn_add_example -s Ascend950 --gen-report
```

仿真工具执行日志文件在 `examples/add_example/examples/build/bin/npusim_*` 目录，执行日志文件为 `npusim.log`。日志中可以看到示例打印信息（如 `add_example first input[0] is: 1.000000, second input[0] is: 1.000000, result[0] is: 2.000000`）。

### 查看性能流水

仿真性能流水文件在 `examples/add_example/examples/build/bin/npusim_*/report/results/kernel_*/core_*` 目录，流水相关文件为 `trace_core0.json`。在 Chrome 浏览器中输入 `chrome://tracing` 地址，并将生成的指令流水图文件拖到空白处打开。

## 仿真执行命令（npusim record）

命令格式：`npusim record [options] user_app`

| 参数 | 可选/必选 | 说明 |
| --- | --- | --- |
| -s 或 --soc-version | 必选 | 指定模拟目标芯片版本（如：Ascend950）。 |
| -o 或 --output | 可选 | 生成文件所在路径，可配置为绝对路径或者相对路径，并且执行工具的用户需要具有读写权限。如果未指定路径，则默认在当前目录下保存数据。 |
| -g 或 --gen-report | 可选 | 启用仿真完成后是否进行自动解析，并生成分析报告。默认不自动解析。 |
| -u 或 --user-option | 可选 | 用户自定义算子参数，以命令行选项形式传递给算子程序。 |
| -n 或 --core-id | 可选 | 仿真期间启用日志的 AI Core，格式同 report -n：'all'、'0-2,12-14'、'5'。默认全开；配合 -g 且未指定时回退到 core 0。 |
| user_app | 必选 | 待运行的算子程序或命令（如 ./app, python train.py, bash run.sh）。 |

使用示例：

```bash
# 方式一：启用仿真，并将输出保存至 ./output 目录
npusim record /path/to/app -o ./output -s Ascend950

# 方式二：启用仿真并生成报告，用于后续性能分析
npusim record /path/to/app -o ./output -s Ascend950 --gen-report
```

命令完成后，会在默认路径或指定的 "output" 目录下生成以 `npusim_{timestamp}_${user_app}` 命名的文件夹（含 `npusim.log`）。用户可以获取算子执行结果，并进行精度对比，结果展示在 npusim.log 中（示例输出含 `['case001', 0, 65536, 'Success']` 等比对结果行）。

## 仿真结果解析命令（npusim report）

命令格式：`npusim report [options]`

| 参数 | 可选/必选 | 说明 |
| --- | --- | --- |
| -e 或 --export | 必选 | 仿真执行结果目录，指定到 `npusim_{timestamp}_${user_app}` 层，可配置为绝对路径或者相对路径，且执行用户需具有读写权限。 |
| -o 或 --output | 可选 | 指令流水图输出目录，可配置为绝对路径或者相对路径，且执行用户需具有读写权限。若未指定路径，默认与 export 目录相同。 |
| -n 或 --core-id | 可选 | 指定生成指令流水的核 ID，支持格式：'all'、'0-2,12-14'、'5'。不指定默认生成 0 核的指令流水。 |
| -f 或 --object-file | 可选 | 设备对象文件路径，用于辅助生成报告。 |

使用示例：

```bash
# 在当前目录下生成性能分析报告（默认仅分析核 0）
npusim report -e /path/to/npusim_{timestamp}_${user_app}

# 在指定目录下生成核 0、核 1、核 11、核 12 的性能分析报告
npusim report -e /path/to/npusim_{timestamp}_${user_app} -o /path/to/report -n '0-1, 11-12'
```

命令执行完后，会在 output 配置的目录下生成流水文件（`trace_core0.json`、`trace_core1.json`、…）。在 Chrome 浏览器中输入 `chrome://tracing` 地址，将生成的指令流水图文件（trace.json）拖到空白处打开，快捷键：W 放大，S 缩小，A 左移，D 右移。

流水图关键字段说明：

| 字段名 | 字段含义 |
| --- | --- |
| VECTOR | 向量运算单元。 |
| SCALAR | 标量运算单元。 |
| Cube | 矩阵乘运算单元。 |
| MTE1 | 数据搬运流水，数据搬运方向为：L1 -> {L0A/L0B, UBUF}。 |
| MTE2 | 数据搬运流水，数据搬运方向为：{DDR/GM, L2} -> {L1, L0A/B, UBUF}。 |
| MTE3 | 数据搬运流水，数据搬运方向为：UBUF -> {DDR/GM, L2, L1}、L1 -> {DDR/L2}。 |
| FIXP | 数据搬运流水，数据搬运方向为：FIXPIPE L0C -> OUT/L1。 |
| FLOWCTRL | 控制流指令。 |
| ICACHELOAD | 查看未命中的 ICache。 |

## 查询帮助信息

```bash
npusim --help            # 查询工具帮助信息
npusim record --help     # 查询 record 子命令的帮助信息
npusim report --help     # 查询 report 子命令的帮助信息
```

输出说明（节选）：`usage: npusim [-h] {record,report} ...`，其中 record 表示 "Run user application in AscendOps simulation environment"，report 表示 "Generate performance analysis reports"。
