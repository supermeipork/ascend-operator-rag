# hicann/cann-samples 仓库总览（CANN 样例与体系化调优知识库）

来源 URL: https://github.com/hicann/cann-samples
抓取日期：2026-12-07
来源类型：GitHub 官方仓库（hicann，CANN 开源组织）

## 仓库定位

`cann-samples` 是昇腾 CANN 实战样例仓库，提供高性能实现示例与体系化调优知识库，从入门概念到极致性能，覆盖 MatMul、MoE、Attention 等核心算子的完整优化链路。每个 story 提供 baseline→优化分步教程与可运行 recipe，并配合 npusim trace 量化性能差异。

使用 npusim 进行仿真需要 CANN 9.2.0 及以上版本。

## 用户导航

| 角色 | 推荐入口 | 说明 |
| --- | --- | --- |
| NPU 算子初学者 | 入门样例 → `add` / `matmul` 建立基本概念 | 约 30 min |
| 自有环境部署 | 环境部署 → 环境自检 → 快速入门，编译运行第一个样例 | 约 20 min |
| NPU 新特性掌握 | 特性列表 → 探索芯片功能特性与优化方法 | 按需 |
| 追求极致性能 | 样例列表 → 按算子类型查找调优实践 | 按需 |
| 调试与性能分析 | 工具集 → 使用辅助工具分析算子性能瓶颈 | 按需 |

## 仓库特点（为什么使用 cann-samples）

- **体系化调优知识库**：从入门概念到极致性能，覆盖 MatMul、MoE、Attention 等核心算子的完整优化链路。
- **端到端可复现**：每个 story 提供 baseline→优化分步教程与可运行 recipe，配合 npusim trace 量化性能差异。
- **硬件特性深挖**：直击 ScalarBound、流水线排布、寄存器 Spill、SIMT / SIMD VF 编程等底层优化点。
- **多数据类型覆盖**：支持 BF16 / FP16 / HiFloat8 / MXFP4 / MXFP8 等多种精度与量化方案。
- **多代际硬件适配**：覆盖 Ascend 950（`dav-3510`）与 Ascend 910B/C（`dav-2201`）平台。

## 最新动态（README 记录，2026 年）

- [2026/08] 新增 Kimi Delta Attention Lite、Softmax RegBase 递进优化和 Vector Function Add 样例，并上线环境自检脚本。
- [2026/07] 新增 Flash Attention Lite、GELU + Element-wise RegBase、SIMT Histogram 和 SIMT Scatter 调优实践，同时补充 NPU 访存带宽测试与 CV 数据通路优化样例。
- [2026/06] 建设 SIMD VF 常见范式，覆盖 Broadcast、Elementwise 与 Reduce；新增 Reg 数据搬运场景选型指南及 10 个可运行示例，并补充 KvRmsNormRopeCache RegBase 优化实践。
- [2026/05] 矩阵乘与分组矩阵乘样例持续增强：新增 `matmul_a16w16` StreamK、`weight_quant_grouped_matmul_mxfp8fp4` MXA8W4 量化等高性能样例，并为 MXFP4/MXFP8 量化场景补充 Weight NZ 支持。

## 环境部署要点

1. **安装社区版 CANN Toolkit**：根据场景选择 Weekly 版本或稳定版本；稳定版本仅支持 CANN 9.0.0 正式版及更新版本。README 给出的历史验证通过版本包括 9.1.0（多个 Weekly 时间戳）与 9.0.0。
2. **配置环境变量**：安装完成后执行 `source ${install_path}/ascend-toolkit/set_env.sh`，将 `${install_path}` 替换为 Toolkit 实际安装目录（例如 `/usr/local/Ascend` 或 `${HOME}/Ascend`）。
3. **安装基础依赖**：CMake >= 3.16.0、Python >= 3.10.0、zip、git；在仓库根目录执行 `pip3 install -r requirements.txt`。
4. **配置 asc-devkit 子模块**：矩阵乘等涉及 Tensor API 的样例依赖 `third_party/asc-devkit` 子模块（对应上游 asc-devkit 仓库，固定在 `feature/tensor_api_from_9.0.0` 分支的 commit `04e3587dceb4792be9351e1057bf41772b5ffcd6`）。克隆时建议 `git clone --recurse-submodules <仓库 URL>`；已克隆未获取子模块时在根目录执行 `git submodule update --init third_party/asc-devkit`。
   - Tensor API 样例同时依赖 asc-devkit 的 Tensor API 头文件和 Toolkit 中的 Ascend C 头文件，需安装完整 CANN Toolkit；版本过旧、仅安装 Run 包或环境变量未生效时，可能出现头文件缺失、符号未定义或编译选项报错。
   - `matmul_story`、`grouped_matmul_story` 额外要求 `NPU_ARCH=dav-3510`（Ascend 950）；使用 `dav-2201` 全量配置工程时这两项样例会被跳过。

## 环境自检

在仓库根目录执行 `python3 scripts/check_env.py`。该脚本仅做检查和提示，不修改任何环境配置，也不会替代正式的构建流程。

## 快速入门（构建与运行）

1. 配置项目：`NPU_ARCH` 为必填参数。Ascend950 取 `dav-3510`，Ascend910B/C 取 `dav-2201`。例如：

   ```bash
   cmake -S . -B build -DNPU_ARCH=dav-3510
   ```

   在 Ascend910B/C 平台构建时使用 `-DNPU_ARCH=dav-2201`。不支持当前架构的样例会在配置阶段跳过。

2. 查看可用 Target（可选）：`cmake --build build --target help`
3. 编译与安装：
   - 编译指定 Target：`cmake --build build --target <target_name>`
   - 编译所有 Target（推荐）：`cmake --build build --parallel`
   - 安装编译产物到 `build_out`：`cmake --install build --prefix ./build_out`
4. 运行验证：
   - `vector_add`：`./build/Samples/0_Introduction/vector_add/vector_add`，成功输出 `Vector add completed successfully!`
   - Ascend 950 全量安装后可运行 `build_out/0_Introduction/matmul/` 下的 `./matmul 100 50 200` 做精度校验（输出 CPU golden 与 NPU out 的误差统计，PASS 表示与 CPU 一致）。
   - Ascend 910B/C（`dav-2201`）可运行 `./build_out/0_Introduction/vector_add/vector_add` 验证全量安装产物。

## 目录结构

```text
├── Samples                                  # 样例目录
│   ├── 0_Introduction                       # 入门样例
│   │   ├── 01_simd_cpp_api                  # SIMD C++ API 入门样例
│   │   ├── 02_simd_c_api                    # SIMD C API 入门样例
│   │   ├── 03_simt_api                      # SIMT API 入门样例
│   │   ├── 04_aicpu                         # AI CPU 算子入门样例
│   │   ├── 05_simd_simt_hybrid              # SIMD/SIMT 混合编程入门样例
│   │   ├── 99_system                        # CANN 组件样例
│   │   ├── matmul                           # Tensor API 矩阵乘入门样例
│   │   ├── npu_execution                    # NPU 算子执行链路概念文档
│   │   ├── vector_add                       # TQue / TPipe 向量加法入门样例
│   │   ├── vector_add_c_api                 # C API 向量加法入门样例
│   │   ├── vector_function_add              # RegBase VF 向量加法入门样例
│   │   └── vector_function_getting_started  # RegBase VF 编程模型入门文档
│   ├── 1_Features                           # 功能特性样例
│   │   ├── memory_optimization              # 访存优化方法
│   │   ├── instruction_optimization         # 指令优化方法
│   │   ├── system_optimization              # 系统优化方法
│   │   └── hardware_features                # 芯片特性样例
│   ├── 2_Performance                        # 性能调优样例
│   │   ├── matmul_story                     # 矩阵乘性能优化实践
│   │   ├── grouped_matmul_story             # 分组矩阵乘性能优化实践
│   │   └── ...                              # 其它性能调优样例
│   ├── 3_Utilities                          # 开发工具集
│   │   └── simulation-based-vf-profiling    # 基于 npusim 的 VF 性能分析
│   └── CMakeLists.txt
├── third_party                              # 外部依赖（Git 子模块：asc-devkit、shmem 等）
├── cmake                                    # 工程编译配置
├── scripts                                  # 环境检查等辅助脚本（check_env.py）
├── tests                                    # 测试目录
└── README.md / CONTRIBUTING.md / LICENSE 等
```

补充：Matmul profiling 脚本的公共基础设施位于 `scripts/matmul_profiling.py`，统一维护 CSV 指标解析、msprof 执行和结果展示；各样例保留自己的候选算法、参数限制和数据布局处理。

## 相关信息

- 问题反馈与社区互动走 GitCode 的 Issues / Discussions（README 指向 GitCode 侧）。
- 本仓库为 GitHub 镜像，与 GitCode 主仓同一分支。
