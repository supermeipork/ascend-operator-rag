# ops-nn 快速入门（QUICKSTART，基于 ops-nn 仓的算子开发全流程）

- 来源（官方仓）: https://gitcode.com/cann/ops-nn/blob/master/docs/QUICKSTART.md
- 来源（抓取镜像）: https://github.com/hicann/ops-nn/blob/master/docs/QUICKSTART.md
- 抓取日期: 2026-12-07

---

## 快速入门：基于ops-nn仓

## 使用须知

本指南旨在帮助用户快速上手CANN和 `ops-nn` 算子仓。为方便用户快速了解算子开发全流程，以 **AddExample** 算子为实践对象，算子源码位于 `ops-nn/examples/add_example`，操作流程如下：

1. **前提条件**：参考项目README完成环境准备和源码下载，此处不再赘述。快速入门场景**推荐CANNLab或Docker部署**，操作简单。
   > 说明：CANNLab或Docker环境默认提供最新版本CANN包；如需体验master分支最新能力，可手动搭建环境。
2. **编译运行**：编译自定义算子包并安装，实现快速调用算子。
3. **算子开发**：通过修改现有算子Kernel，体验开发、编译、验证的完整闭环。
4. **算子调试**：掌握算子打印和性能采集方法。
5. **算子验证**：学习如何修改算子example样例，以验证算子在不同输入下的功能正确性。

## 一、编译运行

本阶段目的是**快速体验项目标准流程**，验证环境能否成功进行算子源码编译、打包、安装和运行。

> 本指南以单算子编译过程为例，也支持编译整个算子库算子、离线编译等多种场景。

### 1. 进入项目源码

- CANNLab云开发环境：默认提供最新版本CANN包配套的项目源码，资源一般在 `/mnt/workspace/gitCode` 目录下，请进入目标分支源码目录。
- 非CANNLab云开发环境：从 release 仓库各文件夹下的release-notes文件获取源码与CANN版本配套关系，执行如下命令下载源码，${tag_version}替换为目标分支标签，例如9.0.0。

```
git clone -b ${tag_version} https://gitcode.com/cann/ops-nn.git && cd ops-nn
```

> 说明：如需切换源码分支版本：
> 1. 在源码目录执行 `git status --short --branch`，查询当前检出状态。检出版本标签时会处于分离头指针（detached HEAD）状态，这是正常现象；可执行 `git describe --tags --exact-match` 确认当前标签。
> 2. 先执行 `git fetch origin --tags` 更新远端分支和标签信息，再执行 `git checkout ${tag_version}` 检出目标版本，注意满足源码与CANN版本配套关系。检出版本标签后不要执行 `git pull`；如需更新开发分支，应先切换到相应分支，再执行 `git pull --ff-only`。

### 2. 编译AddExample算子

通用命令格式：`bash build.sh --pkg --soc=<芯片版本> --ops=<算子名>`。

> 说明：编译前请确保已配置CANN环境变量，否则可能因找不到 `ASCEND_HOME_PATH` 等导致编译失败。默认路径安装时执行：
> ```
> source /usr/local/Ascend/cann/set_env.sh
> ```

以AddExample算子为例，编译命令如下：

```
bash build.sh --pkg --soc=${soc_version} --ops=add_example -j16
```

产品名对应的${soc_version}取值如下，请按实际场景传参：

- Atlas A2系列产品：取值为ascend910b
- Atlas A3系列产品：取值为ascend910_93
- 950系列产品：取值为ascend950

若提示如下信息，说明编译成功：

```
Self-extractable archive "cann-ops-nn-custom_linux-${arch}.run" successfully created.
```

编译成功后，run包存放于项目根目录的build_out目录下。

### 3. 安装AddExample算子包

```
./build_out/cann-ops-nn-*linux*.run
```

> 说明：安装自定义算子包时会进行共享库依赖检查。若依赖库不在默认搜索路径，可能提示 `shared library validation failed` 并中止安装。请先确认当前CANN版本与构建环境兼容；确认兼容后，可执行以下命令跳过共享库依赖检查：
> ```
> ./build_out/cann-ops-nn-*linux*.run --force
> ```
> 错误使用 `--force` 可能导致算子在运行时加载失败，因此不建议默认使用。

`AddExample` 安装在 `${ASCEND_HOME_PATH}/opp/vendors` 路径中，`${ASCEND_HOME_PATH}` 表示CANN软件安装目录。

### 4. 配置环境变量

将自定义算子包的路径加入环境变量，确保运行时能够找到对应库文件。

```
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib:${LD_LIBRARY_PATH}
```

### 5. 快速验证：运行算子样例

通用的运行命令格式：`bash build.sh --run_example <算子名> <运行模式> <包模式> --vendor_name=<自定义算子包名>`。

以AddExample为例，其提供了简单算子样例 `add_example/examples/test_aclnn_add_example.cpp`，运行该样例验证算子功能是否正常。

```
bash build.sh --run_example add_example eager cust --vendor_name=custom --soc=${soc_version}
```

- <算子名>：add_example
- <运行模式>：eager
- <包模式>：cust
- --vendor_name（可选）：vendor_name表示构建的自定义算子包名，默认名为custom

> **注意**：运行样例时需确保 `--soc` 参数与编译算子包时使用的 `--soc` 取值一致，否则可能报 `error 161001`（如 `aclnnXxxGetWorkspaceSize failed`）。如遇此错误，请回到第2节核对 `--soc` 取值后重新编译安装。

预期输出：打印算子 `AddExample` 的加法计算结果（input[0]=1.0, input[0]=1.0, result[0]=2.0，依次类推），表明算子已成功部署并正确执行。

## 二、算子开发

本阶段目的是对已成功运行的AddExample算子尝试**修改核函数代码**。

### 1. 修改Kernel实现

找到AddExample算子的核心Kernel实现文件 `examples/add_example/op_kernel/add_example.h`，尝试将算子中的Add操作改为Mul操作：

```cpp
__aicore__ inline void AddExample<T>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    AscendC::LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
    AscendC::LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();
    // === 在此处将Add替换为Mul ===
    // AscendC::Add(zLocal, xLocal, yLocal, currentNum);
    AscendC::Mul(zLocal, xLocal, yLocal, currentNum);
    outputQueueZ.EnQue<T>(zLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
}
```

### 2. 编译与验证

重复编译运行章节中的步骤：

1. **重新编译**：`bash build.sh --pkg --soc=${soc_version} --ops=add_example -j16`
2. **重新安装**：`./build_out/cann-ops-nn-*linux*.run`
3. **重新验证**：`bash build.sh --run_example add_example eager cust --vendor_name=custom --soc=${soc_version}`
4. **成功标志**：输出结果变成乘法结果（result[0] is: 1.000000，依次类推）。

## 三、算子调试

本阶段以AddExample为例，在算子中添加打印并采集算子性能数据，以便后续问题分析定位。

### 1. 算子打印

算子如果出现执行失败、精度异常等问题，添加打印进行问题分析和定位。请在 `examples/add_example/op_kernel/add_example.h` 中进行代码修改。

- **printf**：该接口支持打印Scalar类型数据，如整数、字符型、布尔型等。在 `AddExample<T>::Init` 函数中，紧接 `ubLength_ = tilingData->ubFactor;` 语句之后添加打印：
  ```cpp
  // 打印当前核计算的Block长度
  AscendC::printf("Tiling blockLength is %lld\n", blockLength_);
  ```
- **DumpTensor**：该接口支持Dump指定Tensor的内容，同时支持打印自定义附加信息，比如当前行号等。
  ```cpp
  // 在Compute中，对已有的zLocal打印Tensor信息
  DumpTensor(zLocal, 0, 128);
  ```

### 2. 性能采集

当算子功能验证正确后，可通过 `msprof op` 命令采集算子级性能数据。

- **生成可执行文件**：调用AddExample算子的example样例，生成可执行文件（test_aclnn_add_example），该文件位于项目 `ops-nn/build` 目录。
  ```
  bash build.sh --run_example add_example eager cust --vendor_name=custom --soc=${soc_version}
  ```
- **采集性能数据**：进入AddExample算子可执行文件目录 `ops-nn/build/`，执行如下命令：
  ```
  msprof op --application="./test_aclnn_add_example"
  ```
  执行后会直接打印算子基础信息（如Op Name、Op Type、Task Duration、Block Dim等）和性能瓶颈提示。采集结果保存在项目 `ops-nn/build/` 目录下的 `OPPROF_*` 文件夹中，命令执行完后会自动解析并导出性能数据文件。如需进一步解读各项性能指标（如流水占比、带宽利用率等），请参见《msProf工具使用指南》。

## 四、算子验证

本阶段通过修改AddExample算子example样例中的输入数据，验证该算子在多种场景下的功能正确性。

### 1. 修改测试输入

找到并编辑 `AddExample` 的 `examples/add_example/examples/test_aclnn_add_example.cpp`，修改输入张量的形状和数值：修改输入、输出的shape信息，以及初始化数据，构造相应的输入、输出Tensor。例如将 selfX 的 shape 从 {32, 4, 4, 4}、数值全为1，改为 shape {8, 8, 8, 8} 并填充 0-9 循环值（`selfXHostData[i] = static_cast<float>(i % 10)`，vector 长度 4096 = 8×8×8×8）；同理修改 selfY 与 out。

> **注意**：修改shape时需同步修改对应Host侧数据Vector的长度（本例 `selfX`、`selfY`、`out` 三者的vector长度都要从默认的2048改为4096 = 8×8×8×8），并保证三者shape一致，否则会出现数据越界或结果不匹配。

### 2. 重新编译并验证

1. 由于只修改了example测试代码，无需重新编译算子包。
2. 重新执行验证命令：`bash build.sh --run_example add_example eager cust --vendor_name=custom --soc=${soc_version}`
3. 观察算子输出结果是否符合预期。

## 结语

体验完上述流程，您已基本完成算子开发过程，如果您想进一步贡献新算子或学习更多高阶开发、调试等技能，请访问本项目README学习进阶教程和贡献指南等。
