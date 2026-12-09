# 算子工程编译与算子包部署

- 来源： https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha002/opdevg/tbeaicpudevg/atlasopdev_10_0089.html （算子工程编译）；部署部分同见 CANN 商用版 8.0.RC3《算子包部署》atlasopdev_10_0091
- 文档版本： CANN 社区版 8.3.RC1.alpha002（算子开发 / TBE&AI CPU 算子开发）
- 抓取日期： 2026-12-07
- 抓取说明： 该页为 JS 渲染页，正文经昇腾社区文档索引获取，内容与原页一致。

## 算子工程编译

### 简介

算子交付件开发完成后，需要对算子工程进行编译，生成自定义算子安装包 *.run，详细的编译操作包括：

- 将 AI CPU 算子代码实现文件 *.h 与 *.cc 编译成 libcust_aicpu_kernels.so。
- 将算子信息库定义文件 *.ini 编译成 *.json。
- 将原型定义文件 *.h 与 *.cc 编译成 libcust_op_proto.so。
- 将 TensorFlow/Caffe/ONNX 算子的适配插件实现文件 *.h 与 *.cc 编译成 libcust_{tf|caffe|onnx}_parsers.so。

（《算子包部署》页表述：算子工程编译的具体内容为：将算子插件实现文件、算子原型定义文件、算子信息库定义文件分别编译成算子插件、算子原型库、算子信息库，针对 AI CPU 算子，还会将 AI CPU 算子的实现文件编译为动态库文件。）

### 命令行环境

须知：

- 不建议对样例工程或自动生成的编译配置文件进行修改，否则可能会造成自定义算子运行失败。
- 编译生成算子包的操作系统版本与架构需要与执行算子包部署操作的操作系统版本与架构相同。

1. 在自定义算子工程的“custom.proto”文件中增加原始框架为 Caffe 的自定义算子的定义（如涉及框架适配插件）。
2. 修改 build.sh 脚本，配置算子编译所需环境变量。
   - ASCEND_TENSOR_COMPILER_INCLUDE：CANN 软件头文件所在路径。请取消此环境变量的注释，并修改为 CANN 软件头文件所在路径，例如：

     ```bash
     export ASCEND_TENSOR_COMPILER_INCLUDE=${INSTALL_DIR}/include
     ```

     ${INSTALL_DIR} 请替换为 CANN 软件安装后文件存储路径。例如，若安装的 Ascend-cann-toolkit 软件包，则安装后文件存储路径为：$HOME/Ascend/ascend-toolkit/latest。
   - 针对 Ascend RC 场景，算子编译时 build.sh 文件中的“TOOLCHAIN_DIR”请配置为 g++ 交叉编译器所在 bin 文件夹的上级目录，例如，交叉编译器存储路径为 /usr/bin/aarch64-linux-gnu-g++，则 TOOLCHAIN_DIR 配置如下：

     ```bash
     export TOOLCHAIN_DIR=/usr
     ```

   - vendor_name：标识自定义算子所属厂商的名称，默认值为“customize”。建议开发者自行指定所属厂商名称，避免和其他厂商提供的算子包冲突。当前 TBE 自定义算子工程中算子实现代码文件所在的目录名为 impl，算子包部署后，为避免多厂商的算子实现 python 包名冲突，所在的目录名会修改为 ${vendor_name}_impl 的格式。
3. 执行算子工程编译。
   - 若您是基于算子样例创建的工程，编译方法如下：
     - 若您只需要编译 TBE 算子，请在算子工程目录下执行如下命令。

       ```bash
       chmod +x build.sh
       ./build.sh -t
       ```

     - 若您只需要编译 AI CPU 算子，请在算子工程目录下执行如下命令。

       ```bash
       chmod +x build.sh
       ./build.sh -c
       ```

     - 若您既需要编译 TBE 算子，又需要编译 AI CPU 算子，请在算子工程目录下执行如下命令。

       ```bash
       chmod +x build.sh
       ./build.sh
       ```

   - 若您是基于 msopgen 工具创建的工程，编译方法如下：在算子工程目录下执行如下命令：

     ```bash
     chmod +x build.sh
     ./build.sh
     ```

     编译成功后，会在当前目录下创建 build_out 目录，并在 build_out 目录下生成自定义算子安装包 **custom_opp_*<target os>_<target architecture>*.run**。
   - 须知：若重新进行工程编译，请先执行 **./build.sh clean** 命令进行编译文件的清理。

## 算子交付件独立编译

### 简介

获取算子开发相关交付件并按照目录结构要求存放后，可进行交付件独立编译，生成自定义算子安装包 *.run，详细的编译操作包括：

- 将 AI CPU 算子代码实现文件 *.h 与 *.cc 编译成 libcust_aicpu_kernels.so。

### 命令行环境

1. （按目录结构要求存放算子交付件。）
2. 编译算子交付件。进入 msopgen 工具所在目录（CANN 软件安装后文件存储路径下的“python/site-packages/bin”）执行如下命令：

   ```bash
   ./msopgen compile -i {operator deliverables directory} -c {CANN installation paths}
   ```

3. 编译成功后，会在算子交付件所在路径下创建 build_out 目录，并在 build_out 目录下生成自定义算子安装包 **custom_opp_*<target os>_<target architecture>*.run**。

## 算子包部署

### 简介

算子部署指将算子编译生成的自定义算子安装包（*.run）部署到 CANN 算子库中。

- 推理场景下，自定义算子直接部署到开发环境的 CANN 算子库。
- 训练场景下，自定义算子安装包需要部署到运行环境的 CANN 算子库中。

须知：编译生成算子包的操作系统版本和架构需要与执行算子包部署操作的操作系统版本和架构相同。所有的自定义算子需要在同一算子工程中进行编译，编译成唯一的自定义算子安装包进行部署。

### 命令行环境

1. 训练场景下，您需要将算子工程编译生成的自定义算子包 custom_opp_*<target os>_<target architecture>*.run 以运行用户拷贝到运行环境任一路径，然后参照如下步骤部署自定义算子安装包，如果您的开发环境即为运行环境，此操作可跳过。
2. 在自定义算子包所在路径下，执行如下命令，安装自定义算子包。

   ```bash
   ./custom_opp_<target os>_<target architecture>.run --install-path=<path>
   ```

   - *--install-path* 为可选参数，用于指定自定义算子包的安装目录，运行用户需要对指定的安装路径有可读写权限。下文描述中的 *<vendor_name>* 为算子工程编译时 build.sh 脚本中字段“vendor_name”的取值，默认为“customize”。
   - **默认安装场景**，不配置 *--install-path* 参数，安装成功后会将编译生成的自定义算子相关文件部署到 ${INSTALL_DIR}/opp/vendors/*<vendor_name>* 目录。${INSTALL_DIR} 请替换为 CANN 软件安装后文件存储路径。例如，若安装的 Ascend-cann-toolkit 软件包，安装后文件存储路径示例为：$HOME/Ascend/ascend-toolkit/latest。
     - 自定义算子包默认安装路径 ${INSTALL_DIR}/opp/vendors 的目录权限与 CANN 软件包安装用户和安装配置有关（商用版表述为默认权限 700，仅本用户访问）。如果因权限不足导致自定义算子包安装失败，可使用 *--install-path* 参数并配置环境变量 ASCEND_CUSTOM_OPP_PATH 来指定安装目录（参考指定目录安装）或者联系 CANN 软件包的安装用户修改 vendors 目录权限来解决。
   - **指定目录安装场景**，配置 *--install-path* 参数，安装成功后会将编译生成的自定义算子相关文件部署到 <*path*>/*<vendor_name>* 目录，并在 *<path>/<vendor_name>/bin* 目录下新增 set_env.bash，写入当前自定义算子包相关的环境变量。
     - 如果部署算子包时通过配置 *--install-path* 参数指定了算子包的安装目录，则在使用自定义算子前，需要执行 **source <path>/<vendor_name>/bin/set_env.bash** 命令，set_env.bash 脚本中将自定义算子包的安装路径追加到环境变量 ASCEND_CUSTOM_OPP_PATH 中。
