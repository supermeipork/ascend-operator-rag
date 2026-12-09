# LayerNormV3 build.log

原始位置 `影分身/赛题/_测试结果/日志/04_LayerNormV3__LayerNormV3_submission_1190615_tuned_safe_v14__code/build.log`

证据编号 `local-bf5bdbb9e4ce7dc413dd`

## 原始内容

----------------------------------------------------------------
[INFO] Configuring project...
[INFO] CMAKE_ARGS: -DASCEND_COMPUTE_UNIT=ascend910b -DCANNJUDGE_COMPILE_JOBS=16
-- The C compiler identification is GNU 9.4.0
-- The CXX compiler identification is GNU 9.4.0
-- Detecting C compiler ABI info
-- Detecting C compiler ABI info - done
-- Check for working C compiler: /usr/bin/cc - skipped
-- Detecting C compile features
-- Detecting C compile features - done
-- Detecting CXX compiler ABI info
-- Detecting CXX compiler ABI info - done
-- Check for working CXX compiler: /usr/bin/c++ - skipped
-- Detecting CXX compile features
-- Detecting CXX compile features - done
-- set package config: INSTALL_PATH;/mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build
-- Opbuild generating sources
-- Opbuild generating sources - done
INFO target name: cust_optiling
INFO target name: cust_op_proto
INFO target name: cust_opapi
INFO target name: ascendc_kernels
-- Configuring done
-- Generating done
-- Build files have been written to: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build
----------------------------------------------------------------
[INFO] Building project with 16 threads...
[  6%] Generating scripts/install.sh, scripts/upgrade.sh, scripts/uninstall.sh
[ 26%] Building CXX object op_host/CMakeFiles/cust_optiling.dir/layer_norm_v3_def.cpp.o
[ 26%] Building CXX object op_host/CMakeFiles/cust_optiling.dir/layer_norm_v3_infershape.cpp.o
[ 26%] Building CXX object op_host/CMakeFiles/cust_opapi.dir/__/autogen/aclnn_layer_norm_v3.cpp.o
[ 33%] Building CXX object op_host/CMakeFiles/cust_optiling.dir/layer_norm_v3_tiling.cpp.o
[ 46%] Building CXX object op_host/CMakeFiles/cust_op_proto.dir/layer_norm_v3_def.cpp.o
[ 46%] Generating ../autogen/copy_kernel_src.timestamp
[ 53%] Generating ascendc_kernels/tbe/op_info_cfg/ai_core/npu_supported_ops.json
[ 66%] Building CXX object op_host/CMakeFiles/cust_op_proto.dir/layer_norm_v3_infershape.cpp.o
[ 66%] Building CXX object op_host/CMakeFiles/cust_op_proto.dir/layer_norm_v3_tiling.cpp.o
[ 73%] Building CXX object op_host/CMakeFiles/cust_op_proto.dir/__/autogen/op_proto.cc.o
[ 73%] Built target gen_version_info
/mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/autogen /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/op_kernel/ascendc_kernels/tbe/op_info_cfg/ai_core
[ 73%] Built target modify_vendor
[ 73%] Built target layer_norm_v3_custom_update_so_names
[INFO] Succeeded generated /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/op_kernel/ascendc_kernels/tbe/op_info_cfg/ai_core/npu_supported_ops.json
[ 73%] Built target layer_norm_v3_custom_npu_supported_ops
[ 73%] Built target ascendc_kernels_copy_kernel_srcs
[ 80%] Generating ascendc_kernels/tbe/op_info_cfg/ai_core/ascend910b/aic-ascend910b-ops-info.json


==============check valid for ops info start==============
==============check valid for ops info end================


Compile op info cfg successfully.
[ 80%] Built target ascendc_kernels_ops_info_gen_ascend910b
[ 80%] Built target cust_opapi
[ 86%] Linking CXX shared library libcust_opapi.so
[ 86%] Built target layer_norm_v3_custom_ascendc_cust_opapi
[ 86%] Built target cust_optiling
[ 93%] Linking CXX shared library libcust_opmaster_rt2.0.so
[ 93%] Built target cust_op_proto
[100%] Linking CXX shared library libcust_opsproto_rt2.0.so
[100%] Built target layer_norm_v3_custom_ascendc_cust_optiling
[100%] Built target optiling_compat
[100%] Built target layer_norm_v3_custom_ascendc_cust_op_proto
[ 16%] Built target ascendc_kernels_copy_kernel_srcs
Consolidate compiler generated dependencies of target cust_optiling
[ 66%] Built target cust_optiling
[ 83%] Built target ascendc_kernels_ops_info_gen_ascend910b
[100%] Built target layer_norm_v3_custom_ascendc_cust_optiling
[ascend910b] Generating LayerNormV3_03b4e5811b63ded733a25ed95ef0a737 ...
[ascend910b] Generating LayerNormV3_c79e133cb231c327344f336755d5fe87 ...
[ascend910b] Generating LayerNormV3_c1fb188e0ede1eb8a8bfdc89c966205b ...
[ascend910b] Generating LayerNormV3_3e95970beac68f2b74f2e2cfb839c406 ...
[ascend910b] Generating LayerNormV3_a6454ce3f751d4454f6300df25bd6054 ...
Opc tool start working now, please wait for a moment.
[ascend910b] Generating LayerNormV3_03b4e5811b63ded733a25ed95ef0a737 Done
Opc tool start working now, please wait for a moment.
[ascend910b] Generating LayerNormV3_3e95970beac68f2b74f2e2cfb839c406 Done
Opc tool start working now, please wait for a moment.
[ascend910b] Generating LayerNormV3_c79e133cb231c327344f336755d5fe87 Done
Opc tool start working now, please wait for a moment.
[ascend910b] Generating LayerNormV3_c1fb188e0ede1eb8a8bfdc89c966205b Done
Opc tool start working now, please wait for a moment.
[ascend910b] Generating LayerNormV3_a6454ce3f751d4454f6300df25bd6054 Done
[100%] Built target LayerNormV3_ascend910b
[100%] Built target ascendc_kernels_ascendc_bin_ascend910b_gen_ops_config
[100%] Built target binary
Consolidate compiler generated dependencies of target cust_opapi
[  6%] Built target ascendc_kernels_copy_kernel_srcs
[ 13%] Built target layer_norm_v3_custom_npu_supported_ops
[ 20%] Built target modify_vendor
Consolidate compiler generated dependencies of target cust_op_proto
[ 26%] Built target cust_opapi
[ 26%] Built target gen_version_info
[ 46%] Built target cust_optiling
[ 53%] Built target ascendc_kernels_ops_info_gen_ascend910b
[ 80%] Built target cust_op_proto
[ 86%] Built target layer_norm_v3_custom_ascendc_cust_opapi
[ 93%] Built target layer_norm_v3_custom_ascendc_cust_optiling
[100%] Built target layer_norm_v3_custom_ascendc_cust_op_proto
[100%] Built target layer_norm_v3_custom_update_so_names
[100%] Built target optiling_compat
Run CPack packaging tool...
CPack: Create package using External
CPack: Install projects
CPack: - Run preinstall target for: layer_norm_v3_op_prj
CPack: - Install project: layer_norm_v3_op_prj []
CPack: Create package

About to compress 1880 KB of data...
Adding files to archive named "custom_opp_ubuntu_aarch64.run"...
./help.info
./install.sh
./packages/vendors/layer_norm_v3_custom/framework/tensorflow/npu_supported_ops.json
./packages/vendors/layer_norm_v3_custom/op_api/include/aclnn_layer_norm_v3.h
./packages/vendors/layer_norm_v3_custom/op_api/lib/libcust_opapi.so
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/kernel/ascend910b/layer_norm_v3/LayerNormV3_03b4e5811b63ded733a25ed95ef0a737.json
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/kernel/ascend910b/layer_norm_v3/LayerNormV3_03b4e5811b63ded733a25ed95ef0a737.o
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/kernel/ascend910b/layer_norm_v3/LayerNormV3_3e95970beac68f2b74f2e2cfb839c406.json
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/kernel/ascend910b/layer_norm_v3/LayerNormV3_3e95970beac68f2b74f2e2cfb839c406.o
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/kernel/ascend910b/layer_norm_v3/LayerNormV3_a6454ce3f751d4454f6300df25bd6054.json
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/kernel/ascend910b/layer_norm_v3/LayerNormV3_a6454ce3f751d4454f6300df25bd6054.o
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/kernel/ascend910b/layer_norm_v3/LayerNormV3_c1fb188e0ede1eb8a8bfdc89c966205b.json
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/kernel/ascend910b/layer_norm_v3/LayerNormV3_c1fb188e0ede1eb8a8bfdc89c966205b.o
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/kernel/ascend910b/layer_norm_v3/LayerNormV3_c79e133cb231c327344f336755d5fe87.json
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/kernel/ascend910b/layer_norm_v3/LayerNormV3_c79e133cb231c327344f336755d5fe87.o
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/kernel/config/ascend910b/binary_info_config.json
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/kernel/config/ascend910b/layer_norm_v3.json
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/layer_norm_v3_custom_impl/dynamic/layer_norm_v3.cpp
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/layer_norm_v3_custom_impl/dynamic/layer_norm_v3.h
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/layer_norm_v3_custom_impl/dynamic/layer_norm_v3.py
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/layer_norm_v3_custom_impl/dynamic/layer_norm_v3_tiling_data.h
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/layer_norm_v3_custom_impl/dynamic/layer_norm_v3_tiling_key.h
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so
./packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/op_tiling/liboptiling.so
./packages/vendors/layer_norm_v3_custom/op_proto/inc/op_proto.h
./packages/vendors/layer_norm_v3_custom/op_proto/lib/linux/aarch64/libcust_opsproto_rt2.0.so
./packages/vendors/layer_norm_v3_custom/version.info
./uninstall.sh
./upgrade.sh
CRC: 4044064837
SHA256: 00ea409057c0c2a8c28fef22b399b8f3ae27fe32f31532573478e05bf6ca0ec6
Skipping md5sum at user request

Self-extractable archive "custom_opp_ubuntu_aarch64.run" successfully created.
Copy /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/_CPack_Packages/Linux/External/custom_opp_ubuntu_aarch64.run/custom_opp_ubuntu_aarch64.run to /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/
CPack: - package: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/custom_opp_ubuntu_aarch64.run.json generated.
CPack: - package: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/custom_opp_ubuntu_aarch64.run generated.
[  6%] Built target ascendc_kernels_copy_kernel_srcs
[ 13%] Built target layer_norm_v3_custom_npu_supported_ops
[ 20%] Built target modify_vendor
[ 26%] Built target cust_opapi
[ 46%] Built target cust_optiling
[ 46%] Built target gen_version_info
[ 73%] Built target cust_op_proto
[ 80%] Built target ascendc_kernels_ops_info_gen_ascend910b
[ 86%] Built target layer_norm_v3_custom_ascendc_cust_opapi
[ 93%] Built target layer_norm_v3_custom_ascendc_cust_optiling
[100%] Built target layer_norm_v3_custom_ascendc_cust_op_proto
[100%] Built target layer_norm_v3_custom_update_so_names
[100%] Built target optiling_compat
Install the project...
-- Install configuration: ""
-- Up-to-date: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/.
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/./help.info
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/./install.sh
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/./upgrade.sh
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/./uninstall.sh
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/version.info
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so
-- Set runtime path of "/mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so" to ""
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/op_tiling/liboptiling.so
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_proto/lib/linux/aarch64/libcust_opsproto_rt2.0.so
-- Set runtime path of "/mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_proto/lib/linux/aarch64/libcust_opsproto_rt2.0.so" to ""
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_proto/inc/op_proto.h
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_api/lib/libcust_opapi.so
-- Set runtime path of "/mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_api/lib/libcust_opapi.so" to ""
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_api/include/aclnn_layer_norm_v3.h
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/layer_norm_v3_custom_impl/dynamic/
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/layer_norm_v3_custom_impl/dynamic//layer_norm_v3.cpp
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/layer_norm_v3_custom_impl/dynamic//layer_norm_v3.h
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/layer_norm_v3_custom_impl/dynamic//layer_norm_v3.py
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/layer_norm_v3_custom_impl/dynamic//layer_norm_v3_tiling_key.h
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/layer_norm_v3_custom_impl/dynamic//layer_norm_v3_tiling_data.h
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe//kernel/ascend910b/
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe//kernel/ascend910b//layer_norm_v3
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe//kernel/ascend910b//layer_norm_v3/LayerNormV3_03b4e5811b63ded733a25ed95ef0a737.o
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe//kernel/ascend910b//layer_norm_v3/LayerNormV3_c79e133cb231c327344f336755d5fe87.o
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe//kernel/ascend910b//layer_norm_v3/LayerNormV3_c79e133cb231c327344f336755d5fe87.json
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe//kernel/ascend910b//layer_norm_v3/LayerNormV3_03b4e5811b63ded733a25ed95ef0a737.json
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe//kernel/ascend910b//layer_norm_v3/LayerNormV3_3e95970beac68f2b74f2e2cfb839c406.json
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe//kernel/ascend910b//layer_norm_v3/LayerNormV3_c1fb188e0ede1eb8a8bfdc89c966205b.json
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe//kernel/ascend910b//layer_norm_v3/LayerNormV3_a6454ce3f751d4454f6300df25bd6054.json
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe//kernel/ascend910b//layer_norm_v3/LayerNormV3_c1fb188e0ede1eb8a8bfdc89c966205b.o
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe//kernel/ascend910b//layer_norm_v3/LayerNormV3_3e95970beac68f2b74f2e2cfb839c406.o
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe//kernel/ascend910b//layer_norm_v3/LayerNormV3_a6454ce3f751d4454f6300df25bd6054.o
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe//kernel/config/
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe//kernel/config//ascend910b
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe//kernel/config//ascend910b/binary_info_config.json
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe//kernel/config//ascend910b/layer_norm_v3.json
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json
-- Installing: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/packages/vendors/layer_norm_v3_custom/framework/tensorflow/npu_supported_ops.json
----------------------------------------------------------------
[INFO] Build completed successfully!
[INFO] Kernel binary: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/op_kernel/ascendc_kernels/binary/ascend910b/layer_norm_v3/LayerNormV3_03b4e5811b63ded733a25ed95ef0a737.o
[INFO] Package: /mnt/workspace/saiti/04_LayerNormV3/LayerNormV3_submission_1190615_tuned_safe_v14/code/build/custom_opp_ubuntu_aarch64.run
