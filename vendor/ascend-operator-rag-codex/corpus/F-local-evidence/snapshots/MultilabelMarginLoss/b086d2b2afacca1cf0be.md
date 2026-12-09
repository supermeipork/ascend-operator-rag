# MultilabelMarginLoss build.log

原始位置 `影分身/赛题/_测试结果/日志/05_MultibelMarginLoss__MultilabelMarginLoss_%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96%E7%89%88__code/build.log`

证据编号 `local-b086d2b2afacca1cf0be`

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
-- set package config: INSTALL_PATH;/mnt/workspace/saiti_run/rr00/build
-- Opbuild generating sources
-- Opbuild generating sources - done
INFO target name: cust_optiling
INFO target name: cust_op_proto
INFO target name: cust_opapi
INFO target name: ascendc_kernels
-- Configuring done
-- Generating done
-- Build files have been written to: /mnt/workspace/saiti_run/rr00/build
----------------------------------------------------------------
[INFO] Building project with 16 threads...
[  6%] Generating scripts/install.sh, scripts/upgrade.sh, scripts/uninstall.sh
[ 13%] Building CXX object op_host/CMakeFiles/cust_opapi.dir/__/autogen/aclnn_multilabel_margin_loss.cpp.o
[ 20%] Building CXX object op_host/CMakeFiles/cust_optiling.dir/multilabel_margin_loss_def.cpp.o
[ 26%] Building CXX object op_host/CMakeFiles/cust_optiling.dir/multilabel_margin_loss_infershape.cpp.o
[ 33%] Generating ../autogen/copy_kernel_src.timestamp
[ 40%] Building CXX object op_host/CMakeFiles/cust_optiling.dir/multilabel_margin_loss_tiling.cpp.o
[ 46%] Generating ascendc_kernels/tbe/op_info_cfg/ai_core/npu_supported_ops.json
[ 53%] Building CXX object op_host/CMakeFiles/cust_op_proto.dir/multilabel_margin_loss_def.cpp.o
[ 60%] Building CXX object op_host/CMakeFiles/cust_op_proto.dir/multilabel_margin_loss_infershape.cpp.o
[ 66%] Building CXX object op_host/CMakeFiles/cust_op_proto.dir/__/autogen/op_proto.cc.o
[ 73%] Building CXX object op_host/CMakeFiles/cust_op_proto.dir/multilabel_margin_loss_tiling.cpp.o
[ 73%] Built target gen_version_info
/mnt/workspace/saiti_run/rr00/build/autogen /mnt/workspace/saiti_run/rr00/build/op_kernel/ascendc_kernels/tbe/op_info_cfg/ai_core
[ 73%] Built target modify_vendor
[ 73%] Built target multilabel_margin_loss_custom_update_so_names
[INFO] Succeeded generated /mnt/workspace/saiti_run/rr00/build/op_kernel/ascendc_kernels/tbe/op_info_cfg/ai_core/npu_supported_ops.json
[ 73%] Built target multilabel_margin_loss_custom_npu_supported_ops
[ 73%] Built target ascendc_kernels_copy_kernel_srcs
[ 80%] Generating ascendc_kernels/tbe/op_info_cfg/ai_core/ascend910b/aic-ascend910b-ops-info.json


==============check valid for ops info start==============
==============check valid for ops info end================


Compile op info cfg successfully.
[ 80%] Built target ascendc_kernels_ops_info_gen_ascend910b
/mnt/workspace/saiti_run/rr00/build/autogen/aclnn_multilabel_margin_loss.cpp: In function ‘aclnnStatus aclnnMultilabelMarginLossGetWorkspaceSize(const aclTensor*, const aclTensor*, char*, const aclTensor*, const aclTensor*, uint64_t*, aclOpExecutor**)’:
/mnt/workspace/saiti_run/rr00/build/autogen/aclnn_multilabel_margin_loss.cpp:234:45: warning: ISO C++ forbids converting a string constant to ‘char*’ [-Wwrite-strings]
  234 |         static char *reductionOptionalDef = "mean";
      |                                             ^~~~~~
[ 80%] Built target cust_opapi
[ 86%] Linking CXX shared library libcust_opapi.so
[ 86%] Built target multilabel_margin_loss_custom_ascendc_cust_opapi
[ 86%] Built target cust_optiling
[ 93%] Linking CXX shared library libcust_opmaster_rt2.0.so
[ 93%] Built target cust_op_proto
[100%] Linking CXX shared library libcust_opsproto_rt2.0.so
[100%] Built target multilabel_margin_loss_custom_ascendc_cust_optiling
[100%] Built target optiling_compat
[100%] Built target multilabel_margin_loss_custom_ascendc_cust_op_proto
[ 16%] Built target ascendc_kernels_copy_kernel_srcs
Consolidate compiler generated dependencies of target cust_optiling
[ 66%] Built target cust_optiling
[ 83%] Built target ascendc_kernels_ops_info_gen_ascend910b
[100%] Built target multilabel_margin_loss_custom_ascendc_cust_optiling
[ascend910b] Generating MultilabelMarginLoss_28930a8dec6376f6e5c15676af76df1f ...
[ascend910b] Generating MultilabelMarginLoss_b54e60505b13da63fa79d11715fb28fe ...
[ascend910b] Generating MultilabelMarginLoss_2dd3370e8e71ffaf2fe631d5c274e118 ...
Opc tool start working now, please wait for a moment.
[ascend910b] Generating MultilabelMarginLoss_b54e60505b13da63fa79d11715fb28fe Done
Opc tool start working now, please wait for a moment.
[ascend910b] Generating MultilabelMarginLoss_2dd3370e8e71ffaf2fe631d5c274e118 Done
Opc tool start working now, please wait for a moment.
[ascend910b] Generating MultilabelMarginLoss_28930a8dec6376f6e5c15676af76df1f Done
[100%] Built target MultilabelMarginLoss_ascend910b
[100%] Built target ascendc_kernels_ascendc_bin_ascend910b_gen_ops_config
[100%] Built target binary
Consolidate compiler generated dependencies of target cust_opapi
[  6%] Built target ascendc_kernels_copy_kernel_srcs
[ 13%] Built target multilabel_margin_loss_custom_npu_supported_ops
Consolidate compiler generated dependencies of target cust_op_proto
[ 20%] Built target modify_vendor
[ 26%] Built target cust_opapi
[ 46%] Built target cust_optiling
[ 46%] Built target gen_version_info
[ 73%] Built target cust_op_proto
[ 80%] Built target ascendc_kernels_ops_info_gen_ascend910b
[ 86%] Built target multilabel_margin_loss_custom_ascendc_cust_opapi
[ 93%] Built target multilabel_margin_loss_custom_ascendc_cust_optiling
[100%] Built target multilabel_margin_loss_custom_ascendc_cust_op_proto
[100%] Built target multilabel_margin_loss_custom_update_so_names
[100%] Built target optiling_compat
Run CPack packaging tool...
CPack: Create package using External
CPack: Install projects
CPack: - Run preinstall target for: multilabel_margin_loss_op_prj
CPack: - Install project: multilabel_margin_loss_op_prj []
CPack: Create package

About to compress 1632 KB of data...
Adding files to archive named "custom_opp_ubuntu_aarch64.run"...
./help.info
./install.sh
./packages/vendors/multilabel_margin_loss_custom/framework/tensorflow/npu_supported_ops.json
./packages/vendors/multilabel_margin_loss_custom/op_api/include/aclnn_multilabel_margin_loss.h
./packages/vendors/multilabel_margin_loss_custom/op_api/lib/libcust_opapi.so
./packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json
./packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/kernel/ascend910b/multilabel_margin_loss/MultilabelMarginLoss_28930a8dec6376f6e5c15676af76df1f.json
./packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/kernel/ascend910b/multilabel_margin_loss/MultilabelMarginLoss_28930a8dec6376f6e5c15676af76df1f.o
./packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/kernel/ascend910b/multilabel_margin_loss/MultilabelMarginLoss_2dd3370e8e71ffaf2fe631d5c274e118.json
./packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/kernel/ascend910b/multilabel_margin_loss/MultilabelMarginLoss_2dd3370e8e71ffaf2fe631d5c274e118.o
./packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/kernel/ascend910b/multilabel_margin_loss/MultilabelMarginLoss_b54e60505b13da63fa79d11715fb28fe.json
./packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/kernel/ascend910b/multilabel_margin_loss/MultilabelMarginLoss_b54e60505b13da63fa79d11715fb28fe.o
./packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/kernel/config/ascend910b/binary_info_config.json
./packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/kernel/config/ascend910b/multilabel_margin_loss.json
./packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/multilabel_margin_loss_custom_impl/dynamic/multilabel_margin_loss.cpp
./packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/multilabel_margin_loss_custom_impl/dynamic/multilabel_margin_loss.h
./packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/multilabel_margin_loss_custom_impl/dynamic/multilabel_margin_loss.py
./packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/multilabel_margin_loss_custom_impl/dynamic/multilabel_margin_loss_tiling_data.h
./packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/multilabel_margin_loss_custom_impl/dynamic/multilabel_margin_loss_tiling_key.h
./packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so
./packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/op_tiling/liboptiling.so
./packages/vendors/multilabel_margin_loss_custom/op_proto/inc/op_proto.h
./packages/vendors/multilabel_margin_loss_custom/op_proto/lib/linux/aarch64/libcust_opsproto_rt2.0.so
./packages/vendors/multilabel_margin_loss_custom/version.info
./uninstall.sh
./upgrade.sh
CRC: 2204781872
SHA256: dd72fc9f3070586e61cd5bfc89be78ef7696f5159c4fbaa16faa54783e4d7a1c
Skipping md5sum at user request

Self-extractable archive "custom_opp_ubuntu_aarch64.run" successfully created.
Copy /mnt/workspace/saiti_run/rr00/build/_CPack_Packages/Linux/External/custom_opp_ubuntu_aarch64.run/custom_opp_ubuntu_aarch64.run to /mnt/workspace/saiti_run/rr00/build/
CPack: - package: /mnt/workspace/saiti_run/rr00/build/custom_opp_ubuntu_aarch64.run.json generated.
CPack: - package: /mnt/workspace/saiti_run/rr00/build/custom_opp_ubuntu_aarch64.run generated.
[ 13%] Built target ascendc_kernels_copy_kernel_srcs
[ 13%] Built target multilabel_margin_loss_custom_npu_supported_ops
[ 20%] Built target modify_vendor
[ 26%] Built target cust_opapi
[ 46%] Built target cust_optiling
[ 46%] Built target gen_version_info
[ 73%] Built target cust_op_proto
[ 80%] Built target ascendc_kernels_ops_info_gen_ascend910b
[ 86%] Built target multilabel_margin_loss_custom_ascendc_cust_opapi
[ 93%] Built target multilabel_margin_loss_custom_ascendc_cust_optiling
[100%] Built target multilabel_margin_loss_custom_ascendc_cust_op_proto
[100%] Built target multilabel_margin_loss_custom_update_so_names
[100%] Built target optiling_compat
Install the project...
-- Install configuration: ""
-- Up-to-date: /mnt/workspace/saiti_run/rr00/build/.
-- Installing: /mnt/workspace/saiti_run/rr00/build/./help.info
-- Installing: /mnt/workspace/saiti_run/rr00/build/./install.sh
-- Installing: /mnt/workspace/saiti_run/rr00/build/./upgrade.sh
-- Installing: /mnt/workspace/saiti_run/rr00/build/./uninstall.sh
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/version.info
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so
-- Set runtime path of "/mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so" to ""
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/op_tiling/liboptiling.so
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_proto/lib/linux/aarch64/libcust_opsproto_rt2.0.so
-- Set runtime path of "/mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_proto/lib/linux/aarch64/libcust_opsproto_rt2.0.so" to ""
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_proto/inc/op_proto.h
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_api/lib/libcust_opapi.so
-- Set runtime path of "/mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_api/lib/libcust_opapi.so" to ""
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_api/include/aclnn_multilabel_margin_loss.h
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/multilabel_margin_loss_custom_impl/dynamic/
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/multilabel_margin_loss_custom_impl/dynamic//multilabel_margin_loss_tiling_data.h
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/multilabel_margin_loss_custom_impl/dynamic//multilabel_margin_loss.h
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/multilabel_margin_loss_custom_impl/dynamic//multilabel_margin_loss.py
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/multilabel_margin_loss_custom_impl/dynamic//multilabel_margin_loss_tiling_key.h
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/multilabel_margin_loss_custom_impl/dynamic//multilabel_margin_loss.cpp
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe//kernel/ascend910b/
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe//kernel/ascend910b//multilabel_margin_loss
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe//kernel/ascend910b//multilabel_margin_loss/MultilabelMarginLoss_28930a8dec6376f6e5c15676af76df1f.o
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe//kernel/ascend910b//multilabel_margin_loss/MultilabelMarginLoss_2dd3370e8e71ffaf2fe631d5c274e118.o
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe//kernel/ascend910b//multilabel_margin_loss/MultilabelMarginLoss_b54e60505b13da63fa79d11715fb28fe.json
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe//kernel/ascend910b//multilabel_margin_loss/MultilabelMarginLoss_2dd3370e8e71ffaf2fe631d5c274e118.json
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe//kernel/ascend910b//multilabel_margin_loss/MultilabelMarginLoss_28930a8dec6376f6e5c15676af76df1f.json
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe//kernel/ascend910b//multilabel_margin_loss/MultilabelMarginLoss_b54e60505b13da63fa79d11715fb28fe.o
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe//kernel/config/
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe//kernel/config//ascend910b
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe//kernel/config//ascend910b/binary_info_config.json
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe//kernel/config//ascend910b/multilabel_margin_loss.json
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json
-- Installing: /mnt/workspace/saiti_run/rr00/build/packages/vendors/multilabel_margin_loss_custom/framework/tensorflow/npu_supported_ops.json
----------------------------------------------------------------
[INFO] Build completed successfully!
[INFO] Kernel binary: /mnt/workspace/saiti_run/rr00/build/op_kernel/ascendc_kernels/binary/ascend910b/multilabel_margin_loss/MultilabelMarginLoss_28930a8dec6376f6e5c15676af76df1f.o
[INFO] Package: /mnt/workspace/saiti_run/rr00/build/custom_opp_ubuntu_aarch64.run
