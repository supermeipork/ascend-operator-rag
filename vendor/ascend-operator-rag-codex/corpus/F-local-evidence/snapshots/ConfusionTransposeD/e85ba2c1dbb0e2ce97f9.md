# ConfusionTransposeD build.log

原始位置 `影分身/赛题/_测试结果/日志/02_ConfusionTransposeD__ConfusionTransposeD_submission_1104883__code/build.log`

证据编号 `local-e85ba2c1dbb0e2ce97f9`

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
-- set package config: INSTALL_PATH;/mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build
-- Opbuild generating sources
-- Opbuild generating sources - done
INFO target name: cust_optiling
INFO target name: cust_op_proto
INFO target name: cust_opapi
INFO target name: ascendc_kernels
-- Configuring done
-- Generating done
-- Build files have been written to: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build
----------------------------------------------------------------
[INFO] Building project with 16 threads...
[  6%] Generating scripts/install.sh, scripts/upgrade.sh, scripts/uninstall.sh
[ 13%] Building CXX object op_host/CMakeFiles/cust_opapi.dir/__/autogen/aclnn_confusion_transpose_d.cpp.o
[ 20%] Building CXX object op_host/CMakeFiles/cust_optiling.dir/confusion_transpose_d_def.cpp.o
[ 26%] Building CXX object op_host/CMakeFiles/cust_op_proto.dir/confusion_transpose_d_def.cpp.o
[ 33%] Building CXX object op_host/CMakeFiles/cust_optiling.dir/confusion_transpose_d_infershape.cpp.o
[ 40%] Building CXX object op_host/CMakeFiles/cust_op_proto.dir/confusion_transpose_d_infershape.cpp.o
[ 53%] Generating ../autogen/copy_kernel_src.timestamp
[ 53%] Building CXX object op_host/CMakeFiles/cust_op_proto.dir/confusion_transpose_d_tiling.cpp.o
[ 73%] Generating ascendc_kernels/tbe/op_info_cfg/ai_core/npu_supported_ops.json
[ 73%] Building CXX object op_host/CMakeFiles/cust_optiling.dir/confusion_transpose_d_tiling.cpp.o
[ 73%] Building CXX object op_host/CMakeFiles/cust_op_proto.dir/__/autogen/op_proto.cc.o
[ 73%] Built target gen_version_info
/mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/autogen /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/op_kernel/ascendc_kernels/tbe/op_info_cfg/ai_core
[ 73%] Built target modify_vendor
[ 73%] Built target confusion_transpose_d_custom_update_so_names
[INFO] Succeeded generated /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/op_kernel/ascendc_kernels/tbe/op_info_cfg/ai_core/npu_supported_ops.json
[ 73%] Built target confusion_transpose_d_custom_npu_supported_ops
[ 73%] Built target ascendc_kernels_copy_kernel_srcs
[ 80%] Generating ascendc_kernels/tbe/op_info_cfg/ai_core/ascend910b/aic-ascend910b-ops-info.json


==============check valid for ops info start==============
==============check valid for ops info end================


Compile op info cfg successfully.
[ 80%] Built target ascendc_kernels_ops_info_gen_ascend910b
[ 80%] Built target cust_opapi
[ 86%] Linking CXX shared library libcust_opapi.so
[ 86%] Built target confusion_transpose_d_custom_ascendc_cust_opapi
[ 86%] Built target cust_optiling
[ 86%] Built target cust_op_proto
[ 93%] Linking CXX shared library libcust_opmaster_rt2.0.so
[100%] Linking CXX shared library libcust_opsproto_rt2.0.so
[100%] Built target confusion_transpose_d_custom_ascendc_cust_op_proto
[100%] Built target confusion_transpose_d_custom_ascendc_cust_optiling
[100%] Built target optiling_compat
[ 16%] Built target ascendc_kernels_copy_kernel_srcs
Consolidate compiler generated dependencies of target cust_optiling
[ 66%] Built target cust_optiling
[ 83%] Built target ascendc_kernels_ops_info_gen_ascend910b
[100%] Built target confusion_transpose_d_custom_ascendc_cust_optiling
[ascend910b] Generating ConfusionTransposeD_b46dad417c60878e6482c17a31d6dd5f ...
[ascend910b] Generating ConfusionTransposeD_3900730a4a1444ee60064a3f190e5d48 ...
[ascend910b] Generating ConfusionTransposeD_d26e4410ef10755323df762c5db69c82 ...
[ascend910b] Generating ConfusionTransposeD_644ccd86d38dab8719230745de7404c1 ...
[ascend910b] Generating ConfusionTransposeD_13213515851a44d884c154d72787bb9a ...
[ascend910b] Generating ConfusionTransposeD_a7caa7ce760fb64fc3da4738ec8bab81 ...
[ascend910b] Generating ConfusionTransposeD_969b5416b90174eba15eb726b8c4fb65 ...
[ascend910b] Generating ConfusionTransposeD_5379110a4062b31a8cf82e51049f7f2f ...
[ascend910b] Generating ConfusionTransposeD_fa249fc957dbd50a55bf2c53dab874ab ...
[ascend910b] Generating ConfusionTransposeD_b2dc7cd23b5334655a62140a073cbc45 ...
[ascend910b] Generating ConfusionTransposeD_ea7f35aa0ba9fb267f236670b9eb1cec ...
Opc tool start working now, please wait for a moment.
[ascend910b] Generating ConfusionTransposeD_b2dc7cd23b5334655a62140a073cbc45 Done
Opc tool start working now, please wait for a moment.
[ascend910b] Generating ConfusionTransposeD_b46dad417c60878e6482c17a31d6dd5f Done
Opc tool start working now, please wait for a moment.
[ascend910b] Generating ConfusionTransposeD_13213515851a44d884c154d72787bb9a Done
Opc tool start working now, please wait for a moment.
[ascend910b] Generating ConfusionTransposeD_969b5416b90174eba15eb726b8c4fb65 Done
Opc tool start working now, please wait for a moment.
[ascend910b] Generating ConfusionTransposeD_a7caa7ce760fb64fc3da4738ec8bab81 Done
Opc tool start working now, please wait for a moment.
[ascend910b] Generating ConfusionTransposeD_fa249fc957dbd50a55bf2c53dab874ab Done
Opc tool start working now, please wait for a moment.
[ascend910b] Generating ConfusionTransposeD_5379110a4062b31a8cf82e51049f7f2f Done
Opc tool start working now, please wait for a moment.
[ascend910b] Generating ConfusionTransposeD_d26e4410ef10755323df762c5db69c82 Done
Opc tool start working now, please wait for a moment.
[ascend910b] Generating ConfusionTransposeD_644ccd86d38dab8719230745de7404c1 Done
Opc tool start working now, please wait for a moment.
[ascend910b] Generating ConfusionTransposeD_ea7f35aa0ba9fb267f236670b9eb1cec Done
Opc tool start working now, please wait for a moment.
[ascend910b] Generating ConfusionTransposeD_3900730a4a1444ee60064a3f190e5d48 Done
[100%] Built target ConfusionTransposeD_ascend910b
[100%] Built target ascendc_kernels_ascendc_bin_ascend910b_gen_ops_config
[100%] Built target binary
Consolidate compiler generated dependencies of target cust_opapi
[  6%] Built target ascendc_kernels_copy_kernel_srcs
[ 13%] Built target confusion_transpose_d_custom_npu_supported_ops
Consolidate compiler generated dependencies of target cust_op_proto
[ 20%] Built target modify_vendor
[ 26%] Built target cust_opapi
[ 46%] Built target cust_optiling
[ 46%] Built target gen_version_info
[ 73%] Built target cust_op_proto
[ 80%] Built target ascendc_kernels_ops_info_gen_ascend910b
[ 86%] Built target confusion_transpose_d_custom_ascendc_cust_opapi
[ 93%] Built target confusion_transpose_d_custom_ascendc_cust_optiling
[100%] Built target confusion_transpose_d_custom_ascendc_cust_op_proto
[100%] Built target confusion_transpose_d_custom_update_so_names
[100%] Built target optiling_compat
Run CPack packaging tool...
CPack: Create package using External
CPack: Install projects
CPack: - Run preinstall target for: confusion_transpose_d_op_prj
CPack: - Install project: confusion_transpose_d_op_prj []
CPack: Create package

About to compress 2128 KB of data...
Adding files to archive named "custom_opp_ubuntu_aarch64.run"...
./help.info
./install.sh
./packages/vendors/confusion_transpose_d_custom/framework/tensorflow/npu_supported_ops.json
./packages/vendors/confusion_transpose_d_custom/op_api/include/aclnn_confusion_transpose_d.h
./packages/vendors/confusion_transpose_d_custom/op_api/lib/libcust_opapi.so
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/confusion_transpose_d_custom_impl/dynamic/confusion_transpose_d.cpp
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/confusion_transpose_d_custom_impl/dynamic/confusion_transpose_d.h
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/confusion_transpose_d_custom_impl/dynamic/confusion_transpose_d.py
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/confusion_transpose_d_custom_impl/dynamic/confusion_transpose_d_tiling_data.h
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/confusion_transpose_d_custom_impl/dynamic/confusion_transpose_d_tiling_key.h
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_13213515851a44d884c154d72787bb9a.json
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_13213515851a44d884c154d72787bb9a.o
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_3900730a4a1444ee60064a3f190e5d48.json
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_3900730a4a1444ee60064a3f190e5d48.o
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_5379110a4062b31a8cf82e51049f7f2f.json
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_5379110a4062b31a8cf82e51049f7f2f.o
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_644ccd86d38dab8719230745de7404c1.json
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_644ccd86d38dab8719230745de7404c1.o
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_969b5416b90174eba15eb726b8c4fb65.json
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_969b5416b90174eba15eb726b8c4fb65.o
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_a7caa7ce760fb64fc3da4738ec8bab81.json
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_a7caa7ce760fb64fc3da4738ec8bab81.o
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_b2dc7cd23b5334655a62140a073cbc45.json
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_b2dc7cd23b5334655a62140a073cbc45.o
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_b46dad417c60878e6482c17a31d6dd5f.json
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_b46dad417c60878e6482c17a31d6dd5f.o
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_d26e4410ef10755323df762c5db69c82.json
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_d26e4410ef10755323df762c5db69c82.o
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_ea7f35aa0ba9fb267f236670b9eb1cec.json
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_ea7f35aa0ba9fb267f236670b9eb1cec.o
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_fa249fc957dbd50a55bf2c53dab874ab.json
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_fa249fc957dbd50a55bf2c53dab874ab.o
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/config/ascend910b/binary_info_config.json
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/config/ascend910b/confusion_transpose_d.json
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so
./packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/op_tiling/liboptiling.so
./packages/vendors/confusion_transpose_d_custom/op_proto/inc/op_proto.h
./packages/vendors/confusion_transpose_d_custom/op_proto/lib/linux/aarch64/libcust_opsproto_rt2.0.so
./packages/vendors/confusion_transpose_d_custom/version.info
./uninstall.sh
./upgrade.sh
CRC: 302890212
SHA256: 6f6179577baa429324753ef79f4ec747b00296a6d02ba8935384e8bd705243d3
Skipping md5sum at user request

Self-extractable archive "custom_opp_ubuntu_aarch64.run" successfully created.
Copy /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/_CPack_Packages/Linux/External/custom_opp_ubuntu_aarch64.run/custom_opp_ubuntu_aarch64.run to /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/
CPack: - package: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/custom_opp_ubuntu_aarch64.run.json generated.
CPack: - package: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/custom_opp_ubuntu_aarch64.run generated.
[  6%] Built target ascendc_kernels_copy_kernel_srcs
[ 13%] Built target confusion_transpose_d_custom_npu_supported_ops
[ 20%] Built target cust_opapi
[ 26%] Built target modify_vendor
[ 46%] Built target cust_optiling
[ 73%] Built target cust_op_proto
[ 73%] Built target gen_version_info
[ 80%] Built target ascendc_kernels_ops_info_gen_ascend910b
[ 86%] Built target confusion_transpose_d_custom_ascendc_cust_opapi
[ 93%] Built target confusion_transpose_d_custom_ascendc_cust_optiling
[100%] Built target confusion_transpose_d_custom_ascendc_cust_op_proto
[100%] Built target confusion_transpose_d_custom_update_so_names
[100%] Built target optiling_compat
Install the project...
-- Install configuration: ""
-- Up-to-date: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/.
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/./help.info
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/./install.sh
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/./upgrade.sh
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/./uninstall.sh
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/version.info
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so
-- Set runtime path of "/mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so" to ""
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/op_tiling/liboptiling.so
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_proto/lib/linux/aarch64/libcust_opsproto_rt2.0.so
-- Set runtime path of "/mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_proto/lib/linux/aarch64/libcust_opsproto_rt2.0.so" to ""
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_proto/inc/op_proto.h
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_api/lib/libcust_opapi.so
-- Set runtime path of "/mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_api/lib/libcust_opapi.so" to ""
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_api/include/aclnn_confusion_transpose_d.h
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/confusion_transpose_d_custom_impl/dynamic/
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/confusion_transpose_d_custom_impl/dynamic//confusion_transpose_d.cpp
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/confusion_transpose_d_custom_impl/dynamic//confusion_transpose_d_tiling_data.h
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/confusion_transpose_d_custom_impl/dynamic//confusion_transpose_d.h
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/confusion_transpose_d_custom_impl/dynamic//confusion_transpose_d.py
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/confusion_transpose_d_custom_impl/dynamic//confusion_transpose_d_tiling_key.h
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b/
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_fa249fc957dbd50a55bf2c53dab874ab.json
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_13213515851a44d884c154d72787bb9a.o
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_3900730a4a1444ee60064a3f190e5d48.o
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_b2dc7cd23b5334655a62140a073cbc45.o
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_d26e4410ef10755323df762c5db69c82.json
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_ea7f35aa0ba9fb267f236670b9eb1cec.json
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_644ccd86d38dab8719230745de7404c1.json
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_b46dad417c60878e6482c17a31d6dd5f.json
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_a7caa7ce760fb64fc3da4738ec8bab81.o
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_fa249fc957dbd50a55bf2c53dab874ab.o
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_ea7f35aa0ba9fb267f236670b9eb1cec.o
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_b46dad417c60878e6482c17a31d6dd5f.o
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_5379110a4062b31a8cf82e51049f7f2f.json
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_d26e4410ef10755323df762c5db69c82.o
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_13213515851a44d884c154d72787bb9a.json
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_5379110a4062b31a8cf82e51049f7f2f.o
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_644ccd86d38dab8719230745de7404c1.o
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_a7caa7ce760fb64fc3da4738ec8bab81.json
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_969b5416b90174eba15eb726b8c4fb65.json
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_b2dc7cd23b5334655a62140a073cbc45.json
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_3900730a4a1444ee60064a3f190e5d48.json
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/ascend910b//confusion_transpose_d/ConfusionTransposeD_969b5416b90174eba15eb726b8c4fb65.o
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/config/
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/config//ascend910b
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/config//ascend910b/binary_info_config.json
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe//kernel/config//ascend910b/confusion_transpose_d.json
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json
-- Installing: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/packages/vendors/confusion_transpose_d_custom/framework/tensorflow/npu_supported_ops.json
----------------------------------------------------------------
[INFO] Build completed successfully!
[INFO] Kernel binary: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/op_kernel/ascendc_kernels/binary/ascend910b/confusion_transpose_d/ConfusionTransposeD_13213515851a44d884c154d72787bb9a.o
[INFO] Package: /mnt/workspace/saiti/02_ConfusionTransposeD/ConfusionTransposeD_submission_1104883/code/build/custom_opp_ubuntu_aarch64.run
