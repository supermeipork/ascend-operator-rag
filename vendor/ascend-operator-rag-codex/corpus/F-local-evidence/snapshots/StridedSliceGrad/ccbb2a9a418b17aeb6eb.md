# StridedSliceGrad build_grain128.log

原始位置 `赛题/09_StridedSliceGrad/优化记录_20261111/logs/build_grain128.log`

证据编号 `local-ccbb2a9a418b17aeb6eb`

## 原始内容

----------------------------------------------------------------
[INFO] Configuring project...
[INFO] CMAKE_ARGS: -DASCEND_COMPUTE_UNIT=ascend910b -DCANNJUDGE_COMPILE_JOBS=8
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
-- set package config: INSTALL_PATH;/mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build
-- Opbuild generating sources
-- Opbuild generating sources - done
INFO target name: cust_optiling
INFO target name: cust_op_proto
INFO target name: cust_opapi
INFO target name: ascendc_kernels
-- Configuring done
-- Generating done
-- Build files have been written to: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build
----------------------------------------------------------------
[INFO] Building project with 8 threads...
[  6%] Generating scripts/install.sh, scripts/upgrade.sh, scripts/uninstall.sh
[ 13%] Building CXX object op_host/CMakeFiles/cust_opapi.dir/__/autogen/aclnn_strided_slice_grad.cpp.o
[ 20%] Building CXX object op_host/CMakeFiles/cust_optiling.dir/strided_slice_grad_def.cpp.o
[ 33%] Generating ascendc_kernels/tbe/op_info_cfg/ai_core/npu_supported_ops.json
[ 33%] Building CXX object op_host/CMakeFiles/cust_op_proto.dir/strided_slice_grad_def.cpp.o
[ 46%] Building CXX object op_host/CMakeFiles/cust_optiling.dir/strided_slice_grad_infershape.cpp.o
[ 46%] Generating ../autogen/copy_kernel_src.timestamp
/mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/autogen /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/op_kernel/ascendc_kernels/tbe/op_info_cfg/ai_core
[ 46%] Built target gen_version_info
[ 53%] Building CXX object op_host/CMakeFiles/cust_optiling.dir/strided_slice_grad_tiling.cpp.o
[ 53%] Built target modify_vendor
[ 60%] Building CXX object op_host/CMakeFiles/cust_op_proto.dir/strided_slice_grad_infershape.cpp.o
[INFO] Succeeded generated /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/op_kernel/ascendc_kernels/tbe/op_info_cfg/ai_core/npu_supported_ops.json
[ 60%] Built target strided_slice_grad_custom_npu_supported_ops
[ 60%] Built target ascendc_kernels_copy_kernel_srcs
[ 66%] Generating ascendc_kernels/tbe/op_info_cfg/ai_core/ascend910b/aic-ascend910b-ops-info.json
[ 66%] Built target strided_slice_grad_custom_update_so_names
[ 73%] Building CXX object op_host/CMakeFiles/cust_op_proto.dir/strided_slice_grad_tiling.cpp.o


==============check valid for ops info start==============
==============check valid for ops info end================


Compile op info cfg successfully.
[ 73%] Built target ascendc_kernels_ops_info_gen_ascend910b
[ 80%] Building CXX object op_host/CMakeFiles/cust_op_proto.dir/__/autogen/op_proto.cc.o
[ 80%] Built target cust_opapi
[ 86%] Linking CXX shared library libcust_opapi.so
[ 86%] Built target strided_slice_grad_custom_ascendc_cust_opapi
[ 86%] Built target cust_op_proto
[ 93%] Linking CXX shared library libcust_opsproto_rt2.0.so
[ 93%] Built target cust_optiling
[100%] Linking CXX shared library libcust_opmaster_rt2.0.so
[100%] Built target strided_slice_grad_custom_ascendc_cust_op_proto
[100%] Built target strided_slice_grad_custom_ascendc_cust_optiling
[100%] Built target optiling_compat
[ 16%] Built target ascendc_kernels_copy_kernel_srcs
Consolidate compiler generated dependencies of target cust_optiling
[ 66%] Built target cust_optiling
[ 83%] Built target ascendc_kernels_ops_info_gen_ascend910b
[100%] Built target strided_slice_grad_custom_ascendc_cust_optiling
[ascend910b] Generating StridedSliceGrad_2a5d2905301a2e5312488525028010ea ...
Opc tool start working now, please wait for a moment.
[ascend910b] Generating StridedSliceGrad_2a5d2905301a2e5312488525028010ea Done
[100%] Built target StridedSliceGrad_ascend910b
[100%] Built target ascendc_kernels_ascendc_bin_ascend910b_gen_ops_config
[100%] Built target binary
Consolidate compiler generated dependencies of target cust_opapi
[  6%] Built target ascendc_kernels_copy_kernel_srcs
[ 20%] Built target modify_vendor
[ 20%] Built target strided_slice_grad_custom_npu_supported_ops
[ 26%] Built target cust_opapi
Consolidate compiler generated dependencies of target cust_op_proto
[ 26%] Built target gen_version_info
[ 46%] Built target cust_optiling
[ 53%] Built target ascendc_kernels_ops_info_gen_ascend910b
[ 80%] Built target cust_op_proto
[ 86%] Built target strided_slice_grad_custom_ascendc_cust_opapi
[ 93%] Built target strided_slice_grad_custom_ascendc_cust_optiling
[ 93%] Built target strided_slice_grad_custom_update_so_names
[100%] Built target strided_slice_grad_custom_ascendc_cust_op_proto
[100%] Built target optiling_compat
Run CPack packaging tool...
CPack: Create package using External
CPack: Install projects
CPack: - Run preinstall target for: strided_slice_grad_op_prj
CPack: - Install project: strided_slice_grad_op_prj []
CPack: Create package

About to compress 1948 KB of data...
Adding files to archive named "custom_opp_ubuntu_aarch64.run"...
./help.info
./install.sh
./packages/vendors/strided_slice_grad_custom/framework/tensorflow/npu_supported_ops.json
./packages/vendors/strided_slice_grad_custom/op_api/include/aclnn_strided_slice_grad.h
./packages/vendors/strided_slice_grad_custom/op_api/lib/libcust_opapi.so
./packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json
./packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/kernel/ascend910b/strided_slice_grad/StridedSliceGrad_2a5d2905301a2e5312488525028010ea.json
./packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/kernel/ascend910b/strided_slice_grad/StridedSliceGrad_2a5d2905301a2e5312488525028010ea.o
./packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/kernel/config/ascend910b/binary_info_config.json
./packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/kernel/config/ascend910b/strided_slice_grad.json
./packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so
./packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/op_tiling/liboptiling.so
./packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/strided_slice_grad_custom_impl/dynamic/strided_slice_grad.cpp
./packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/strided_slice_grad_custom_impl/dynamic/strided_slice_grad.h
./packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/strided_slice_grad_custom_impl/dynamic/strided_slice_grad.py
./packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/strided_slice_grad_custom_impl/dynamic/strided_slice_grad_tiling_data.h
./packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/strided_slice_grad_custom_impl/dynamic/strided_slice_grad_tiling_key.h
./packages/vendors/strided_slice_grad_custom/op_proto/inc/op_proto.h
./packages/vendors/strided_slice_grad_custom/op_proto/lib/linux/aarch64/libcust_opsproto_rt2.0.so
./packages/vendors/strided_slice_grad_custom/version.info
./uninstall.sh
./upgrade.sh
CRC: 2856485765
SHA256: b301654f858d73584e6053ab4f180cac81a237033e92365c4f6ad86732a3ab40
Skipping md5sum at user request

Self-extractable archive "custom_opp_ubuntu_aarch64.run" successfully created.
Copy /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/_CPack_Packages/Linux/External/custom_opp_ubuntu_aarch64.run/custom_opp_ubuntu_aarch64.run to /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/
CPack: - package: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/custom_opp_ubuntu_aarch64.run.json generated.
CPack: - package: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/custom_opp_ubuntu_aarch64.run generated.
[ 13%] Built target strided_slice_grad_custom_npu_supported_ops
[ 13%] Built target ascendc_kernels_copy_kernel_srcs
[ 20%] Built target modify_vendor
[ 26%] Built target cust_opapi
[ 26%] Built target gen_version_info
[ 46%] Built target cust_optiling
[ 73%] Built target cust_op_proto
[ 80%] Built target ascendc_kernels_ops_info_gen_ascend910b
[ 86%] Built target strided_slice_grad_custom_ascendc_cust_opapi
[ 93%] Built target strided_slice_grad_custom_ascendc_cust_optiling
[100%] Built target strided_slice_grad_custom_ascendc_cust_op_proto
[100%] Built target strided_slice_grad_custom_update_so_names
[100%] Built target optiling_compat
Install the project...
-- Install configuration: ""
-- Up-to-date: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/.
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/./help.info
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/./install.sh
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/./upgrade.sh
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/./uninstall.sh
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/version.info
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so
-- Set runtime path of "/mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so" to ""
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/op_tiling/liboptiling.so
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_proto/lib/linux/aarch64/libcust_opsproto_rt2.0.so
-- Set runtime path of "/mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_proto/lib/linux/aarch64/libcust_opsproto_rt2.0.so" to ""
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_proto/inc/op_proto.h
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_api/lib/libcust_opapi.so
-- Set runtime path of "/mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_api/lib/libcust_opapi.so" to ""
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_api/include/aclnn_strided_slice_grad.h
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/strided_slice_grad_custom_impl/dynamic/
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/strided_slice_grad_custom_impl/dynamic//strided_slice_grad.h
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/strided_slice_grad_custom_impl/dynamic//strided_slice_grad.cpp
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/strided_slice_grad_custom_impl/dynamic//strided_slice_grad_tiling_data.h
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/strided_slice_grad_custom_impl/dynamic//strided_slice_grad_tiling_key.h
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/strided_slice_grad_custom_impl/dynamic//strided_slice_grad.py
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe//kernel/ascend910b/
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe//kernel/ascend910b//strided_slice_grad
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe//kernel/ascend910b//strided_slice_grad/StridedSliceGrad_2a5d2905301a2e5312488525028010ea.json
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe//kernel/ascend910b//strided_slice_grad/StridedSliceGrad_2a5d2905301a2e5312488525028010ea.o
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe//kernel/config/
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe//kernel/config//ascend910b
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe//kernel/config//ascend910b/binary_info_config.json
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe//kernel/config//ascend910b/strided_slice_grad.json
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json
-- Installing: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/packages/vendors/strided_slice_grad_custom/framework/tensorflow/npu_supported_ops.json
----------------------------------------------------------------
[INFO] Build completed successfully!
[INFO] Kernel binary: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/op_kernel/ascendc_kernels/binary/ascend910b/strided_slice_grad/StridedSliceGrad_2a5d2905301a2e5312488525028010ea.o
[INFO] Package: /mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain128/GPT_v6/build/custom_opp_ubuntu_aarch64.run
