# StridedSliceGrad — 官方开源仓深度文档

- 算子: StridedSliceGrad
- 仓库路径: ops-math/conversion/strided_slice_grad
- 来源（官方仓）: https://gitcode.com/cann/ops-math/tree/master/conversion/strided_slice_grad
- 来源（抓取镜像）: https://github.com/hicann/ops-math/tree/master/conversion/strided_slice_grad
- 抓取日期: 2026-12-07
- 来源类型: 官方开源仓

---

## 1. 算子目录文件结构

```text
conversion/strided_slice_grad/
CMakeLists.txt (1512 B)
README.md (3567 B)
README_en.md (3722 B)
docs/
  aclnnStridedSliceGrad.md (15911 B)
  aclnnStridedSliceGrad_en.md (16974 B)
examples/
  arch35/
    test_aclnn_strided_slice_grad.cpp (7847 B)
  test_geir_strided_slice_grad.cpp (15245 B)
framework/
  strided_slice_grad_tf_plugin.cpp (906 B)
op_graph/
  fusion_pass/
    .gitkeep (0 B)
  strided_slice_grad_graph_infer.cpp (1413 B)
  strided_slice_grad_proto.h (2925 B)
op_host/
  arch35/
    strided_slice_grad_tiling_arch35.cpp (49450 B)
    strided_slice_grad_tiling_arch35.h (5783 B)
  config/
    ascend350/
      strided_slice_grad_binary.json (50160 B)
      strided_slice_grad_simplified_key.ini (29 B)
    ascend950/
      strided_slice_grad_binary.json (50160 B)
      strided_slice_grad_simplified_key.ini (29 B)
    ascend960dt/
      strided_slice_grad_binary.json (50160 B)
      strided_slice_grad_simplified_key.ini (29 B)
    ascend960pr/
      strided_slice_grad_binary.json (50160 B)
  strided_slice_grad_def.cpp (12623 B)
  strided_slice_grad_infershape.cpp (7838 B)
op_kernel/
  arch35/
    all_clear.h (2568 B)
    copy_out_simt.h (8025 B)
    split_all_axis_move_align.h (6646 B)
    split_all_axis_nddma.h (7662 B)
    split_front_axis_move_align.h (7344 B)
    split_front_axis_nddma.h (7237 B)
    strided_slice_grad_base.h (4033 B)
  strided_slice_grad_apt.cpp (10431 B)
tests/
  assets/
    golden.py (14438 B)
  st/
    arch35/
      ttk_kernel_strided_slice_grad_st.csv (6572 B)
  ut/
    op_host/
      arch35/
        test_strided_slice_grad_tiling.cpp (2754 B)
      test_strided_slice_grad_infershape.cpp (7937 B)
    op_kernel/
      CMakeLists.txt (1156 B)
      strided_slice_grad_tiling.h (2270 B)
      test_strided_slice_grad.cpp (3091 B)
```

## 2. aclnn API 文档（全文）: aclnnStridedSliceGrad 接口文档

> 源文件: https://raw.githubusercontent.com/hicann/ops-math/master/conversion/strided_slice_grad/docs/aclnnStridedSliceGrad.md

# aclnnStridedSliceGrad

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：StridedSlice的反向算子，将切片梯度张量dy映射回原始张量形状shape的对应位置，未被切片覆盖的位置填零。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnStridedSliceGradGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnStridedSliceGrad”接口执行计算。

```Cpp
aclnnStatus aclnnStridedSliceGradGetWorkspaceSize(
    const aclIntArray  *shape,
    const aclIntArray  *begin,
    const aclIntArray  *end,
    const aclIntArray  *strides,
    const aclTensor    *dy,
    int64_t             beginMask,
    int64_t             endMask,
    int64_t             ellipsisMask,
    int64_t             newAxisMask,
    int64_t             shrinkAxisMask,
    const aclTensor    *out,
    uint64_t           *workspaceSize,
    aclOpExecutor     **executor)
```

```Cpp
aclnnStatus aclnnStridedSliceGrad(
    void           *workspace,
    uint64_t        workspaceSize,
    aclOpExecutor  *executor,
    aclrtStream     stream)
```

## aclnnStridedSliceGradGetWorkspaceSize

- **参数说明**：

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 211px">
  <col style="width: 120px">
  <col style="width: 266px">
  <col style="width: 308px">
  <col style="width: 240px">
  <col style="width: 110px">
  <col style="width: 150px">
  <col style="width: 145px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度（shape）</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>shape（aclIntArray*）</td>
      <td>输入</td>
      <td>原始输入张量的形状，即输出out的shape。</td>
      <td><ul><li>长度与begin/end/strides相同。</li><li>各元素值≥0（0表示空张量）。</li><li>剔除长度为1的维度后秩不超过8。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>begin（aclIntArray*）</td>
      <td>输入</td>
      <td>切片起始索引，对应正向StridedSlice的begin参数。</td>
      <td><ul><li>长度与shape相同。</li><li>支持负索引（从末尾倒数）。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>end（aclIntArray*）</td>
      <td>输入</td>
      <td>切片结束索引（不含），对应正向StridedSlice的end参数。</td>
      <td><ul><li>长度与shape相同。</li><li>支持负索引。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>strides（aclIntArray*）</td>
      <td>输入</td>
      <td>切片步长，对应正向StridedSlice的strides参数。</td>
      <td><ul><li>长度与shape相同。</li><li>元素值不能为0，支持负值（反向切片）。</li><li>被shrinkAxisMask置位的维度，其strides必须为1。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dy（aclTensor*）</td>
      <td>输入</td>
      <td>切片操作的输出梯度张量。</td>
      <td><ul><li>dy.shape必须等于对原始shape执行StridedSlice正向操作后的输出shape。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT、DOUBLE、INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64、COMPLEX32、COMPLEX64</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>beginMask（int64_t）</td>
      <td>输入</td>
      <td>位掩码，第i位为1时该维度的begin被忽略，从该维首元素开始。</td>
      <td>-</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>endMask（int64_t）</td>
      <td>输入</td>
      <td>位掩码，第i位为1时该维度的end被忽略，切片延伸至该维末尾。</td>
      <td>-</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>ellipsisMask（int64_t）</td>
      <td>输入</td>
      <td>位掩码，标记省略号维度，被标记的维度全量保留（等价于“:”）。</td>
      <td><ul><li>至多有1位为1。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>newAxisMask（int64_t）</td>
      <td>输入</td>
      <td>位掩码，第i位为1时在对应位置插入新维度（长度为1）。</td>
      <td>-</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>shrinkAxisMask（int64_t）</td>
      <td>输入</td>
      <td>位掩码，第i位为1时对应维度在输出中被压缩（该维取单个元素）。被置位维度的strides必须为1。</td>
      <td>-</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out（aclTensor*）</td>
      <td>输出</td>
      <td>反向传播结果张量，shape与原始正向算子输入相同（即shape参数指定的形状）。</td>
      <td><ul><li>数据类型与dy一致。</li><li>未被切片覆盖的位置填0。</li></ul></td>
      <td>与dy一致</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **返回值**：

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 291px">
  <col style="width: 135px">
  <col style="width: 724px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>dy、out存在空指针。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>dy或out的数据类型不在支持的范围之内。</td>
    </tr>
  </tbody></table>

## aclnnStridedSliceGrad

- **参数说明**：

  <table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 184px">
  <col style="width: 134px">
  <col style="width: 832px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnStridedSliceGradGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody></table>

- **返回值**：

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性计算：
  - aclnnStridedSliceGrad默认确定性实现。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_strided_slice_grad.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // 固定写法，AscendCL 初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 申请 device 侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 将 host 数据拷贝到 device
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    // 计算连续 tensor 的 strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    // 创建 aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1.（固定写法）device/stream 初始化，参考 AscendCL 对外接口列表
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出
    //
    // 场景说明：
    //   正向 StridedSlice 从 shape=[3,4,5] 的张量中切出 [0:2, 1:3, 2:4]（步长全1），
    //   正向输出 shape = [2, 2, 2]。
    //   本反向算子将 dy（shape=[2,2,2]）中的梯度散射回 output（shape=[3,4,5]），
    //   未被切片覆盖的位置填 0。
    //
    // 参数：
    //   shape   = [3, 4, 5]   — 原始正向输入的 shape，即 output 的 shape
    //   begin   = [0, 1, 2]
    //   end     = [2, 3, 4]
    //   strides = [1, 1, 1]
    //   mask 全 0

    std::vector<int64_t> shapeData = {3, 4, 5};
    std::vector<int64_t> beginData = {0, 1, 2};
    std::vector<int64_t> endData = {2, 3, 4};
    std::vector<int64_t> stridesData = {1, 1, 1};

    std::vector<int64_t> dyShape = {2, 2, 2};
    std::vector<int64_t> outputShape = {3, 4, 5};

    // dy 梯度数据（float，全 1.0）
    std::vector<float> dyHostData(GetShapeSize(dyShape), 1.0f);
    // output 初始化为 0
    std::vector<float> outputHostData(GetShapeSize(outputShape), 0.0f);

    void* dyDeviceAddr = nullptr;
    void* outputDeviceAddr = nullptr;
    aclTensor* dy = nullptr;
    aclTensor* output = nullptr;

    // 创建 dy aclTensor
    ret = CreateAclTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dy);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 创建 output aclTensor
    ret = CreateAclTensor(outputHostData, outputShape, &outputDeviceAddr, aclDataType::ACL_FLOAT, &output);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 创建值依赖输入（aclIntArray）
    aclIntArray* shape = aclCreateIntArray(shapeData.data(), shapeData.size());
    aclIntArray* begin = aclCreateIntArray(beginData.data(), beginData.size());
    aclIntArray* end = aclCreateIntArray(endData.data(), endData.size());
    aclIntArray* strides = aclCreateIntArray(stridesData.data(), stridesData.size());
    CHECK_RET(shape != nullptr && begin != nullptr && end != nullptr && strides != nullptr,
              LOG_PRINT("aclCreateIntArray failed.\n");
              return -1);

    // mask 参数（全 0 表示不启用任何特殊切片语义）
    int64_t beginMask = 0;
    int64_t endMask = 0;
    int64_t ellipsisMask = 0;
    int64_t newAxisMask = 0;
    int64_t shrinkAxisMask = 0;

    // 3. 调用 CANN 算子库 API（两段式接口）
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // 调用 aclnnStridedSliceGrad 第一段接口
    ret = aclnnStridedSliceGradGetWorkspaceSize(shape, begin, end, strides, dy, beginMask, endMask, ellipsisMask,
                                                newAxisMask, shrinkAxisMask, output, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnStridedSliceGradGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    // 根据第一段接口计算出的 workspaceSize 申请 device 内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 调用 aclnnStridedSliceGrad 第二段接口
    ret = aclnnStridedSliceGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnStridedSliceGrad failed. ERROR: %d\n", ret); return ret);

    // 4.（固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 将结果从 device 侧拷贝回 host 侧并打印
    auto size = GetShapeSize(outputShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(float), outputDeviceAddr, size * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }

    // 6. 释放 aclIntArray 和 aclTensor
    aclDestroyIntArray(shape);
    aclDestroyIntArray(begin);
    aclDestroyIntArray(end);
    aclDestroyIntArray(strides);
    aclDestroyTensor(dy);
    aclDestroyTensor(output);

    // 7. 释放 Device 资源
    aclrtFree(dyDeviceAddr);
    aclrtFree(outputDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```

## 3. examples/ 调用示例（全文）

### aclnn 调用示例（arch35）: `examples/arch35/test_aclnn_strided_slice_grad.cpp`

> 源文件: https://raw.githubusercontent.com/hicann/ops-math/master/conversion/strided_slice_grad/examples/arch35/test_aclnn_strided_slice_grad.cpp

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_strided_slice_grad.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // 固定写法，AscendCL 初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 申请 device 侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 将 host 数据拷贝到 device
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    // 计算连续 tensor 的 strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    // 创建 aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1.（固定写法）device/stream 初始化，参考 AscendCL 对外接口列表
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出
    //
    // 场景说明：
    //   正向 StridedSlice 从 shape=[3,4,5] 的张量中切出 [0:2, 1:3, 2:4]（步长全1），
    //   正向输出 shape = [2, 2, 2]。
    //   本反向算子将 dy（shape=[2,2,2]）中的梯度散射回 output（shape=[3,4,5]），
    //   未被切片覆盖的位置填 0。
    //
    // 参数：
    //   shape   = [3, 4, 5]   — 原始正向输入的 shape，即 output 的 shape
    //   begin   = [0, 1, 2]
    //   end     = [2, 3, 4]
    //   strides = [1, 1, 1]
    //   mask 全 0

    std::vector<int64_t> shapeData = {3, 4, 5};
    std::vector<int64_t> beginData = {0, 1, 2};
    std::vector<int64_t> endData = {2, 3, 4};
    std::vector<int64_t> stridesData = {1, 1, 1};

    std::vector<int64_t> dyShape = {2, 2, 2};
    std::vector<int64_t> outputShape = {3, 4, 5};

    // dy 梯度数据（float，全 1.0）
    std::vector<float> dyHostData(GetShapeSize(dyShape), 1.0f);
    // output 初始化为 0
    std::vector<float> outputHostData(GetShapeSize(outputShape), 0.0f);

    void* dyDeviceAddr = nullptr;
    void* outputDeviceAddr = nullptr;
    aclTensor* dy = nullptr;
    aclTensor* output = nullptr;

    // 创建 dy aclTensor
    ret = CreateAclTensor(dyHostData, dyShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dy);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 创建 output aclTensor
    ret = CreateAclTensor(outputHostData, outputShape, &outputDeviceAddr, aclDataType::ACL_FLOAT, &output);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 创建值依赖输入（aclIntArray）
    aclIntArray* shape = aclCreateIntArray(shapeData.data(), shapeData.size());
    aclIntArray* begin = aclCreateIntArray(beginData.data(), beginData.size());
    aclIntArray* end = aclCreateIntArray(endData.data(), endData.size());
    aclIntArray* strides = aclCreateIntArray(stridesData.data(), stridesData.size());
    CHECK_RET(shape != nullptr && begin != nullptr && end != nullptr && strides != nullptr,
              LOG_PRINT("aclCreateIntArray failed.\n");
              return -1);

    // mask 参数（全 0 表示不启用任何特殊切片语义）
    int64_t beginMask = 0;
    int64_t endMask = 0;
    int64_t ellipsisMask = 0;
    int64_t newAxisMask = 0;
    int64_t shrinkAxisMask = 0;

    // 3. 调用 CANN 算子库 API（两段式接口）
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // 调用 aclnnStridedSliceGrad 第一段接口
    ret = aclnnStridedSliceGradGetWorkspaceSize(shape, begin, end, strides, dy, beginMask, endMask, ellipsisMask,
                                                newAxisMask, shrinkAxisMask, output, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnStridedSliceGradGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    // 根据第一段接口计算出的 workspaceSize 申请 device 内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 调用 aclnnStridedSliceGrad 第二段接口
    ret = aclnnStridedSliceGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnStridedSliceGrad failed. ERROR: %d\n", ret); return ret);

    // 4.（固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 将结果从 device 侧拷贝回 host 侧并打印
    auto size = GetShapeSize(outputShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(float), outputDeviceAddr, size * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }

    // 6. 释放 aclIntArray 和 aclTensor
    aclDestroyIntArray(shape);
    aclDestroyIntArray(begin);
    aclDestroyIntArray(end);
    aclDestroyIntArray(strides);
    aclDestroyTensor(dy);
    aclDestroyTensor(output);

    // 7. 释放 Device 资源
    aclrtFree(dyDeviceAddr);
    aclrtFree(outputDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```

### 图模式（GE IR）调用示例: `examples/test_geir_strided_slice_grad.cpp`

> 源文件: https://raw.githubusercontent.com/hicann/ops-math/master/conversion/strided_slice_grad/examples/test_geir_strided_slice_grad.cpp

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <fstream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include "assert.h"

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"
#include "../op_graph/strided_slice_grad_proto.h"

#define FAILED -1
#define SUCCESS 0
#define DEFAULT_DATA_SIZE 4
#define GEN_ONES_DATA_FLOAT32_GENERATOR(ORIG_VAL, IDX) ORIG_VAL + (IDX % 3) * 0.4f

using namespace ge;
using std::map;
using std::string;
using std::vector;

#define ADD_INPUT(inputIndex, inputName, inputDtype, inputShape)                                                    \
    do {                                                                                                            \
        std::string name##inputIndex = "placeholder" + std::to_string(inputIndex);                                  \
        auto placeholder##inputIndex = op::Data(name##inputIndex.c_str()).set_attr_index(0);                        \
        TensorDesc placeholder##inputIndex##_desc = TensorDesc(ge::Shape(inputShape), FORMAT_ND, inputDtype);       \
        placeholder##inputIndex##_desc.SetPlacement(ge::kPlacementHost);                                            \
        placeholder##inputIndex##_desc.SetFormat(FORMAT_ND);                                                        \
        Tensor tensor_placeholder##inputIndex;                                                                      \
        ret = GenOnesDataFloat32(inputShape, tensor_placeholder##inputIndex, placeholder##inputIndex##_desc, 2.3f); \
        if (ret != SUCCESS) {                                                                                       \
            LOG_PRINT("%s - ERROR - [STRIDED_SLICE_GRAD_GE_IR]: Generate input data failed\n", GetTime().c_str());  \
            return FAILED;                                                                                          \
        }                                                                                                           \
        placeholder##inputIndex.update_input_desc_x(placeholder##inputIndex##_desc);                                \
        graph.AddOp(placeholder##inputIndex);                                                                       \
        input.push_back(tensor_placeholder##inputIndex);                                                            \
        stridedSliceGradOps.set_input_##inputName(placeholder##inputIndex);                                         \
        inputs.push_back(placeholder##inputIndex);                                                                  \
    } while (0)

#define ADD_CONST_INPUT(inputIndex, inputName, inputDtype, inputShape, value)                                         \
    do {                                                                                                              \
        vector<int64_t> placeholder##inputIndex##_shape = inputShape;                                                 \
        auto placeholder##inputIndex = op::Const("placeholder" + inputIndex);                                         \
        TensorDesc placeholder##inputIndex##_desc = TensorDesc(ge::Shape(placeholder##inputIndex##_shape), FORMAT_ND, \
                                                               inputDtype);                                           \
        placeholder##inputIndex##_desc.SetPlacement(ge::kPlacementHost);                                              \
        placeholder##inputIndex##_desc.SetFormat(FORMAT_ND);                                                          \
        Tensor tensor_placeholder##inputIndex;                                                                        \
        ret = GenOnesData(placeholder##inputIndex##_shape, tensor_placeholder##inputIndex,                            \
                          placeholder##inputIndex##_desc, inputDtype, value);                                         \
        if (ret != SUCCESS) {                                                                                         \
            LOG_PRINT("%s - ERROR - [STRIDED_SLICE_GRAD_GE_IR]: Generate const input data failed\n",                  \
                      GetTime().c_str());                                                                             \
            return FAILED;                                                                                            \
        }                                                                                                             \
        placeholder##inputIndex.SetAttr("value", tensor_placeholder##inputIndex);                                     \
        placeholder##inputIndex.update_output_desc_y(placeholder##inputIndex##_desc);                                 \
        graph.AddOp(placeholder##inputIndex);                                                                         \
        stridedSliceGradOps.set_input_##inputName(placeholder##inputIndex);                                           \
        stridedSliceGradOps.update_input_desc_##inputName(placeholder##inputIndex##_desc);                            \
        inputs.push_back(placeholder##inputIndex);                                                                    \
    } while (0)

#define ADD_OUTPUT(outputIndex, outputName, outputDtype, outputShape)                                           \
    do {                                                                                                        \
        TensorDesc outputName##outputIndex##_desc = TensorDesc(ge::Shape(outputShape), FORMAT_ND, outputDtype); \
        stridedSliceGradOps.update_output_desc_##outputName(outputName##outputIndex##_desc);                    \
    } while (0)

#define ADD_INPUT_ATTR(attrName, attrValue) stridedSliceGradOps.set_attr_##attrName(attrValue)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

uint32_t GetDataTypeSize(DataType dt)
{
    if (dt == ge::DT_FLOAT)
        return 4;
    if (dt == ge::DT_FLOAT16)
        return 2;
    if (dt == ge::DT_BF16)
        return 2;
    return 4;
}

int32_t GenOnesDataFloat32(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc, float value)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * 4;
    float* pData = new (std::nothrow) float[size];
    for (size_t i = 0; i < size; ++i) {
        // make data meaningful
        pData[i] = GEN_ONES_DATA_FLOAT32_GENERATOR(value, i);
    }
    input_tensor = Tensor(input_tensor_desc, (uint8_t*)pData, data_len);
    return SUCCESS;
}

int32_t GenOnesData(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc, DataType data_type,
                    int value)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * GetDataTypeSize(data_type);
    int32_t* pData = new (std::nothrow) int32_t[data_len];
    for (uint32_t i = 0; i < size; ++i) {
        *(pData + i) = value;
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t*>(pData), data_len);
    return SUCCESS;
}

int32_t WriteDataToFile(string bin_file, uint64_t data_size, uint8_t* inputData)
{
    FILE* fp = fopen(bin_file.c_str(), "wb");
    if (fp == nullptr) {
        return FAILED;
    }
    size_t written = fwrite(inputData, 1, data_size, fp);
    fclose(fp);
    if (written != data_size) {
        return FAILED;
    }
    return SUCCESS;
}

int CreateOppInGraph(DataType inDtype, std::vector<ge::Tensor>& input, std::vector<Operator>& inputs,
                     std::vector<Operator>& outputs, Graph& graph)
{
    Status ret = SUCCESS;
    // 自定义代码：添加单算子定义到图中
    auto stridedSliceGradOps = op::StridedSliceGrad("test_geir_strided_slice_grad");
    // 输入shape
    std::vector<int64_t> constShape = {1};
    std::vector<int64_t> dyShape = {79};
    // 输出shape
    std::vector<int64_t> outShape = {79};
    DataType constDtype = DT_INT32;

    ADD_CONST_INPUT(1, shape, constDtype, constShape, 79);
    ADD_CONST_INPUT(2, begin, constDtype, constShape, 0);
    ADD_CONST_INPUT(3, end, constDtype, constShape, 58);
    ADD_CONST_INPUT(4, strides, constDtype, constShape, 1);
    ADD_INPUT(5, dy, inDtype, dyShape);

    // 添加必选属性
    ADD_INPUT_ATTR(begin_mask, 0);
    ADD_INPUT_ATTR(end_mask, 1);
    ADD_INPUT_ATTR(ellipsis_mask, 1);
    ADD_INPUT_ATTR(new_axis_mask, 0);
    ADD_INPUT_ATTR(shrink_axis_mask, 0);
    // 添加输出
    ADD_OUTPUT(1, output, inDtype, outShape);

    outputs.push_back(stridedSliceGradOps);
    // 添加完毕
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    const char* graph_name = "tc_ge_irrun_test";
    Graph graph(graph_name);
    std::vector<ge::Tensor> input;

    LOG_PRINT("%s - INFO - [STRIDED_SLICE_GRAD_GE_IR]: Start to initialize ge using ge global options\n",
              GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [STRIDED_SLICE_GRAD_GE_IR]: Initialize ge using ge global options failed\n",
                  GetTime().c_str());
        return FAILED;
    }
    LOG_PRINT("%s - INFO - [STRIDED_SLICE_GRAD_GE_IR]: Initialize ge using ge global options success\n",
              GetTime().c_str());

    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    LOG_PRINT("argv[1] = %s\n", argv[1]);
    DataType inDtype = DT_FLOAT;
    ret = CreateOppInGraph(inDtype, input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [STRIDED_SLICE_GRAD_GE_IR]: Create ir session using build options failed\n",
                  GetTime().c_str());
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options = {

    };
    LOG_PRINT("%s - INFO - [STRIDED_SLICE_GRAD_GE_IR]: Start to create ir session using build options\n",
              GetTime().c_str());
    ge::Session* session = new Session(build_options);

    if (session == nullptr) {
        LOG_PRINT("%s - ERROR - [STRIDED_SLICE_GRAD_GE_IR]: Create ir session using build options failed\n",
                  GetTime().c_str());
        return FAILED;
    }
    LOG_PRINT("%s - INFO - [STRIDED_SLICE_GRAD_GE_IR]: Create ir session using build options success\n",
              GetTime().c_str());
    LOG_PRINT("%s - INFO - [STRIDED_SLICE_GRAD_GE_IR]: Start to add compute graph to ir session\n", GetTime().c_str());

    std::map<AscendString, AscendString> graph_options = {

    };
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);

    LOG_PRINT("%s - INFO - [STRIDED_SLICE_GRAD_GE_IR]: Session add ir compute graph to ir session success\n",
              GetTime().c_str());
    LOG_PRINT("%s - INFO - [STRIDED_SLICE_GRAD_GE_IR]: dump graph to txt\n", GetTime().c_str());
    std::string file_path = "./dump";
    aclgrphDumpGraph(graph, file_path.c_str(), file_path.length());
    LOG_PRINT("%s - INFO - [STRIDED_SLICE_GRAD_GE_IR]: Start to run ir compute graph\n", GetTime().c_str());
    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [STRIDED_SLICE_GRAD_GE_IR]: Run graph failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }
    LOG_PRINT("%s - INFO - [STRIDED_SLICE_GRAD_GE_IR]: Session run ir compute graph success\n", GetTime().c_str());

    int input_num = input.size();
    for (int i = 0; i < input_num; i++) {
        LOG_PRINT("input %d dtype: %d\n", i, static_cast<int>(input[i].GetTensorDesc().GetDataType()));
        string input_file = "./tc_ge_irrun_test_0008_npu_input_" + std::to_string(i) + ".bin";
        uint8_t* input_data_i = input[i].GetData();
        int64_t input_shape = input[i].GetTensorDesc().GetShape().GetShapeSize();
        LOG_PRINT("input %d shape size: %ld\n", i, input_shape);
        uint32_t data_size = input_shape * GetDataTypeSize(input[i].GetTensorDesc().GetDataType());
        WriteDataToFile((const char*)input_file.c_str(), data_size, input_data_i);
    }

    int output_num = output.size();
    for (int i = 0; i < output_num; i++) {
        LOG_PRINT("output %d dtype: %d\n", i, static_cast<int>(output[i].GetTensorDesc().GetDataType()));
        string output_file = "./tc_ge_irrun_test_0008_npu_output_" + std::to_string(i) + ".bin";
        uint8_t* output_data_i = output[i].GetData();
        int64_t output_shape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        LOG_PRINT("output %d shape size: %ld\n", i, output_shape);
        uint32_t data_size = output_shape * GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
        WriteDataToFile((const char*)output_file.c_str(), data_size, output_data_i);
        float* resultData = (float*)output_data_i;
        for (int64_t j = 0; j < output_shape; j++) {
            LOG_PRINT("result[%ld] is: %f\n", j, resultData[j]);
        }
    }

    ge::AscendString error_msg = ge::GEGetErrorMsgV2();
    std::string error_str(error_msg.GetString());
    LOG_PRINT("Error message: %s\n", error_str.c_str());
    ge::AscendString warning_msg = ge::GEGetWarningMsgV2();
    std::string warning_str(warning_msg.GetString());
    LOG_PRINT("Warning message: %s\n", warning_str.c_str());
    LOG_PRINT("%s - INFO - [STRIDED_SLICE_GRAD_GE_IR]: Start to finalize ir graph session\n", GetTime().c_str());
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [STRIDED_SLICE_GRAD_GE_IR]: Finalize ir graph session failed\n", GetTime().c_str());
        return FAILED;
    }
    LOG_PRINT("%s - INFO - [STRIDED_SLICE_GRAD_GE_IR]: Finalize ir graph session success\n", GetTime().c_str());
    return SUCCESS;
}
```
