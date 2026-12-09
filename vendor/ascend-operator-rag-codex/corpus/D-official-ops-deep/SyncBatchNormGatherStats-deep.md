# SyncBatchNormGatherStats — 官方开源仓深度文档

- 算子: SyncBatchNormGatherStats
- 仓库路径: ops-nn/norm/sync_batch_norm_gather_stats
- 来源（官方仓）: https://gitcode.com/cann/ops-nn/tree/master/norm/sync_batch_norm_gather_stats
- 来源（抓取镜像）: https://github.com/hicann/ops-nn/tree/master/norm/sync_batch_norm_gather_stats
- 抓取日期: 2026-12-07
- 来源类型: 官方开源仓

---

## 1. 算子目录文件结构

```text
norm/sync_batch_norm_gather_stats/
CMakeLists.txt (1309 B)
README.md (4606 B)
README_en.md (4949 B)
docs/
  aclnnSyncBatchNormGatherStats.md (17112 B)
  aclnnSyncBatchNormGatherStats_en.md (18038 B)
examples/
  test_aclnn_sync_batch_norm_gather_stats.cpp (8975 B)
  test_geir_sync_batch_norm_gather_stats.cpp (17497 B)
op_api/
  aclnn_sync_batch_norm_gather_stats.cpp (15040 B)
  aclnn_sync_batch_norm_gather_stats.h (2017 B)
  sync_batch_norm_gather_stats.cpp (3017 B)
  sync_batch_norm_gather_stats.h (1305 B)
op_graph/
  CMakeLists.txt (983 B)
  fusion_pass/
    .gitkeep (0 B)
  sync_batch_norm_gather_stats_graph_infer.cpp (1803 B)
  sync_batch_norm_gather_stats_proto.h (4015 B)
op_host/
  arch35/
    sync_batch_norm_gather_stats_tiling_arch35.cpp (36123 B)
    sync_batch_norm_gather_stats_tiling_arch35.h (6049 B)
  config/
    ascend350/
      sync_batch_norm_gather_stats_binary.json (7530 B)
    ascend950/
      sync_batch_norm_gather_stats_binary.json (7530 B)
    ascend960dt/
      sync_batch_norm_gather_stats_binary.json (7530 B)
    ascend960pr/
      sync_batch_norm_gather_stats_binary.json (7530 B)
  sync_batch_norm_gather_stats_def.cpp (4395 B)
  sync_batch_norm_gather_stats_infershape.cpp (6636 B)
op_kernel/
  arch35/
    sync_batch_norm_gather_stats_n_full_load.h (18302 B)
    sync_batch_norm_gather_stats_n_not_full_load.h (28743 B)
    sync_batch_norm_gather_stats_struct.h (2055 B)
  sync_batch_norm_gather_stats_apt.cpp (2797 B)
tests/
  CMakeLists.txt (1155 B)
  st/
    arch35/
      ttk_kernel_sync_batch_norm_gather_stats_st.csv (32156 B)
  ut/
    CMakeLists.txt (1155 B)
    op_api/
      CMakeLists.txt (1084 B)
      test_aclnn_sync_batch_norm_gather_stats.cpp (12908 B)
    op_host/
      CMakeLists.txt (1199 B)
      arch35/
        test_sync_batch_norm_gather_stats_tiling.cpp (36748 B)
      test_sync_batch_norm_gather_stats_infershape.cpp (30979 B)
    op_kernel/
      CMakeLists.txt (1005 B)
      sync_batch_norm_gather_stats_tiling_def.h (2050 B)
      test_sync_batch_norm_gather_stats_apt.cpp (6803 B)
```

## 2. aclnn API 文档（全文）: aclnnSyncBatchNormGatherStats 接口文档

> 源文件: https://raw.githubusercontent.com/hicann/ops-nn/master/norm/sync_batch_norm_gather_stats/docs/aclnnSyncBatchNormGatherStats.md

# aclnnSyncBatchNormGatherStats

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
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

- 接口功能：
收集所有device的均值和方差，更新全局的均值和方差。

- 计算公式：

  $$
  batchMean = \frac{\sum^N_{i=0}{totalSum[i]}}{\sum^N_{i=0}{sampleCount[i]}}
  $$

  $$
  batchVar = \frac{\sum^N_{i=0}{totalSquareSum[i]}}{\sum^N_{i=0}{sampleCount[i]}} - batchMean^2
  $$

  $$
  batchInvstd = \frac{1}{\sqrt{batchVar + ε}}
  $$

  $$
  runningMean = runningMean*(1-momentum) + momentum*batchMean
  $$

  $$
  runningVar = runningVar*(1-momentum) + momentum*(batchVar*   \frac{\sum^N_{i=0}
  {sampleCount[i]}}{\sum^N_{i=0}{sampleCount[i]}-1})
  $$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnSyncBatchNormGatherStatsGetWorkspaceSize”接口获取入参并根据计算流程计算所需workspace大小，再调用“aclnnSyncBatchNormGatherStats”接口执行计算。

```Cpp
aclnnStatus aclnnSyncBatchNormGatherStatsGetWorkspaceSize(
  const aclTensor   *totalSum,
  const aclTensor   *totalSquareSum,
  const aclTensor   *sampleCount,
  aclTensor         *mean,
  aclTensor         *variance,
  float              momentum,
  float              eps,
  aclTensor         *batchMean,
  aclTensor         *batchInvstd,
  uint64_t          *workspaceSize,
  aclOpExecutor     **executor)
```

```Cpp
aclnnStatus aclnnSyncBatchNormGatherStats(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnSyncBatchNormGatherStatsGetWorkspaceSize

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 170px">
  <col style="width: 120px">
  <col style="width: 271px">
  <col style="width: 330px">
  <col style="width: 223px">
  <col style="width: 101px">
  <col style="width: 190px">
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
    <th>维度(shape)</th>
    <th>非连续Tensor</th>
  </tr></thead>
    <tbody>
    <tr>
      <td>totalSum（aclTensor*）</td>
      <td>输入</td>
      <td>表示各设备的通道特征和，对应公式中的totalSum。</td>
      <td>第一维必须大于0。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>totalSquareSum（aclTensor*）</td>
      <td>输入</td>
      <td>表示各设备的通道特征平方，对应公式中的totalSquareSum。</td>
      <td><ul><li>第一维必须大于0。</li><li>shape和数据类型与totalSum的shape和数据类型保持一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>sampleCount（aclTensor*）</td>
      <td>输入</td>
      <td>表示各设备的样本计数，对应公式中的sampleCount。</td>
      <td><ul><li>第一维必须大于0。</li><li>shape与totalSum的第一维一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT、INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>mean（aclTensor*）</td>
      <td>输入</td>
      <td>表示计算过程中的均值，对应公式中的runningMean。</td>
      <td><ul><li>支持空Tensor。</li><li>shape与totalSum的第二维一致。</li><li>数据类型与totalSum的数据类型保持一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>variance（aclTensor*）</td>
      <td>输入</td>
      <td>表示计算过程中的方差，对应公式中的runningVar。</td>
      <td><ul><li>支持空Tensor。</li><li>shape与totalSum的第二维一致。</li><li>数据类型与totalSum的数据类型保持一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>momentum（float）</td>
      <td>输入</td>
      <td>runningMean和runningVar的指数平滑参数。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>eps（float）</td>
      <td>输入</td>
      <td>用于防止产生除0的偏移。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>batchMean（aclTensor*）</td>
      <td>输出</td>
      <td>表示全局批均值，对应公式中的batchMean。</td>
      <td><ul><li>shape与totalSum的第二维一致。</li><li>数据类型与batchInvstd的数据类型保持一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>batchInvstd（aclTensor*）</td>
      <td>输出</td>
      <td>表示标准差倒数，对应公式中的batchInvstd。</td>
      <td><ul><li>shape与totalSum的第二维一致。</li><li>数据类型与batchMean的数据类型保持一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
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
    </tbody>
    </table>

  <!-- npu="A3,910b" id7 -->
  - <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：参数`totalSum`、`totalSquareSum`、`sampleCount`、`mean`、`variance`、`batchMean`、`batchInvstd`的数据类型不支持BFLOAT16。
  <!-- end id7 -->

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed;width: 1170px"><colgroup>
  <col style="width: 268px">
  <col style="width: 140px">
  <col style="width: 762px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>传入的totalSum，totalSquareSum，sampleCount，mean，variance，batchMean，batchInvstd是空指针。</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>输入totalSum，totalSquareSum，sampleCount，mean，variance，batchMean，batchInvstd的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>输入totalSum，totalSquareSum，mean，variance，batchMean，batchInvstd的数据类型不满足约束。</td>
    </tr>
    <tr>
      <td>输入totalSum，totalSquareSum，sampleCount，mean，variance，batchMean，batchInvstd的shape不在支持的范围之内。</td>
    </tr>
  </tbody></table>

## aclnnSyncBatchNormGatherStats

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnSyncBatchNormGatherStatsGetWorkspaceSize获取。</td>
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
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性计算：
  - aclnnSyncBatchNormGatherStats默认确定性实现。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_sync_batch_norm_gather_stats.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // 固定写法，资源初始化
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); aclFinalize(); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS,
      LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
      aclrtResetDevice(deviceId); aclFinalize(); return ret);
  return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // 调用aclrtMalloc申请device侧内存
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // 调用aclrtMemcpy将host侧数据复制到device侧内存上
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // 计算连续tensor的strides
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // 调用aclCreateTensor接口创建aclTensor
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. （固定写法）device/stream初始化，参考acl API手册
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  std::vector<int64_t> totalSumShape = {1, 2};
  std::vector<int64_t> totalSquareSumShape = {1, 2};
  std::vector<int64_t> sampleCountShape = {1};
  std::vector<int64_t> meanShape = {2};
  std::vector<int64_t> varShape = {2};
  std::vector<int64_t> batchMeanShape = {2};
  std::vector<int64_t> batchInvstdShape = {2};
  void* totalSumDeviceAddr = nullptr;
  void* totalSquareSumDeviceAddr = nullptr;
  void* sampleCountDeviceAddr = nullptr;
  void* meanDeviceAddr = nullptr;
  void* varDeviceAddr = nullptr;
  void* batchMeanDeviceAddr = nullptr;
  void* batchInvstdDeviceAddr = nullptr;
  aclTensor* totalSum = nullptr;
  aclTensor* totalSquareSum = nullptr;
  aclTensor* sampleCount = nullptr;
  aclTensor* mean = nullptr;
  aclTensor* var = nullptr;
  aclTensor* batchMean = nullptr;
  aclTensor* batchInvstd = nullptr;
  std::vector<float> totalSumData = {300, 400};
  std::vector<float> totalSquareSumData = {300, 400};
  std::vector<int32_t> sampleCountData = {400};
  std::vector<float> meanData = {400, 400};
  std::vector<float> varData = {400, 400};
  std::vector<float> batchMeanData = {0, 0};
  std::vector<float> batchInvstdData = {0, 0};
  float momentum = 1e-1;
  float eps = 1e-5;
  // 创建input totalSum aclTensor
  ret = CreateAclTensor(totalSumData, totalSumShape, &totalSumDeviceAddr, aclDataType::ACL_FLOAT, &totalSum);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建input totalSquareSum aclTensor
  ret = CreateAclTensor(totalSquareSumData, totalSquareSumShape, &totalSquareSumDeviceAddr, aclDataType::ACL_FLOAT, &totalSquareSum);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建input sampleCount aclTensor
  ret = CreateAclTensor(sampleCountData, sampleCountShape, &sampleCountDeviceAddr, aclDataType::ACL_INT32, &sampleCount);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建input meanData aclTensor
  ret = CreateAclTensor(meanData, meanShape, &meanDeviceAddr, aclDataType::ACL_FLOAT, &mean);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建input varData aclTensor
  ret = CreateAclTensor(varData, varShape, &varDeviceAddr, aclDataType::ACL_FLOAT, &var);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建input batchMeanData aclTensor
  ret = CreateAclTensor(batchMeanData, batchMeanShape, &batchMeanDeviceAddr, aclDataType::ACL_FLOAT, &batchMean);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建input batchInvstdData aclTensor
  ret = CreateAclTensor(batchInvstdData, batchInvstdShape, &batchInvstdDeviceAddr, aclDataType::ACL_FLOAT, &batchInvstd);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用CANN算子库API，需要修改为具体的API名称
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;

  // 调用aclnnSyncBatchNormGatherStats第一段接口
  ret = aclnnSyncBatchNormGatherStatsGetWorkspaceSize(totalSum, totalSquareSum, sampleCount, mean, var, momentum, eps, batchMean, batchInvstd, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSyncBatchNormGatherStatsGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }

  // 调用aclnnSyncBatchNormGatherStats第二段接口
  ret = aclnnSyncBatchNormGatherStats(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSyncBatchNormGatherStats failed. ERROR: %d\n", ret); return ret);

  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值，将device侧内存上的结果复制至host侧，需要根据具体API的接口定义修改
  auto size = GetShapeSize(batchMeanShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), batchMeanDeviceAddr,
                          size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  // 6. 释放aclTensor，需要根据具体API的接口定义修改
  aclDestroyTensor(totalSum);
  aclDestroyTensor(totalSquareSum);
  aclDestroyTensor(sampleCount);
  aclDestroyTensor(mean);
  aclDestroyTensor(var);
  aclDestroyTensor(batchMean);
  aclDestroyTensor(batchInvstd);
  // 7.释放device资源，需要根据具体API的接口定义修改
  aclrtFree(totalSumDeviceAddr);
  aclrtFree(totalSquareSumDeviceAddr);
  aclrtFree(sampleCountDeviceAddr);
  aclrtFree(meanDeviceAddr);
  aclrtFree(varDeviceAddr);
  aclrtFree(batchMeanDeviceAddr);
  aclrtFree(batchInvstdDeviceAddr);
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

### aclnn 调用示例: `examples/test_aclnn_sync_batch_norm_gather_stats.cpp`

> 源文件: https://raw.githubusercontent.com/hicann/ops-nn/master/norm/sync_batch_norm_gather_stats/examples/test_aclnn_sync_batch_norm_gather_stats.cpp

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
#include "aclnnop/aclnn_sync_batch_norm_gather_stats.h"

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
    // 固定写法，资源初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); aclFinalize(); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); aclrtResetDevice(deviceId);
              aclFinalize(); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据复制到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    std::vector<int64_t> totalSumShape = {1, 2};
    std::vector<int64_t> totalSquareSumShape = {1, 2};
    std::vector<int64_t> sampleCountShape = {1};
    std::vector<int64_t> meanShape = {2};
    std::vector<int64_t> varShape = {2};
    std::vector<int64_t> batchMeanShape = {2};
    std::vector<int64_t> batchInvstdShape = {2};
    void* totalSumDeviceAddr = nullptr;
    void* totalSquareSumDeviceAddr = nullptr;
    void* sampleCountDeviceAddr = nullptr;
    void* meanDeviceAddr = nullptr;
    void* varDeviceAddr = nullptr;
    void* batchMeanDeviceAddr = nullptr;
    void* batchInvstdDeviceAddr = nullptr;
    aclTensor* totalSum = nullptr;
    aclTensor* totalSquareSum = nullptr;
    aclTensor* sampleCount = nullptr;
    aclTensor* mean = nullptr;
    aclTensor* var = nullptr;
    aclTensor* batchMean = nullptr;
    aclTensor* batchInvstd = nullptr;
    std::vector<float> totalSumData = {300, 400};
    std::vector<float> totalSquareSumData = {300, 400};
    std::vector<int32_t> sampleCountData = {400};
    std::vector<float> meanData = {400, 400};
    std::vector<float> varData = {400, 400};
    std::vector<float> batchMeanData = {0, 0};
    std::vector<float> batchInvstdData = {0, 0};
    float momentum = 1e-1;
    float eps = 1e-5;
    // 创建input totalSum aclTensor
    ret = CreateAclTensor(totalSumData, totalSumShape, &totalSumDeviceAddr, aclDataType::ACL_FLOAT, &totalSum);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建input totalSquareSum aclTensor
    ret = CreateAclTensor(totalSquareSumData, totalSquareSumShape, &totalSquareSumDeviceAddr, aclDataType::ACL_FLOAT,
                          &totalSquareSum);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建input sampleCount aclTensor
    ret = CreateAclTensor(sampleCountData, sampleCountShape, &sampleCountDeviceAddr, aclDataType::ACL_INT32,
                          &sampleCount);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建input meanData aclTensor
    ret = CreateAclTensor(meanData, meanShape, &meanDeviceAddr, aclDataType::ACL_FLOAT, &mean);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建input varData aclTensor
    ret = CreateAclTensor(varData, varShape, &varDeviceAddr, aclDataType::ACL_FLOAT, &var);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建input batchMeanData aclTensor
    ret = CreateAclTensor(batchMeanData, batchMeanShape, &batchMeanDeviceAddr, aclDataType::ACL_FLOAT, &batchMean);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建input batchInvstdData aclTensor
    ret = CreateAclTensor(batchInvstdData, batchInvstdShape, &batchInvstdDeviceAddr, aclDataType::ACL_FLOAT,
                          &batchInvstd);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API，需要修改为具体的API名称
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    // 调用aclnnSyncBatchNormGatherStats第一段接口
    ret = aclnnSyncBatchNormGatherStatsGetWorkspaceSize(totalSum, totalSquareSum, sampleCount, mean, var, momentum, eps,
                                                        batchMean, batchInvstd, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSyncBatchNormGatherStatsGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 调用aclnnSyncBatchNormGatherStats第二段接口
    ret = aclnnSyncBatchNormGatherStats(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSyncBatchNormGatherStats failed. ERROR: %d\n", ret); return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出的值，将device侧内存上的结果复制至host侧，需要根据具体API的接口定义修改
    auto size = GetShapeSize(batchMeanShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), batchMeanDeviceAddr,
                      size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }

    // 6. 释放aclTensor，需要根据具体API的接口定义修改
    aclDestroyTensor(totalSum);
    aclDestroyTensor(totalSquareSum);
    aclDestroyTensor(sampleCount);
    aclDestroyTensor(mean);
    aclDestroyTensor(var);
    aclDestroyTensor(batchMean);
    aclDestroyTensor(batchInvstd);
    // 7.释放device资源，需要根据具体API的接口定义修改
    aclrtFree(totalSumDeviceAddr);
    aclrtFree(totalSquareSumDeviceAddr);
    aclrtFree(sampleCountDeviceAddr);
    aclrtFree(meanDeviceAddr);
    aclrtFree(varDeviceAddr);
    aclrtFree(batchMeanDeviceAddr);
    aclrtFree(batchInvstdDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```

### 图模式（GE IR）调用示例: `examples/test_geir_sync_batch_norm_gather_stats.cpp`

> 源文件: https://raw.githubusercontent.com/hicann/ops-nn/master/norm/sync_batch_norm_gather_stats/examples/test_geir_sync_batch_norm_gather_stats.cpp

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

/*!
 * \file test_geir_sync_batch_norm_gather_stats.cpp
 * \brief
 */

#include <iostream>
#include <fstream>
#include <cerrno>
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
#include "../op_graph/sync_batch_norm_gather_stats_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

#define ADD_INPUT(inputIndex, inputName, inputDtype, inputShape)                                                   \
    vector<int64_t> placeholder##inputIndex##_shape = inputShape;                                                  \
    static_assert((inputIndex) >= 1, "input index starts from 1");                                                 \
    std::string placeholder##inputIndex##Name = "placeholder" + std::to_string(inputIndex);                        \
    auto placeholder##inputIndex = op::Data(placeholder##inputIndex##Name.c_str()).set_attr_index(inputIndex - 1); \
    TensorDesc placeholder##inputIndex##_desc = TensorDesc(ge::Shape(placeholder##inputIndex##_shape), FORMAT_ND,  \
                                                           inputDtype);                                            \
    placeholder##inputIndex##_desc.SetPlacement(ge::kPlacementHost);                                               \
    placeholder##inputIndex##_desc.SetFormat(FORMAT_ND);                                                           \
    Tensor tensor_placeholder##inputIndex;                                                                         \
    ret = GenOnesDataByDtype(placeholder##inputIndex##_shape, tensor_placeholder##inputIndex,                      \
                             placeholder##inputIndex##_desc, inputDtype, 2);                                       \
    if (ret != SUCCESS) {                                                                                          \
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());                             \
        return FAILED;                                                                                             \
    }                                                                                                              \
    placeholder##inputIndex.update_input_desc_x(placeholder##inputIndex##_desc);                                   \
    placeholder##inputIndex.update_output_desc_y(placeholder##inputIndex##_desc);                                  \
    input.push_back(tensor_placeholder##inputIndex);                                                               \
    graph.AddOp(placeholder##inputIndex);                                                                          \
    SyncBatchNormGatherStats_1.set_input_##inputName(placeholder##inputIndex);                                     \
    inputs.push_back(placeholder##inputIndex);

#define ADD_INPUT_ATTR(attrName, attrValue) SyncBatchNormGatherStats_1.set_attr_##attrName(attrValue);

#define ADD_CONST_INPUT(inputIndex, inputName, inputDtype, inputShape)                                                 \
    vector<int64_t> placeholder##inputIndex##_shape = inputShape;                                                      \
    auto placeholder##inputIndex = op::Const(("placeholder" + std::to_string(inputIndex)).c_str());                    \
    TensorDesc placeholder##inputIndex##_desc = TensorDesc(ge::Shape(placeholder##inputIndex##_shape), FORMAT_ND,      \
                                                           inputDtype);                                                \
    placeholder##inputIndex##_desc.SetPlacement(ge::kPlacementHost);                                                   \
    placeholder##inputIndex##_desc.SetFormat(FORMAT_ND);                                                               \
    Tensor tensor_placeholder##inputIndex;                                                                             \
    ret = GenOnesData(placeholder##inputIndex##_shape, tensor_placeholder##inputIndex, placeholder##inputIndex##_desc, \
                      inputDtype, 2);                                                                                  \
    if (ret != SUCCESS) {                                                                                              \
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());                                 \
        return FAILED;                                                                                                 \
    }                                                                                                                  \
    placeholder##inputIndex.SetAttr("value", tensor_placeholder##inputIndex);                                          \
    placeholder##inputIndex.update_output_desc_y(placeholder##inputIndex##_desc);                                      \
    graph.AddOp(placeholder##inputIndex);                                                                              \
    SyncBatchNormGatherStats_1.set_input_##inputName(placeholder##inputIndex);                                         \
    SyncBatchNormGatherStats_1.update_input_desc_##inputName(placeholder##inputIndex##_desc);                          \
    inputs.push_back(placeholder##inputIndex);

#define ADD_OUTPUT(outputIndex, outputName, outputDtype, outputShape)                                        \
    TensorDesc outputName##outputIndex##_desc_ = TensorDesc(ge::Shape(outputShape), FORMAT_ND, outputDtype); \
    SyncBatchNormGatherStats_1.update_output_desc_##outputName(outputName##outputIndex##_desc_);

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
    uint32_t dilation = 1;
    uint32_t oneByte = 1;
    uint32_t twoByte = 2;
    uint32_t fourByte = 4;
    uint32_t eightByte = 8;

    if (dt == ge::DT_FLOAT) {
        dilation = fourByte;
    } else if (dt == ge::DT_FLOAT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_BF16) {
        dilation = twoByte;
    } else if (dt == ge::DT_INT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_UINT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_INT32) {
        dilation = fourByte;
    } else if (dt == ge::DT_UINT32) {
        dilation = fourByte;
    } else if (dt == ge::DT_INT64) {
        dilation = eightByte;
    } else if (dt == ge::DT_UINT64) {
        dilation = eightByte;
    } else if (dt == ge::DT_INT8) {
        dilation = oneByte;
    }
    return dilation;
}

int32_t GenOnesDataFloat32(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc, float value)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t byteSizeFloat32 = 4;
    size_t data_len = size * byteSizeFloat32;
    float* pData = new (std::nothrow) float[size];

    for (size_t i = 0; i < size; ++i) {
        *(pData + i) = value;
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
    size_t data_len = size * GetDataTypeSize(data_type);
    int32_t* pData = new (std::nothrow) int32_t[data_len];
    for (uint32_t i = 0; i < size; ++i) {
        *(pData + i) = value;
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t*>(pData), data_len);
    return SUCCESS;
}

int32_t GenOnesDataByDtype(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc,
                           DataType data_type, int value)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    size_t data_len = size * GetDataTypeSize(data_type);
    uint8_t* pData = new (std::nothrow) uint8_t[data_len];
    if (pData == nullptr) {
        return FAILED;
    }
    for (size_t i = 0; i < size; ++i) {
        if (data_type == DT_FLOAT) {
            reinterpret_cast<float*>(pData)[i] = static_cast<float>(value);
        } else {
            reinterpret_cast<int32_t*>(pData)[i] = value;
        }
    }
    input_tensor = Tensor(input_tensor_desc, pData, data_len);
    return SUCCESS;
}

int32_t WriteDataToFile(string bin_file, uint64_t data_size, uint8_t* inputData)
{
    if (inputData == nullptr) {
        printf("dump data is null: %s\n", bin_file.c_str());
        return FAILED;
    }
    FILE* fp = fopen(bin_file.c_str(), "w");
    if (fp == nullptr) {
        printf("open dump file failed: %s, reason: %s\n", bin_file.c_str(), strerror(errno));
        return FAILED;
    }
    size_t written = fwrite(inputData, sizeof(uint8_t), data_size, fp);
    if (written != data_size) {
        printf("write dump file failed: %s, reason: %s\n", bin_file.c_str(), strerror(errno));
        (void)fclose(fp);
        return FAILED;
    }
    if (fclose(fp) != 0) {
        printf("close dump file failed: %s, reason: %s\n", bin_file.c_str(), strerror(errno));
        return FAILED;
    }
    return SUCCESS;
}

int CreateOppInGraph(DataType inDtype, std::vector<ge::Tensor>& input, std::vector<Operator>& inputs,
                     std::vector<Operator>& outputs, Graph& graph)
{
    Status ret = SUCCESS;
    // 自定义代码：添加单算子定义到图中
    auto SyncBatchNormGatherStats_1 = op::SyncBatchNormGatherStats("SyncBatchNormGatherStats_1");
    std::vector<int64_t> totalSumShape = {2, 128};
    std::vector<int64_t> totalSquareSumShape = {2, 128};
    std::vector<int64_t> sampleCountShape = {2};
    std::vector<int64_t> meanShape = {128};
    std::vector<int64_t> varianceShape = {128};

    std::vector<int64_t> batchMeanShape = {128};
    std::vector<int64_t> batchInvstdShape = {128};
    ADD_INPUT(1, total_sum, inDtype, totalSumShape);
    ADD_INPUT(2, total_square_sum, inDtype, totalSquareSumShape);
    ADD_INPUT(3, sample_count, DT_INT32, sampleCountShape);
    ADD_INPUT(4, mean, inDtype, meanShape);
    ADD_INPUT(5, variance, inDtype, varianceShape);
    ADD_OUTPUT(1, batch_mean, inDtype, batchMeanShape);
    ADD_OUTPUT(2, batch_invstd, inDtype, batchInvstdShape);
    ADD_OUTPUT(3, mean, inDtype, meanShape);
    ADD_OUTPUT(4, variance, inDtype, varianceShape);
    ADD_INPUT_ATTR(momentum, 0.001);
    ADD_INPUT_ATTR(eps, 0.001);
    outputs.push_back(SyncBatchNormGatherStats_1);
    // 添加完毕
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    bool dumpOk = true;
    const char* graph_name = "tc_ge_irrun_test";
    Graph graph(graph_name);
    std::vector<ge::Tensor> input;

    printf("%s - INFO - [XIR]: Start to initialize ge using ge global options\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge using ge global options failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge using ge global options success\n", GetTime().c_str());

    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    char* endptr;

    DataType inDtype = DT_FLOAT;

    std::cout << inDtype << std::endl;

    ret = CreateOppInGraph(inDtype, input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options = {

    };
    printf("%s - INFO - [XIR]: Start to create ir session using build options\n", GetTime().c_str());
    ge::Session* session = new Session(build_options);

    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Create ir session using build options success\n", GetTime().c_str());
    printf("%s - INFO - [XIR]: Start to add compute graph to ir session\n", GetTime().c_str());

    std::map<AscendString, AscendString> graph_options = {

    };
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Add graph to session failed\n", GetTime().c_str());
        delete session;
        ge::GEFinalize();
        return FAILED;
    }

    printf("%s - INFO - [XIR]: Session add ir compute graph to ir session success\n", GetTime().c_str());
    printf("%s - INFO - [XIR]: dump graph to txt\n", GetTime().c_str());
    std::string file_path = "./dump";
    aclgrphDumpGraph(graph, file_path.c_str(), file_path.length());
    printf("%s - INFO - [XIR]: Start to run ir compute graph\n", GetTime().c_str());
    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Run graph failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());

    int input_num = input.size();
    for (int i = 0; i < input_num; i++) {
        std::cout << "input " << i << " dtype :  " << input[i].GetTensorDesc().GetDataType() << std::endl;
        string input_file = "./tc_ge_irrun_test_0008_npu_input_" + std::to_string(i) + ".bin";
        uint8_t* input_data_i = input[i].GetData();
        int64_t input_shape = input[i].GetTensorDesc().GetShape().GetShapeSize();
        std::cout << "this is " << i << "th input, input shape size =" << input_shape << std::endl;
        uint32_t data_size = input_shape * GetDataTypeSize(input[i].GetTensorDesc().GetDataType());
        if (WriteDataToFile((const char*)input_file.c_str(), data_size, input_data_i) != SUCCESS) {
            printf("write dump file failed: %s\n", input_file.c_str());
            dumpOk = false;
        }
    }

    int output_num = output.size();
    for (int i = 0; i < output_num; i++) {
        std::cout << "output " << i << " dtype :  " << output[i].GetTensorDesc().GetDataType() << std::endl;
        string output_file = "./tc_ge_irrun_test_0008_npu_output_" + std::to_string(i) + ".bin";
        uint8_t* output_data_i = output[i].GetData();
        int64_t output_shape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        std::cout << "this is " << i << "th output, output shape size =" << output_shape << std::endl;
        uint32_t data_size = output_shape * GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
        if (WriteDataToFile((const char*)output_file.c_str(), data_size, output_data_i) != SUCCESS) {
            printf("write dump file failed: %s\n", output_file.c_str());
            dumpOk = false;
        }
        float* resultData = (float*)output_data_i;
        for (int64_t j = 0; j < output_shape; j++) {
            LOG_PRINT("result[%ld] is: %f\n", j, resultData[j]);
        }
    }

    ge::AscendString error_msg = ge::GEGetErrorMsgV2();
    std::string error_str(error_msg.GetString());
    std::cout << "Error message: " << error_str << std::endl;
    ge::AscendString warning_msg = ge::GEGetWarningMsgV2();
    std::string warning_str(warning_msg.GetString());
    std::cout << "Warning message: " << warning_str << std::endl;
    printf("%s - INFO - [XIR]: Start to finalize ir graph session\n", GetTime().c_str());
    delete session;
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Finalize ir graph session failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize ir graph session success\n", GetTime().c_str());
    if (!dumpOk) {
        printf("%s - ERROR - [XIR]: Save input or output data failed\n", GetTime().c_str());
        return FAILED;
    }
    return SUCCESS;
}
```
