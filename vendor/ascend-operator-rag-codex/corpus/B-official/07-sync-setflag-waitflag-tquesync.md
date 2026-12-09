# SetFlag/WaitFlag（TQueSync 同步控制接口）

- 来源： https://www.hiascend.com/doc_center/source/en/canncommercial/800/apiref/ascendcopapi/atlasascendc_api_07_0181.html
- 文档版本： CANN 商用版 8.0.0（Ascend C 算子开发接口 / 同步控制）
- 抓取日期： 2026-12-07
- 备注： 本页为 TQueSync 类的 SetFlag/WaitFlag 接口。另有 ISASI 变体 `SetFlag/WaitFlag(ISASI)`（模板参数为 HardEvent），见本文件末尾的补充说明（内容来自 CANN 社区版 9.0.0-beta.1 同名 API 页）。

## Function Usage

Synchronizes instructions with data dependencies between different pipelines in the same core.

- **SetFlag**: The current instruction starts to be executed after all read and write operations of the current instruction are completed and the corresponding flag bit in hardware is set to **1**.
- **WaitFlag**: When this instruction is executed, if the corresponding flag bit is **0**, the subsequent instructions in the queue are blocked; if the corresponding flag bit is **1**, the subsequent instructions are executed after this bit is changed to **0**.

## Prototype

```cpp
__aicore__ inline void SetFlag(TEventID id)
__aicore__ inline void WaitFlag(TEventID id)
```

TQueSync 类的模板参数用于指定源流水和目标流水，目的流水等待源流水：

```cpp
template<pipe_t src, pipe_t dst>
class TQueSync {
public:
    __aicore__ inline void SetFlag(TEventID id);
    __aicore__ inline void WaitFlag(TEventID id);
};
```

## Parameters

**Table 1 Parameters**

| Parameter | Input/Output | Description |
| --- | --- | --- |
| id | Input | Event ID. The value is an integer and can be specified by users. `using TEventID = int8_t;` Atlas Training Series Product: The value ranges from 0 to 3.（据中文文档补充：Atlas 推理系列产品 AI Core、Atlas A2 训练系列产品/Atlas 800I A2 推理产品、Atlas 200I/500 A2 推理产品，数据范围为 0-7。） |

## Returns

None

## Availability

Atlas Training Series Product

## Constraints

- **SetFlag** and **WaitFlag** must be used in pairs.
- When using **SetFlag** and **WaitFlag**, you need to specify **eventID** and ensure that the ID is within the range.

## Example

**DataCopy** can be executed only after **SetValue** is executed. In this case, you need to insert the synchronization operation between **PIPE_S** and **PIPE_MTE3**.

```cpp
AscendC::GlobalTensor<half> dstGlobal;
AscendC::LocalTensor<half> dstLocal;
dstLocal.SetValue(0, 0);
AscendC::TQueSync<PIPE_S, PIPE_MTE3> sync;
sync.SetFlag(0);
sync.WaitFlag(0);
AscendC::DataCopy(dstGlobal, dstLocal, dataSize);
```

## 同步控制分类（补充，来自 CANN 8.2.RC1 同步控制章节）

对并行流水的同步控制分为两种：

- 多流水同步：通过 TQueSync 的 SetFlag/WaitFlag 或者 SetFlag/WaitFlag(ISASI) 接口进行不同流水线间的同步控制。
  - SetFlag：当前序指令的所有读写操作都完成之后，当前指令开始执行，并将硬件中的对应标志位设置为 1。
  - WaitFlag：当执行到该指令时，如果发现对应标志位为 0，该队列的后续指令将一直被阻塞；如果发现对应标志位为 1，则将对应标志位设置为 0，同时后续指令开始执行。
- 单流水同步：通过 PipeBarrier(ISASI) 完成同一流水线内的同步控制，用于在同一流水线内部约束执行顺序。其作用是，保证前序指令中所有数据的读写工作全部完成，后序指令才能执行。

说明：TQueSync 类提供同步控制接口，开发者可以使用这类 API 来自行完成同步控制。需要注意的是，通常情况下，开发者基于编程模型和范式进行编程时不需要关注同步，编程模型帮助开发者完成了同步控制；使用编程模型和范式是推荐的编程方式，自行同步控制可能会带来一定的编程复杂度，不建议开发者使用。TQueSync 类接口和核间同步中提供的同步控制接口的区别在于，核间同步中的接口标注为 ISASI 类别，不能保证跨硬件版本兼容；TQueSync 类接口可以保证跨硬件版本兼容。

## 补充：SetFlag/WaitFlag(ISASI)（CANN 社区版 9.0.0-beta.1）

来源页： https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta1/API/ascendcopapi/atlasascendc_api_07_0270.html

### 产品支持情况

| 产品 | 是否支持 |
| --- | --- |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | √ |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √ |
| Atlas 200I/500 A2 推理产品 | x |
| Atlas 推理系列产品 AI Core | √ |
| Atlas 推理系列产品 Vector Core | x |
| Atlas 训练系列产品 | √ |

### 功能说明

同一核内不同流水之间的同步指令。具有数据依赖的不同流水指令之间需要插此同步。

### 函数原型

```cpp
template <HardEvent event>
__aicore__ inline void SetFlag(int32_t eventID)

template <HardEvent event>
__aicore__ inline void WaitFlag(int32_t eventID)
```

### 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| event | 输入 | 模板参数。同步事件，数据类型为 HardEvent。 |
| eventID | 输入 | 事件 ID。数据类型为 int32_t。在基于 TPipe 和 TQue 编程场景中，eventID 需要通过 AllocEventID 或者 FetchEventID 来获取。Atlas 训练系列产品，数据范围为：0-3；Atlas 推理系列产品 AI Core，数据范围为：0-7；Atlas A2 训练系列产品/Atlas A2 推理系列产品，数据范围为：0-7；Atlas A3 训练系列产品/Atlas A3 推理系列产品，数据范围为：0-7。 |

同步类型（HardEvent）说明如下（名称格式为 源流水_目标流水，例如 MTE2_V 代表 PIPE_MTE2 为源流水、PIPE_V 为目标流水，标识从 PIPE_MTE2 到 PIPE_V 的同步，PIPE_V 等待 PIPE_MTE2）：

```cpp
enum class HardEvent : uint8_t {
    MTE2_MTE1, MTE1_MTE2, MTE1_M, M_MTE1, MTE2_V,
    V_MTE2, MTE3_V, V_MTE3, M_V, V_M, V_V,
    MTE3_MTE1, MTE1_MTE3, MTE1_V, MTE2_M, M_MTE2, V_MTE1,
    M_FIX, FIX_M, MTE3_MTE2, MTE2_MTE3,
    S_V, V_S, S_MTE2, MTE2_S, S_MTE3, MTE3_S,
    MTE2_FIX, FIX_MTE2, FIX_S, M_S, FIX_MTE3
};
```

### 返回值说明

无

### 约束说明

- SetFlag/WaitFlag 必须成对出现。
- 在基于 TPipe 和 TQue 编程场景中，禁止用户在使用 SetFlag 和 WaitFlag 时自行指定 eventID，容易与框架同步事件冲突，导致卡死问题。
- 在静态 Tensor 编程场景中，事件的类型和事件 ID 由开发者自行管理，但需要注意事件 ID 不能使用 6 和 7（可能与内部使用的事件 ID 出现冲突，进而出现未定义行为）。

### 调用示例

如 DataCopy 需要等待 SetValue 执行完成后才能执行，需要插入 PIPE_S 到 PIPE_MTE3 的同步。

```cpp
AscendC::GlobalTensor<half> dstGlobal;
AscendC::LocalTensor<half> dstLocal;
dstLocal.SetValue(0, 0);
uint32_t dataSize = 512;
// 基于TPipe和TQue编程场景中，eventID需要通过AllocEventID或FetchEventID获取
int32_t eventIDSToMTE3 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_MTE3));
AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(eventIDSToMTE3);
AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(eventIDSToMTE3);
// 静态Tensor编程场景中，eventID由开发者自行管理
// AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
// AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
AscendC::DataCopy(dstGlobal, dstLocal, dataSize);
```

## 补充：PipeBarrier(ISASI) 与核间同步

- PipeBarrier(ISASI)：同一流水线内的同步控制接口，保证前序指令中所有数据的读写工作全部完成，后序指令才能执行（单流水同步）。
- IBSet/IBWait、CrossCoreSetFlag/CrossCoreWaitFlag：核间同步接口。当不同核之间操作同一块全局内存且可能存在读后写、写后读以及写后写等数据依赖问题时，通过插入同步语句避免数据读写错误。IBSet 设置某一个核的标志位，与 IBWait 成对出现配合使用，表示核之间的同步等待指令，等待某一个核操作完成。
