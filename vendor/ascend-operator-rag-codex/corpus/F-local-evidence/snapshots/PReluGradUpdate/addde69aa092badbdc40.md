# PReluGradUpdate 00_学习指南总览.md

原始位置 `赛题/07_PReluGradUpdate/00_学习指南总览.md`

证据编号 `local-addde69aa092badbdc40`

## 原始内容

# PReluGradUpdate 学习指南总览

## 算子在做什么

PReluGradUpdate 是 PReLU 激活函数反向传播中的逐元素计算。它读取上游梯度 `grads[i]`、前向输入 `features[i]` 和共享或按通道提供的 `weights`，输出输入梯度 `dx` 与权重梯度的逐元素贡献 `update`。第二个输出尚未按通道求和。

```text
features[i] > 0:  dx[i] = grads[i],               update[i] = 0
features[i] <= 0: dx[i] = grads[i] * weights[c], update[i] = features[i] * grads[i]
```

严格比较意味着正零、负零和 NaN 都不满足 `> 0`，进入非正分支。输入支持 ND 的 float16、float32、bfloat16；输入 shapes 和 dtypes 必须匹配。weights 是单元素张量或 `[C]`，通道轴为 1；rank 小于 2 时通道数为 1。

## 推荐阅读

1. `PReluGradUpdate算子详解_初学者版.md`：功能、求导、实现流程和考试难点。
2. `PReluGradUpdate算子图解补充.md`：手算样例、权重路径、Tiling 和向量计算。
3. `PReluGradUpdate快速参考卡.md`：公式、索引和常见陷阱速查。
4. 阅读源码：`extracted/code_GPT_v11/samples/reference.py`、`op_kernel/p_relu_grad_update.h`、`op_host/p_relu_grad_update_tiling.cpp`。

## 学习路线

先从 `y = x (x > 0)`、`y = αx (x <= 0)` 推导 `dy/dx` 和 `dy/dα`，然后代入链式法则得到两个输出。接着学习 `[N,C,H,W]` 中 `channelSize=H*W`，展平下标 `i` 对应通道 `(i // channelSize) % C`。最后再读 kernel 如何选择五种权重布局路径：SHARED、PERIODIC、PER_ELEMENT、BROADCAST、SINGLE_CHANNEL。

## 考试重点

- 数学边界：严格 `features > 0`，零值进入非正分支。
- 广播索引：按第 1 维通道广播，索引计算必须考虑通道内跨度。
- 输出含义：`update` 是逐元素贡献，不是本算子内归约后的参数梯度。
- 精度类型：float16/bfloat16 提升到 float32 运算，最后转回输入 dtype；bf16 不能当 fp16 解码。
- 特殊值：掌握逻辑比较和选择语义，不用乘零模拟条件选择。
- 设备实现：UB 容量、tile 尾块、DMA 对齐、多核区间不重叠和队列同步。
- 性能结论：本地指令计数、CPU 桩都不是 NPU 延迟；全核 95% TBE 要求必须在设备上实测。

## 验证边界

`bash tests/run_local.sh` 检查本地真实 host/kernel 源码的 CPU 桩行为与参考结果；不能证明 CANN 编译、设备同步或 NPU 性能通过。设备环境可按 `tests/README.md` 执行构建、78 组 NPU 用例和 msprof 对比。随包验证说明记录开发机未连接 CANN/NPU，因此不要把本地结果写成设备验收结论。

## 学完后自测

- 能从 PReLU 前向式推导两个输出公式。
- 能解释 `features == 0` 时走哪条路径。
- 能对 `[2,3,4,5]` 算出通道跨度和若干展平位置的通道号。
- 能区分共享权重与通道广播权重。
- 能解释为什么 `update` 输出仍与 features 同形。
- 能说明本地验证和 NPU 实测分别证明什么。
