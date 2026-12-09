# CtcLossV2 DESIGN.md

原始位置 `影分身/赛题/03_CTCLossV2/CtcLossV2_problem_2325_answer/code/DESIGN.md`

证据编号 `local-db657df3dfa8e679bbe7`

## 原始内容

# CTCLossV2 实现说明

## 接口

以本题模板注册为准：log_probs 是 [T,N,C] float32 ND；targets 是 [N,S]，长度张量为 [N]，三者统一 int32 或 int64。输出分别是 [N] float32 和 [N,T,U] float32，U=2*max(target_lengths)+1。

blank 默认 0，reduction 默认 mean，zero_infinity 默认 false。reduction 按模板参考接收但不归约，输出不是框架高层 CTCLoss 的标量 mean/sum。算子不执行 log-softmax。

## 参考依据

`samples/reference.py` 是交付模板中原有的 CPU 参考。其头注声称依据内置 TIK 实测；本答案没有独立验证该实测。原参考未修改。赛题文档仅给出通用要求，具体接口与特殊行为均依据模板。

## 动态规划

目标序列 y 扩展成 blank,y0,blank,y1,...,blank。偶数状态发射 blank，奇数状态发射对应标签。第零帧初始化状态 0、1，其余为 -inf。

窗口内递推为：

```text
alpha[t,u] = logadd(alpha[t-1,u], alpha[t-1,u-1], skip) + log_probs[t,n,label(u)]
skip = alpha[t-1,u-2] 仅当 u 是奇数、u != 1、相邻标签不同
loss[n] = -logadd(alpha[input_lengths[n]-1,2L], alpha[input_lengths[n]-1,2L-1])
```

通过 s_inc/e_inc、repeats、start/end 复刻参考的有效窗口。不能只计算标准完整 DP 后拿整张 alpha 与该参考比较；被裁剪状态也属于输出要求的一部分。

log-add 用 max 平移再做 exp/log。刻意保留参考的 all(-inf) -> NaN 传播。最终损失两状态的 logadd 使用参考的独立特殊分支。zero_infinity 仅将 +inf 损失映射为 0。

## 与不确定参考行为的处理

- N>1：参考用 n*T*align8(U) 作基址，可能越界。本实现用安全逻辑布局 (n*T+t)*U+u。多 batch 测试用每个样本的 N=1 参考，而不把参考越界写入当作规范。
- 未写区域：参考可能依赖旧设备内存。本实现每次确定性初始化为 0，有效时间行中未计算状态为 -inf。
- 空目标：参考未完整支持。本实现使用 blank 路径累加。零时间空目标损失为 0，无法对齐的非空目标损失为 +inf 或 zero_infinity 下的 0。
- 负标签：保留参考第一帧用 blank、后续用类别 0 的分支差异。正常合法标签仍应落在 [0,C)。
- 输入长度小于目标长度：损失 +inf/0；alpha 保持确定性 0。

这些差异已经明确记录，必须在目标 TBE/Judge 确认。不能据此宣称已经满足所有官方泛化输入。

## Host 与 tiling

InferShape 对 target_lengths 声明输入数据依赖。长度值可用时计算真实 U；数据未知时保持未知维度，不错误复制输入形状。Tiling 校验维度、batch、输出维度、dtype 和 blank。

TilingData 的七个 int64 字段：time、batch、classes、targetStride、states、blank、zeroInfinity。key 0 为 int64，key 1 为 int32。UB 数学临时缓冲 128 字节，用户 workspace 为 align32(8U) 字节，另加平台库系统 workspace。

## 性能现状

当前启动一个 AIV 核，按 batch、time、state 依次计算。alpha 与 trace 在 GM，数学函数通过 Ascend C 向量 Exp/Ln 计算。本版本是可继续优化的功能基线，**尚未经过 CANN 编译/NPU 验证，不是已达 95% 性能要求的最终版**。

后续实机优化顺序：UB 双行缓存与状态向量化；批量 gather 发射概率；按 batch 多核；状态维跨核时逐帧同步；按不同 T/S/C 选择调度。应保留同一共用递推测试及 NPU 黄金对照，防止优化改变 NaN、窗口和输出布局语义。
