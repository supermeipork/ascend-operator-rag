# 算子融合策略

- ZMD Handle: `zmd:cannbot/ops/triton/optimizations/techniques/operator_fusion`
- Source: `cannbot` | Type: `Optimization` | Status: `stable`
- URL: https://wiki.zhongmengdong.tech/kb/cannbot/ops/triton/optimizations/techniques/operator_fusion.md

# 算子融合策略

融合消除连续算子间的中间 HBM 读写。对内存密集型算子（elementwise, normalization），HBM 往返是主要成本。融合将数据保留在 UB（192KB, 片上, 零 HBM 开销）。

## 融合收益分析

分离执行：GEMM (load A,B→compute→store C) + RMSNorm (load C→compute→store Y) = 3 次 HBM 操作

融合执行：GEMM (load A,B→compute C)→**C 留 UB**→RMSNorm→store Y = 1 次 HBM 操作（消除 66% HBM 流量）

## OPT-triton-fusion-001: 融合决策

满足以下条件时融合：
- 连续算子间无跨 tile 数据依赖
- 中间 tensor 尺寸 ≤ UB 容量
- 后序算子为 element-wise（非 Softmax/归约）

## OPT-triton-fusion-002: constexpr 条件门控

```python
@triton.jit
def fused_kernel(..., HAS_BIAS: tl.constexpr, HAS_RESIDUAL: tl.constexpr):
    # 编译期分支消除：不影响无此 feature 的代码路径
```

## OPT-triton-fusion-003: Cube/Vector 并行

```python
with dl.async_task(0):   # Cube
    acc = tl.dot(a, b)
with dl.async_task(1):   # Vector
    out = activation(acc)
```
