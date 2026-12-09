# 昇腾算子开发 代码讲解.md

原始位置 `练习题/华为ICT算子赛道国赛四天集训_深度扩展版/03_高阶实战版/OPT-12_TanhScaleBias融合/高阶扩展/ADV-12A/代码讲解.md`

证据编号 `local-861cf9943b7ccc4debbe`

## 原始内容

# ADV-12A 完整函数与逐段讲解

案例：ADV-12A；关联原题：OPT-12；等级：L4—L6；日期：2026-10-26。原题和脚本均保留不变。

以下摘录与随包公共模块一致，均为CPU实现。行号指公共advanced_models.py；入口只选择本题，不需要复制片段拼凑程序。

## fused_reference（公共源码第99行）

```python
def fused_reference(x,scale,bias,residual,low=-.75,high=.75):
    validate_half_inputs(x,scale,bias,residual)
    if x.ndim!=2 or residual.shape!=x.shape or scale.shape!=(x.shape[0],) or bias.shape!=scale.shape:
        raise ValueError('requires x/residual[M,K], scale/bias[M]')
    a=np.tanh(x.astype(np.float64)).astype(np.float16)
    b=(a.astype(np.float64)*scale.astype(np.float64)[:,None]).astype(np.float16)
    c=(b.astype(np.float64)+bias.astype(np.float64)[:,None]).astype(np.float16)
    d=(c.astype(np.float64)+residual.astype(np.float64)).astype(np.float16)
    return np.clip(d,low,high).astype(np.float16)
```

## partial_fusion（公共源码第131行）

```python
def partial_fusion(x,scale,bias,residual):
    """B: materialize c after first three operators, then residual + clip."""
    validate_half_inputs(x,scale,bias,residual)
    if x.ndim!=2 or residual.shape!=x.shape or scale.shape!=(x.shape[0],) or bias.shape!=scale.shape:
        raise ValueError('requires x/residual[M,K], scale/bias[M]')
    a=np.tanh(x.astype(np.float64)).astype(np.float16)
    b=(a.astype(np.float64)*scale.astype(np.float64)[:,None]).astype(np.float16)
    intermediate=(b.astype(np.float64)+bias.astype(np.float64)[:,None]).astype(np.float16)
    d=(intermediate.astype(np.float64)+residual.astype(np.float64)).astype(np.float16)
    return np.clip(d,-.75,.75).astype(np.float16)
```

## row_tiled（公共源码第109行）

```python
def row_tiled(x,scale,bias,residual,tile,blocks):
    validate_half_inputs(x,scale,bias,residual)
    if tile<=0 or blocks<=0:raise ValueError('tile and blocks must be positive')
    if x.ndim!=2 or residual.shape!=x.shape or scale.shape!=(x.shape[0],) or bias.shape!=scale.shape:
        raise ValueError('requires x/residual[M,K], scale/bias[M]')
    m,k=x.shape
    if m<=0 or k<=0:raise ValueError('zero dimensions are excluded')
    out=np.empty_like(x);coverage=np.zeros(x.shape,np.uint8);tiles=0
    for block in range(blocks):
        for row in range(block*m//blocks,(block+1)*m//blocks):
            for col in range(0,k,tile):
                end=min(k,col+tile)
                # Explicit stage rounding is the same as the full-array contract.
                a=np.tanh(x[row,col:end].astype(np.float64)).astype(np.float16)
                b=(a.astype(np.float64)*float(scale[row])).astype(np.float16)
                c=(b.astype(np.float64)+float(bias[row])).astype(np.float16)
                d=(c.astype(np.float64)+residual[row,col:end].astype(np.float64)).astype(np.float16)
                out[row,col:end]=np.clip(d,-.75,.75).astype(np.float16)
                coverage[row,col:end]+=1;tiles+=1
    assert np.all(coverage==1)
    return out,tiles
```

## fusion（公共源码第142行）

```python
def fusion():
    rng=np.random.default_rng(726);rows=[]
    for m,k in [(1,1),(1,257),(3,31),(7,129),(8,2048),(32,512),(1,4097),(17,65)]:
        x=rng.uniform(-5,5,(m,k)).astype(np.float16)
        residual=rng.uniform(-.5,.5,(m,k)).astype(np.float16)
        scale=np.linspace(-1,1,m).astype(np.float16)
        bias=np.linspace(-.2,.2,m).astype(np.float16)
        reference=fused_reference(x,scale,bias,residual)
        partial=partial_fusion(x,scale,bias,residual)
        assert np.array_equal(partial.view(np.uint16),reference.view(np.uint16))
        for tile in [16,64,128]:
            for blocks in [1,4]:
                actual,tiles=row_tiled(x,scale,bias,residual,tile,blocks)
                assert np.array_equal(actual.view(np.uint16),reference.view(np.uint16))
                rows.append({'shape':[m,k],'tile':tile,'blocks':blocks,'tiles':tiles,'bit_equal':True})
    try:row_tiled(x,scale[:-1],bias,residual,64,1)
    except ValueError:pass
    else:raise AssertionError('bad broadcast not rejected')
    # Flattened cross-row tile would use the wrong per-row scalar if kept constant.
    x=np.ones((2,3),np.float16);s=np.array([0,1],np.float16);b=np.zeros(2,np.float16);r=np.zeros_like(x)
    correct=fused_reference(x,s,b,r)
    wrong=np.zeros_like(correct)
    assert not np.array_equal(correct,wrong)
    return {'scope':'CPU bit-exact semantic/coverage tests','cases':rows,'bad_broadcast_rejected':True,
            'cross_row_counterexample_detected':True,'device':'NOT COMPILED OR RUN'}
```

## 输入、输出、关键变量与数据流

fused_reference用完整数组产生oracle。row_tiled在每个任务的行区间中按列切块，对每阶段显式half，并用coverage证明每位置恰写一次。它验证广播与边界，不模拟DataCopy对齐或设备异步行为。fusion遍历八种shape、三种tile、两种任务数，逐位比较，并注入非法scale长度。

参数没有隐藏来源：shape来自数组；tile/blocks/depth是明确教学参数；budget和stage时长属于模型；真实设备容量/时间不能用这些默认常数代替。文件末尾main解析案例名和输出路径，JSON禁止NaN/Inf，保证报告可机器读取。

## 哪些修改会破坏正确性

只有跨行首元素错优先查row索引；只有clip阈值附近错查阶段舍入；M=1慢而M=32快查任务利用率；修改队列深度后偶发错查slot生命周期，不能只加大容差。

## 对应真实源码

原op_host注册和tiling只支持单输入输出Tanh背景；新广播/残差/归约需要同步修改算子定义、shape/type推导、Tiling字段、Kernel输入输出及调用程序。新模型中的numpy函数不等价于已确认的Ascend C API，不能机械转成同名调用。

## 故障注入与检查

改变一个计数、舍入节点、分组边界或事件时间，让测试必须失败。恢复后再次运行，保存两次日志。不能通过放宽断言把缺陷隐藏。精度任务实际遇到多项式负零符号丢失，修复采用copysign恢复符号，并单独检查±0位模式。
