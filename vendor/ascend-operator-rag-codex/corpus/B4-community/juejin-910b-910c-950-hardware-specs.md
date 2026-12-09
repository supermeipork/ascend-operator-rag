# 昇腾 910B/910C/950 硬件规格速查表：AI Core 核数与 UB/L0A/L0B 容量

来源平台： 掘金
原文 URL: https://juejin.cn/post/7685342914482225161
抓取日期： 2026-12-07
来源类型： 社区文章（非官方，结论需自行验证）

昇腾平台写 Tiling、估 MFU、做性能分析都绕不开硬件参数，这属于高频检索的内容。本文这几张表把昇腾代际参数放一起，省得每次都去翻白皮书。

## 核数与算力（典型值）

| 规格项 | Ascend910B2 | Ascend950PR PCIE | Ascend950PR Server |
| --- | --- | --- | --- |
| CubeCore 核数 | 24 | 28 | 32 |
| VectorCore 核数 | 48 | 56 | 64 |
| 频率 (GHz) | 1.8 | 1.65 | 1.65 |
| Cube 算力 BF16/FP16 | 353T | 378T | 432T |
| Cube 算力 FP8/HiF8/MXFP8 | — | 757T | 865T |
| Memory 容量 | 64 GB | 112 GB | 128 GB |
| Memory 带宽 | 1.6 TB/s | 1.4 TB/s | 1.6 TB/s |

910B 系列内部有裁剪：910B3/910B4 均为 20 核（910B4 为 20 核@1.5GHz / L2 96MB / Memory 32GB）。910B 单卡 BF16 峰值从 B1 的 ~378.88 到 B4 的 ~270 TFLOPs/s 递减。同代 1 AIC 配 2 AIV（DAV_2201/DAV_3510 均验证）。

## Buffer 容量（每 AI Core）

| Buffer | Ascend910B2 | Ascend950PR | 用途 |
| --- | --- | --- | --- |
| L1 | 512 KB | 512 KB | Cube 输入缓存 |
| L0A | 64 KB | 64 KB | Cube 左矩阵操作数 |
| L0B | 64 KB | 64 KB | Cube 右矩阵操作数 |
| L0C | 128 KB | **256 KB** | Cube 输出（950PR 翻倍） |
| UB | 192 KB | **248 KB** | Vector 工作区，每 AIV 独立一份 |
| L2 | 192 MB | 128 MB (Server) / 112 MB (PCIE) | 跨核共享 |
| SSBuffer | — | 256 KB | DAV_3510 新增 AIC↔AIV 核间消息通路 |

UB 口径注意：950 白皮书标 512 KB per AI Core 是按组计（1 AIC + 2 AIV，每 AIV 物理 256 KB）；INI 的 `ub_size=253952`（248 KB）是每 AIV 用户可用值（物理 256 KB 减 8 KB 预留）。

## 架构代际映射

| 代号 | SocVersion | NpuArch | 芯片 |
| --- | --- | --- | --- |
| A2 | ASCEND910B | DAV_2201 | 910B1~B4、910B2C |
| A3 | ASCEND910B (含 910_93) | DAV_2201 | 训练/推理芯片 |
| A5 | ASCEND950 | DAV_3510 | 950DT (Decode) / 950PR (Prefill) |

## 两条规范

1. **表内是族系典型值，具体 SKU 可能裁剪**——算子运行时必须用 `GetCoreNumAiv()` / `GetCoreMemSize` 取实际值，硬编码典型值会越界或浪费（vNPU 切分后单实例可见值更低）。
2. **算力可推导核对**：`TFLOPS = M×K×N × 核数 × 频率(MHz) × 2 ÷ 10⁶`，Cube MAC 阵列 FP16 为 16×16×16=4096、FP8 为 8192、MXFP4 为 16384。例：950PR Server = 4096 × 32 × 1650 × 2 ÷ 10⁶ ≈ 432.5 TFLOPS。

## 排查：参数对不上怎么办

1. 先查子型号：`npu-smi info` 确认具体 SKU（910B1/B2/B3/B4 核数不同）。
2. profiling 推断：kernel_details.csv 的 Block Dim 最大值可反推（910B3 通常 64、910B4 通常 32）。
3. 编译器侧核对：TritonIR/AscendNPU-IR 的 HACC `DeviceSpecEnum` 提供 UB_SIZE/L0A_SIZE/L0B_SIZE/L0C_SIZE 等枚举查询，`hacc-append-device-spec --target Ascend910B4` 可附加设备规格。
