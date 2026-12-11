"""Causal Rule Cards Engine + Algorithmic Motif Classifier + Cross-Operator Rule Distiller."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from .config import RAGConfig
from .db import get_connection, tokenize_for_fts

# Map operator names / keywords -> Algorithmic Motif (for cross-operator optimization transfer!)
OPERATOR_MOTIF_MAP: dict[str, str] = {
    "padv3grad": "pad_window",
    "padv3": "pad_window",
    "pad": "pad_window",
    "avgpool": "pad_window",
    "maxpool": "pad_window",
    "conv": "matmul_cv",
    "matmul": "matmul_cv",
    "gemm": "matmul_cv",
    "flashattention": "matmul_cv",
    "flashmla": "matmul_cv",
    "layernorm": "reduction",
    "layernormv3": "reduction",
    "rmsnorm": "reduction",
    "softmax": "reduction",
    "syncbatchnormgatherstats": "reduction",
    "reducesum": "reduction",
    "reducemax": "reduction",
    "confusiontransposed": "transpose",
    "transpose": "transpose",
    "concatd": "transpose",
    "concat": "transpose",
    "stridedslicegrad": "gather_scatter",
    "quantupdatescatter": "gather_scatter",
    "scatter": "gather_scatter",
    "gather": "gather_scatter",
    "index": "gather_scatter",
    "ctclossv2": "scan_dp",
    "multilabelmarginloss": "reduction",
    "prelugradupdate": "elementwise",
    "relu": "elementwise",
    "gelu": "elementwise",
    "silu": "elementwise",
    "add": "elementwise",
    "mul": "elementwise",
}


def infer_motif(operator: str = "", query: str = "") -> str:
    low_op = (operator or "").lower().replace("_", "").replace("-", "")
    for k, m in OPERATOR_MOTIF_MAP.items():
        if k in low_op:
            return m
    low_q = f"{operator} {query}".lower()
    if any(w in low_q for w in ["pad", "reflect", "edge", "window", "pool", "边界映射"]):
        return "pad_window"
    if any(w in low_q for w in ["matmul", "gemm", "cube", "mmad", "fixpipe", "flashattention", "flashmla", "l0a", "l0c"]):
        return "matmul_cv"
    if any(w in low_q for w in ["reduce", "layernorm", "rmsnorm", "softmax", "batchnorm", "归约", "均值", "方差"]):
        return "reduction"
    if any(w in low_q for w in ["transpose", "permute", "concat", "nd2nz", "nz2nd", "重排", "转置"]):
        return "transpose"
    if any(w in low_q for w in ["scatter", "gather", "stridedslice", "atomicadd", "不连续", "索引"]):
        return "gather_scatter"
    if any(w in low_q for w in ["ctc", "dp", "scan", "prefix", "动态规划"]):
        return "scan_dp"
    if any(w in low_q for w in ["elementwise", "add", "mul", "prelu", "gelu", "silu", "relu", "逐元素"]):
        return "elementwise"
    return "general"


# High-precision, silicon-verified Causal Rule Cards (Tier-4 / Tier-5 grounded on Ascend910B4.ini + empirical nb + CANN 9.2.1)
SEED_CAUSAL_RULES: list[dict[str, Any]] = [
    {
        "rule_id": "RULE-910B4-BANK-512B",
        "title": "910B4 UB 16-Bank-Group 512B 周期防 Bank Conflict 错位规则（实机硅片 1.82× 实证）",
        "motif": "general",
        "bottleneck": "bank_conflict",
        "soc_family": "Ascend910B",
        "cann_major": "9",
        "precondition": "Ascend910B4 (NpuArch=2201, Ascend910B4.ini ubbank_group_num=16 × 32B = 512B 周期); 双源 Vector 指令 src0/src1 地址差落入 512B 整数倍",
        "action": "在相邻 UB Tensor 缓冲之间插入 +256B（或 +768B 等 256B 奇数倍）偏移错开 bank-group 映射",
        "pitfall": "实机 BiSheng 微基准实证(2000×32KB Add): +0B=345.2us, +32B=343.7us, +64B=343.7us, +128B=343.7us(全部零收益!), +256B=189.7us(提速 1.82×!), +512B=343.7us(绕回满冲突!), +768B=189.8us(提速 1.82×!), +1024B=343.7us(再次满冲突!)",
        "api_guardrails": ["InitBuffer", "TBuf", "TQue", "Add", "Mul"],
        "expected_effect": "实机验证双源密集 Vector 循环稳定提速 1.82×（耗时直降 45%）",
        "evidence_tier": "tier5_header_truth",
        "source_handle": "hardware/ascend910b4-empirical-calibration.json",
    },
    {
        "rule_id": "RULE-910B4-HBM-CALIBRATED",
        "title": "910B4 实测 HBM 带宽天花板（1,088 GB/s）与 DataCopy/DataCopyPad 粒度曲线",
        "motif": "general",
        "bottleneck": "memory_bound",
        "soc_family": "Ascend910B",
        "cann_major": "9",
        "precondition": "Ascend910B4 (40 AIV, 1650 MHz 实测额定频率, 96MB L2); 实测 msprof op 冷 L2 Add 达 1,088 GB/s; BiSheng 40-AIV DataCopy 粒度曲线: 256B=157.6 GB/s, 1KB=452.4 GB/s, 4KB=619.7 GB/s, 16KB=643.4 GB/s",
        "action": "单次连续 GM↔UB 搬运务必合并至 >= 4KB~16KB（16KB 满突发比 256B 快 4.1×）；32B 对齐大块 (>=16KB) 用 DataCopyPad 与 DataCopy 实测零损耗 (643.5 vs 643.4 GB/s)，2B 非对齐仅损 4%",
        "pitfall": "切忌使用 256B 小碎块搬运（DataCopyPad 256B 非对齐骤降至 131.9 GB/s，掉速 4.9×）；本地 benchmark 若不清 96MB L2 会测出虚假热 Cache 速度",
        "api_guardrails": ["DataCopy", "DataCopyPad", "DataCopyParams", "DataCopyExtParams"],
        "expected_effect": "将搬运粒度从 256B 合并到 16KB 可实证提升 MTE 有效带宽 4.1×~4.9×",
        "evidence_tier": "tier5_header_truth",
        "source_handle": "hardware/ascend910b4-empirical-calibration.json",
    },
    {
        "rule_id": "RULE-DATACOPYPAD-STRIDE-GAP",
        "title": "DataCopyPad 精确参数单位与非对齐降级规避",
        "motif": "general",
        "bottleneck": "alignment",
        "soc_family": "Ascend910B",
        "cann_major": "9",
        "precondition": "需要从 GM 搬运非 32B 对齐尾块或跨步 2D 块到 UB，且 CANN >= 9.0",
        "action": "仅对真正非 32B 对齐维度使用 DataCopyPad；大块主循环保持 32B/256B 对齐走普通 DataCopy，必要时将非对齐维度打包拼块减少 DataCopyPad 调用频次",
        "pitfall": "DataCopyExtParams.srcStride / dstStride 是相邻块之间的 gap（块尾到下一块头），而不是 advance（块头到块头）；且 GM 侧单位为字节、UB 侧单位为 32B block！填错会静默读错内存或触发越界",
        "api_guardrails": ["DataCopyPad", "DataCopyExtParams", "DataCopyPadExtParams", "DataCopy"],
        "expected_effect": "避免非法访存与静默精度错，并将主路径维持在满突发 MTE2 带宽",
        "evidence_tier": "tier5_header_truth",
        "source_handle": "zmd:cannbot-skills/ops/ascendc-api-best-practices/references/api-datacopy",
    },
    {
        "rule_id": "RULE-SCALAR-CONSTEXPR-50CASE",
        "title": "已知 50 测评点编译期模板常量化消除 Scalar 瓶颈",
        "motif": "general",
        "bottleneck": "scalar_overhead",
        "soc_family": "Ascend910B",
        "cann_major": "9",
        "precondition": "msprof 显示 scalar_ratio >= 30% 或内循环含大量整数除法/取模/多维坐标反算，且测评 Shape 集合已知或可聚类分桶",
        "action": "按 Shape/dtype/对齐特征分桶生成编译期模板特化 Kernel（template<int N, int D, int TILE>），将步长、循环次数、pad 长度全升格为 constexpr，内循环改用增量步进指针并打满 Vector repeatTimes (<=255)",
        "pitfall": "50 个点全独立实例化巨型模板会导致编译超时与 ICache 抖动；应合并同构 Shape 分桶，仅对关键差异维度特化",
        "api_guardrails": ["GetBlockIdx", "GET_TILING_DATA", "Muls", "Adds"],
        "expected_effect": "消除除法/分支与地址重算，典型可降低 scalar_ratio 50%~80%，小中 Shape 提速 1.3x~2.5x",
        "evidence_tier": "tier4_measured_complete",
        "source_handle": "hardware/ascend910b4-baseline.md",
    },
    {
        "rule_id": "RULE-PIPELINE-MANUAL-SYNC",
        "title": "Double/Quad Buffer 与手动 SetFlag/WaitFlag 替代 TQue（实机 2.53× 同步降耗实证）",
        "motif": "general",
        "bottleneck": "pipeline_bubble",
        "soc_family": "Ascend910B",
        "cann_major": "9",
        "precondition": "msprof 显示 MTE2/Vector/MTE3 重叠度低或高频小循环同步占比过高；实机 BiSheng 4000-iter 实测: SetFlag/WaitFlag=103.2us, PipeBarrier<PIPE_V>=103.3us, PipeBarrier<PIPE_ALL>=139.7us (+35.3%), TQue EnQue/DeQue=261.0us (慢 2.53×!)",
        "action": "确保 UB 划分允许 BUFFER_NUM=2（甚至 4-Buffer，总 UB 严控 <= 192KB）；对极短高频内循环，将 TQue Alloc/EnQue/DeQue/Free 下沉为精准的 SetFlag/WaitFlag 裸流水同步，彻底消除队列管理开销",
        "pitfall": "手动 SetFlag/WaitFlag 必须严格成对匹配 eventID（0~7），严禁滥用 PipeBarrier<PIPE_ALL>()（实测额外拖慢 35.3%）",
        "api_guardrails": ["SetFlag", "WaitFlag", "PipeBarrier", "TQue", "TPipe", "InitBuffer"],
        "expected_effect": "高频小块循环内同步开销实证直降 60%（TQue 261us -> SetFlag 103us），充分掩盖 HBM 延迟",
        "evidence_tier": "tier5_header_truth",
        "source_handle": "hardware/ascend910b4-empirical-calibration.json",
    },
    {
        "rule_id": "RULE-MULTICORE-40AIV-BALANCE",
        "title": "910B4 40-AIV Former/Tail 均衡多核切分消除尾块长尾",
        "motif": "general",
        "bottleneck": "load_imbalance",
        "soc_family": "Ascend910B",
        "cann_major": "9",
        "precondition": "910B4 具有 40 个 AIV 核（Ascend910B4.ini: vector_core_cnt=40）；msprof 显示核间 max/min 耗时比 >= 1.25 或 blockDim 未打满 40",
        "action": "采用 formerCoreNum = totalTiles % 40 多分 1 块、tailCoreNum = 40 - formerCoreNum 少分 1 块的均衡切分；若外轴小于 40 则切分合并维度或切内轴再核间规约",
        "pitfall": "若把所有 remainder 尾块集中塞到最后一个核，会导致 39 个核空等 1 个核，整体延迟直接翻倍",
        "api_guardrails": ["GetBlockIdx", "GetBlockNum", "SetBlockDim"],
        "expected_effect": "核间不均衡比从 1.5x~2.0x 压到 < 1.05x，直接线性缩短总耗时",
        "evidence_tier": "tier4_measured_complete",
        "source_handle": "B-official/03-multicore-tiling.md",
    },
    {
        "rule_id": "RULE-LAUNCH-SMALL-SHAPE-STATIC",
        "title": "小 Shape 算子消除 Host Tiling / Workspace 清零与 Launch 抖动",
        "motif": "general",
        "bottleneck": "launch_overhead",
        "soc_family": "Ascend910B",
        "cann_major": "9",
        "precondition": "工作集 < 256KB 且实测纯设备时间 <= 1.25us (贴近 1.007us 实测空核底线) 且 scalar_ratio < 35%，或端到端耗时被 Host Tiling/memset 主导",
        "action": "对已知 50 个测评点在 Host 侧使用 O(1) 静态预计算 Tiling 查表；能覆写输出的分支彻底关闭 InitOutput / workspace 零初始化；合并能单核一次装进 192KB UB 的小 Shape 走极简单遍直通 Kernel",
        "pitfall": "带 AtomicAdd 的输出分支不可随意删掉输出清零，必须仅对非原子全覆写分支去掉 InitOutput",
        "api_guardrails": ["InitOutput", "SetAtomicAdd", "SetAtomicNone", "GET_TILING_DATA"],
        "expected_effect": "削减 5~30us 无效 Host/清零开销，使小 Shape 贴近 1.6us 物理发射底线",
        "evidence_tier": "tier4_measured_complete",
        "source_handle": "hardware/ascend910b4-empirical-calibration.json",
    },
    {
        "rule_id": "RULE-PAD-BOUNDARY-ARITHMETIC-MAP",
        "title": "Pad/Window 边界梯度反算：算术映射替代 AtomicAdd 与重复索引",
        "motif": "pad_window",
        "bottleneck": "atomic_contention",
        "soc_family": "Ascend910B",
        "cann_major": "9",
        "precondition": "PadV3Grad / Reflect / Edge 边界梯度累加存在多对一输入映射，直接写回 GM 触发 SetAtomicAdd 竞争或高频零碎搬运",
        "action": "按输出位置反推所有映射到该位置的源梯度（Pull/Gather 视角替代 Push/Scatter 视角），在 UB 内完成所有反射折叠累加后单次对齐写回 GM，彻底消灭 SetAtomicAdd",
        "pitfall": "当深度/宽度小于 pad 长度时存在多次折叠反射（multi-bounce mapping），必须严格验证周期折叠公式覆盖极小维边界",
        "api_guardrails": ["Add", "DataCopy", "DataCopyPad", "SetAtomicAdd"],
        "expected_effect": "消除 GM 原子写竞争与重复读写，PadV3Grad 等边界算子可获得 2x~5x 提速",
        "evidence_tier": "tier4_measured_complete",
        "source_handle": "A-local/operators/PadV3Grad_910B_AB_run_sheet.md",
    },
    {
        "rule_id": "RULE-REDUCTION-WHOLEREDUCE-FP32",
        "title": "Reduction/Norm 归约树指令与 FP16/BF16→FP32 精度防漂移",
        "motif": "reduction",
        "bottleneck": "vector_compute",
        "soc_family": "Ascend910B",
        "cann_major": "9",
        "precondition": "LayerNorm / RMSNorm / Softmax / ReduceSum 算子，输入为 FP16/BF16 且归约轴较长",
        "action": "在 UB 内先做多路向量累加压缩到单块（BlockReduceSum / WholeReduceSum），中间统计量严格保持 FP32 累加避免精度溢出，单遍 Welford 或两遍 UB 驻留消除第二遍 GM 读取",
        "pitfall": "Ascend910B4.ini 实证 vadd/vmul/vexp/vrec/vcadd 均不原生支持 bfloat16，BF16 必须 Cast 到 FP32 计算后再 Cast 回 BF16；直接 FP16 长轴累加极易触发误差超标或 Inf",
        "api_guardrails": ["Cast", "ReduceSum", "WholeReduceSum", "BlockReduceSum", "Rsqrt", "Exp"],
        "expected_effect": "消除二次 GM 读写并将归约向量指令压缩至最优拍数，同时保证严格精度通过",
        "evidence_tier": "tier5_header_truth",
        "source_handle": "hardware/Ascend910B4.ini",
    },
    {
        "rule_id": "RULE-TRANSPOSE-VNCHWCONV-UB",
        "title": "Transpose/Concat 片上 UB 块转置与合并连续写回",
        "motif": "transpose",
        "bottleneck": "memory_bound",
        "soc_family": "Ascend910B",
        "cann_major": "9",
        "precondition": "Transpose / ConfusionTransposeD / ConcatD 出现跨步小块写 GM 导致 MTE3 带宽暴跌",
        "action": "将 16×16 块整块搬入 UB，使用硬件 Transpose / Vnchwconv 指令在片上完成维度转置，再以连续大块（>=256B 对齐）经 MTE3 合并写回 GM",
        "pitfall": "Ascend910B4.ini 实证 Intrinsic_vtranspose 仅支持 16-bit (fp16/int16/uint16)，FP32 需用 vnchwconv 或按 2×16-bit 视图重排",
        "api_guardrails": ["Transpose", "DataCopy", "DataCopyPad", "GatherMask"],
        "expected_effect": "将非连续 MTE3 带宽从 <50 GB/s 提升至 >350 GB/s",
        "evidence_tier": "tier5_header_truth",
        "source_handle": "A-local/operators/02-ConfusionTransposeD-optimisation-910B-CANN910.md",
    },
    {
        "rule_id": "RULE-SCATTER-GATHER-SORT-COALESCE",
        "title": "Gather/Scatter 离散访存 UB 聚合与四缓冲掩盖延迟",
        "motif": "gather_scatter",
        "bottleneck": "memory_bound",
        "soc_family": "Ascend910B",
        "cann_major": "9",
        "precondition": "StridedSliceGrad / QuantUpdateScatter / Gather 类算子含不规则小切片搬运或随机索引",
        "action": "内层连续段合并为单次 2D DataCopy 批量发射，启用多缓冲（2~4 Buffer）隐藏零散 DMA 启动延迟；索引全驻留 UB 预计算目标偏移减少 Scalar 停顿",
        "pitfall": "当连续段不足 32B 时直接回写 GM 可能覆盖相邻元素，必须采用 DataCopyPad 或 UB 拼齐后原子/掩码写回",
        "api_guardrails": ["Gather", "GatherMask", "DataCopyPad", "SetAtomicAdd"],
        "expected_effect": "隐藏小块 DMA 延迟，StridedSliceGrad 实证四缓冲相对单缓冲稳定收益",
        "evidence_tier": "tier4_measured_complete",
        "source_handle": "A-local/operators/StridedSliceGrad_fourbuf_910B_run_sheet.md",
    },
    {
        "rule_id": "RULE-MATMUL-CV-FIXPIPE-L0C",
        "title": "Matmul/CV 融合：L0C→GM Fixpipe 融合后处理与 L1 Swizzle 复用",
        "motif": "matmul_cv",
        "bottleneck": "cube_compute",
        "soc_family": "Ascend910B",
        "cann_major": "9",
        "precondition": "910B4 拥有 20 AIC (实测 FP16/BF16 Cube 峰值 235 TFLOPS) + 40 AIV (1:2 配比) 与 512KB L1 / 128KB L0C",
        "action": "利用 Fixpipe 单元在 L0C→GM 通路上直接融合 Cast (f32->f16/bf16)、ReLU、NZ2ND 与量化（Ascend910B4.ini 实证全部硬件支持），避免先写回 GM 再起 Vector 核；按 Swizzle 顺序遍历输出块提高 L2 96MB 命中率",
        "pitfall": "Cube 与 Vector 分离架构（cube_vector_combine=split）下，CV 协同必须用跨核同步避免数据竞争且尽量减少经 GM 中转的临时张量",
        "api_guardrails": ["Fixpipe", "LoadData", "Mmad", "Matmul"],
        "expected_effect": "减少一次完整输出 GM 读写并把大矩阵 GEMM 推近 235 TFLOPS 实测上限",
        "evidence_tier": "tier5_header_truth",
        "source_handle": "hardware/Ascend910B4.ini",
    },
]


def seed_and_distill_causal_rules(cfg: RAGConfig) -> dict[str, int]:
    """Insert silicon-grounded seed rules + automatically distill causal rules from curated cases & high-signal ZMD/local docs."""
    conn = get_connection(cfg.db_path)
    seeded = 0
    distilled = 0
    try:
        # 1. Upsert seed silicon-grounded rules
        for r in SEED_CAUSAL_RULES:
            tok = tokenize_for_fts(
                f"{r['title']} {r['motif']} {r['bottleneck']} {r['precondition']} {r['action']} {r['pitfall']} {' '.join(r['api_guardrails'])}"
            )
            conn.execute(
                """
                INSERT INTO causal_rules(
                    rule_id, title, motif, bottleneck, soc_family, cann_major,
                    precondition, action, pitfall, api_guardrails, expected_effect,
                    evidence_tier, source_handle, tokenized
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rule_id) DO UPDATE SET
                    title=excluded.title, motif=excluded.motif, bottleneck=excluded.bottleneck,
                    precondition=excluded.precondition, action=excluded.action, pitfall=excluded.pitfall,
                    api_guardrails=excluded.api_guardrails, expected_effect=excluded.expected_effect,
                    evidence_tier=excluded.evidence_tier, source_handle=excluded.source_handle, tokenized=excluded.tokenized
                """,
                (
                    r["rule_id"], r["title"], r["motif"], r["bottleneck"], r["soc_family"], r["cann_major"],
                    r["precondition"], r["action"], r["pitfall"],
                    json.dumps(r["api_guardrails"], ensure_ascii=False),
                    r["expected_effect"], r["evidence_tier"], r["source_handle"], tok,
                ),
            )
            seeded += 1

        # 2. Distill structured rules from curated_cases
        cases = conn.execute("SELECT * FROM curated_cases").fetchall()
        for c in cases:
            if not c["solution"]:
                continue
            rid = f"RULE-CASE-{c['case_id']}"
            motif = infer_motif(c["operator"], f"{c['title']} {c['cause']}")
            bn = c["bottleneck"] or _infer_bottleneck(f"{c['title']} {c['symptom']} {c['cause']} {c['solution']}")
            pre = f"算子 {c['operator']} | 现象: {(c['symptom'] or c['title'])[:260]}"
            act = (c["solution"] or "")[:500]
            pit = f"根因: {(c['cause'] or '')[:300]}"
            eff = f"验证: {(c['validation'] or '')[:180]} | 性能: {(c['performance'] or 'unmeasured')[:120]}"
            tok = tokenize_for_fts(f"{c['operator']} {c['title']} {motif} {bn} {pre} {act} {pit}")
            conn.execute(
                """
                INSERT INTO causal_rules(
                    rule_id, title, motif, bottleneck, soc_family, cann_major,
                    precondition, action, pitfall, api_guardrails, expected_effect,
                    evidence_tier, source_handle, tokenized
                ) VALUES(?, ?, ?, ?, 'Ascend910B', '9', ?, ?, ?, '[]', ?, ?, ?, ?)
                ON CONFLICT(rule_id) DO UPDATE SET
                    precondition=excluded.precondition, action=excluded.action, pitfall=excluded.pitfall,
                    expected_effect=excluded.expected_effect, tokenized=excluded.tokenized
                """,
                (rid, f"[{c['operator']}] {c['title']}", motif, bn, pre, act, pit, eff, c["evidence_level"], f"G-case-library/{c['case_id']}", tok),
            )
            distilled += 1

        # 3. Auto-distill high-signal rules from curated ZMD cards + D-best-practices / D-anti-regression
        docs = conn.execute(
            """
            SELECT file_path, heading, text, apis, bottlenecks, operators, soc_family, cann_major, evidence_level
            FROM documents
            WHERE layer IN ('D-anti-regression', 'D-best-practices', 'zmd_curated')
               OR layer LIKE 'zmd:%'
            LIMIT 400
            """
        ).fetchall()
        for d in docs:
            text = d["text"] or ""
            # Only distill chunks that contain concrete pitfall / rule / action signals
            if not any(k in text for k in ["陷阱", "注意", "必须", "禁止", "不要", "优化", "建议", "瓶颈", "对齐", "Bank", "stride", "gap", "Double Buffer"]):
                continue
            if len(text) < 120:
                continue
            rid = "RULE-DIST-" + hashlib.md5(f"{d['file_path']}::{d['heading']}".encode("utf-8")).hexdigest()[:10]
            ops = json.loads(d["operators"] or "[]")
            bns = json.loads(d["bottlenecks"] or "[]")
            apis = json.loads(d["apis"] or "[]")[:8]
            motif = infer_motif(ops[0] if ops else "", f"{d['heading']} {text[:400]}")
            bn = bns[0] if bns else _infer_bottleneck(f"{d['heading']} {text[:600]}")

            # Extract action & pitfall sentences cleanly
            sents = [s.strip() for s in re.split(r"[。\n]+", text) if len(s.strip()) >= 14]
            pit_sents = [s for s in sents if any(w in s for w in ["陷阱", "注意", "禁止", "不要", "错误", "退化", "风险", "单位", "坑"])][:2]
            act_sents = [s for s in sents if any(w in s for w in ["建议", "优先", "优化", "使用", "改用", "对齐", "融合", "双缓冲", "展开", "分块"])][:3]
            if not pit_sents and not act_sents:
                continue
            pre = f"主题: {d['heading'][:160]}" + (f" | 关联算子: {', '.join(ops[:3])}" if ops else "")
            action = "；".join(act_sents)[:420] if act_sents else text[:320]
            pitfall = "；".join(pit_sents)[:320]
            tok = tokenize_for_fts(f"{d['heading']} {motif} {bn} {action} {pitfall} {' '.join(apis)}")
            conn.execute(
                """
                INSERT INTO causal_rules(
                    rule_id, title, motif, bottleneck, soc_family, cann_major,
                    precondition, action, pitfall, api_guardrails, expected_effect,
                    evidence_tier, source_handle, tokenized
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'documented_rule', ?, ?, ?)
                ON CONFLICT(rule_id) DO UPDATE SET
                    action=excluded.action, pitfall=excluded.pitfall, tokenized=excluded.tokenized
                """,
                (
                    rid, d["heading"][:140] or d["file_path"], motif, bn,
                    d["soc_family"] or "Ascend910B", d["cann_major"] or "9",
                    pre, action, pitfall, json.dumps(apis, ensure_ascii=False),
                    d["evidence_level"] or "tier2_documented", d["file_path"], tok,
                ),
            )
            distilled += 1

        conn.commit()
    finally:
        conn.close()
    return {"seeded_rules": seeded, "distilled_rules": distilled}


def _infer_bottleneck(text: str) -> str:
    low = text.lower()
    if any(w in low for w in ["bank conflict", "bank冲突", "bank_conflict"]):
        return "bank_conflict"
    if any(w in low for w in ["scalar", "标量", "索引计算", "除"]):
        return "scalar_overhead"
    if any(w in low for w in ["setflag", "waitflag", "double buffer", "双缓冲", "流水", "pipebarrier"]):
        return "pipeline_bubble"
    if any(w in low for w in ["尾块", "负载不均", "blockdim", "多核"]):
        return "load_imbalance"
    if any(w in low for w in ["datacopypad", "32b", "256b", "对齐", "stride", "gap"]):
        return "alignment"
    if any(w in low for w in ["atomic", "原子"]):
        return "atomic_contention"
    if any(w in low for w in ["精度", "fp16", "bf16", "nan", "误差"]):
        return "precision"
    if any(w in low for w in ["cube", "mmad", "fixpipe", "matmul"]):
        return "cube_compute"
    if any(w in low for w in ["vector", "reduce", "repeat", "mask"]):
        return "vector_compute"
    return "memory_bound"


def match_causal_rules(
    cfg: RAGConfig,
    *,
    motif: str = "general",
    bottleneck: str | None = None,
    query: str = "",
    soc_family: str | None = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """State-vector matching over Causal Rule Cards (supports cross-operator Motif transfer!)."""
    conn = get_connection(cfg.db_path)
    try:
        rows = conn.execute("SELECT * FROM causal_rules").fetchall()
        q_toks = set(tokenize_for_fts(query).split()) if query else set()
        target_fam = soc_family or cfg.target_soc_family
        tier_score = {
            "tier5_header_truth": 1.35,
            "tier4_measured_complete": 1.20,
            "tier3_measured_partial": 1.00,
            "tier2_documented": 0.85,
            "tier1_source_only": 0.70,
        }

        scored = []
        for r in rows:
            s = 0.0
            # Motif match (exact motif gets strong boost; 'general' silicon physics rules apply everywhere)
            if motif and r["motif"] == motif:
                s += 3.0
            elif r["motif"] == "general":
                s += 1.4
            # Bottleneck match
            if bottleneck and r["bottleneck"] == bottleneck:
                s += 3.5
            # Hardware compat
            if r["soc_family"] in {target_fam, "generic", ""}:
                s += 0.8
            else:
                s -= 1.5
            # Query token overlap
            if q_toks:
                rtoks = set((r["tokenized"] or "").split())
                overlap = len(q_toks & rtoks)
                if overlap:
                    s += min(3.0, overlap * 0.65)
            # Seed rules bonus
            if str(r["rule_id"]).startswith("RULE-910B4") or str(r["rule_id"]).startswith("RULE-"):
                if not str(r["rule_id"]).startswith("RULE-DIST-"):
                    s += 1.0

            s *= tier_score.get(r["evidence_tier"], 0.8)
            if s > 1.2:
                scored.append((s, r))

        scored.sort(key=lambda x: (-x[0], x[1]["rule_id"]))
        out = []
        for sc, r in scored[:limit]:
            out.append({
                "rule_id": r["rule_id"],
                "title": r["title"],
                "motif": r["motif"],
                "bottleneck": r["bottleneck"],
                "soc_family": r["soc_family"],
                "precondition": r["precondition"],
                "action": r["action"],
                "pitfall": r["pitfall"],
                "api_guardrails": json.loads(r["api_guardrails"] or "[]"),
                "expected_effect": r["expected_effect"],
                "evidence_tier": r["evidence_tier"],
                "source_handle": r["source_handle"],
                "score": round(sc, 3),
            })
        return out
    finally:
        conn.close()
