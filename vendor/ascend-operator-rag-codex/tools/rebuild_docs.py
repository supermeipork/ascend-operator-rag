import json
from pathlib import Path

KB=Path(__file__).resolve().parent.parent
CORPUS=KB/'corpus'
DATA=KB/'data'
summary=json.loads((DATA/'enrichment-summary.json').read_text(encoding='utf-8'))
session_summary=json.loads((DATA/'session-summary.json').read_text(encoding='utf-8'))
local_summary=json.loads((DATA/'local-summary.json').read_text(encoding='utf-8'))
baseline=json.loads((DATA/'baseline-manifest.json').read_text(encoding='utf-8'))

def files_in(folder):
    return sorted(p.relative_to(CORPUS).as_posix() for p in (CORPUS/folder).rglob('*.md'))

base_folders=['A-local','B-official','B2-cann','B3-github','B4-community','C-enhanced','D-official-ops-deep','D-best-practices','D-anti-regression']
labels={
 'A-local':'本地一手资料、运行单、补丁和校验记录',
 'B-official':'华为官方开发、Tiling、编译部署与开源仓资料',
 'B2-cann':'CANN 调用、注册、GE、故障码与版本资料',
 'B3-github':'官方样例仓、调试文档和标注的社区学习资料',
 'B4-community':'社区教程、硬件速查和性能方法，保留来源层级',
 'C-enhanced':'10 个国赛算子的结构化语义、瓶颈、优化与验收档案',
 'D-official-ops-deep':'10 个重点算子的官方仓深度说明',
 'D-best-practices':'搬运、内存、Bank、流水、Tiling 与融合性能案例',
 'D-anti-regression':'已证伪优化、提交前检查和决策流程',
}
readme=f'''# ascend-operator-rag-codex

这是面向华为昇腾算子开发的本地 RAG。语料使用 Markdown，检索使用零依赖的 BM25 脚本，也可通过 MCP 暴露给 Codex。

## 本次补全结果

| 内容 | 数量 | 说明 |
|---|---:|---|
| 原有基线语料 | {summary['baseline_documents']} | 从原压缩包恢复，保留 A、B、B2、B3、B4、C、D 分层 |
| 历史会话文档 | {summary['conversation_documents']} | 扫描 544 个归档，覆盖 2026 年 05–11 月，保留 438 轮技术讨论 |
| 本地证据文档 | {summary['local_documents']} | 国赛目录、调优、练习题、影分身及 ZIP/RAR 内文本、表格、日志、DOCX/PDF 提取结果 |
| 算子案例卡片 | {summary['curated_cases']} | 编译报错、语义错数、UB、路由和性能退化，带来源与验证状态 |
| 性能账本记录 | {summary['performance_pairs']} | 从本地 CSV/JSON/Profiler 结果重算速度比和延迟变化 |
| 报错签名 | {summary['error_signatures']} | 编译器/运行时诊断去重索引 |

本地 Unicode 读取恢复了原包中的 3 个乱码中文文件名，原 ZIP 保持不变。RAR `261130-赛题.rar` 的 Windows 解包只完成部分条目，清单标明了这一限制。


当前会话归档没有回灌到语料，避免把本次生成过程混入历史材料。2026 年 12 月其他已存在的归档仍被扫描。

## 使用

```bash
python3 tools/search_kb.py "LayerNormV3 op_util.h opbuild" --top 8
python3 tools/search_kb.py "MultilabelMarginLoss 几何平均 退化" --top 8
python3 tools/search_kb.py "StridedSliceGrad ACL 507035 UB" --top 8
python3 tools/search_kb.py "QuantUpdateScatter reciprocal_scale" --json
```

搜索会返回 `corpus/` 下的相对路径和标题。案例卡片位于 `G-case-library/`，逐点性能位于 `G-case-library/performance-ledger.md`，报错索引位于 `G-case-library/error-signatures.md`。

## MCP

```toml
[mcp_servers.ascend-kb]
command = "python3"
args = ["/ABSOLUTE/PATH/ascend-operator-rag-codex/tools/mcp_server.py"]
```

工具为 `search_kb(query, top)` 和 `read_doc(path)`。MCP 服务器每次启动时重新扫描 Markdown，不需要预建向量索引。

## 证据状态

- `baseline_claims_retained` 表示原有语料中的结论，需结合其来源层级使用。
- `conversation_report` 表示历史对话中的处理记录，不能自动当作设备实测。
- `local_record`、`local_device_records` 表示国赛目录中的结果文件或报告。
- `source_and_host_checked`、`cpu_and_source_checked` 表示源码、Host 逻辑或 CPU/portable 检查完成，仍要区分是否有 NPU 计时。
- `inconclusive_harness_difference`、`conflicting_requires_revalidation`、`simulation_only` 表示存在口径差异、版本冲突或只有模拟结果，检索回答时必须保留限制。

## 目录

- `corpus/A-local` 至 `corpus/D-anti-regression`：原有分层语料。
- `corpus/E-session-conversations`：按月份和会话 ID 保存的历史对话摘录。
- `corpus/F-local-evidence`：按内容 SHA-256 去重的国赛本地证据快照。
- `corpus/G-case-library`：人工整理的案例卡片、性能账本和报错签名。
- `data/sources.jsonl`：每份文档的来源、哈希、算子和验证状态。
- `data/benchmarks.jsonl`：逐点性能计算结果。
- `data/cases.jsonl`：案例卡片结构化记录。
- `data/session-manifest.jsonl`、`data/local-manifest.jsonl`：会话和本地文件清单。

## 更新方法

```bash
python3 tools/enrich_kb.py --stage all
python3 tools/derive_kb.py
python3 tools/rebuild_docs.py
```

重新生成只会清理 `corpus/E-session-conversations`、`corpus/F-local-evidence` 和 `corpus/G-case-library`，不会删除国赛原始目录。
'''
(KB/'README-使用说明.md').write_text(readme,encoding='utf-8')

index=['# ascend-kb 索引','','检索首选 `tools/search_kb.py` 或 MCP `search_kb`。本索引记录当前包的来源层级和增量资料。','',f'当前 Markdown 文档约 {summary["corpus_documents"]} 篇，包含 {summary["baseline_documents"]} 篇原有基线、{summary["conversation_documents"]} 篇历史会话、{summary["local_documents"]} 篇本地证据和 {summary["curated_cases"]} 张案例卡片。','']
for folder in base_folders:
    files=files_in(folder)
    index += [f'## {folder}',f'共 {len(files)} 篇，{labels[folder]}。','']
    for f in files:
        index.append(f'- `{f}`')
    index.append('')
for folder,desc in [('E-session-conversations','历史会话中与算子开发、报错、优化和性能有关的摘录。'),('F-local-evidence','国赛工作区和压缩包内的报告、表格、日志、DOCX/PDF 文本快照。'),('G-case-library','按算子整理的问题、原因、修复、验证状态、性能账本和报错签名。')]:
    files=files_in(folder)
    index += [f'## {folder}',f'共 {len(files)} 篇，{desc}','']
    for f in files:
        index.append(f'- `{f}`')
    index.append('')
index += ['## 结构化数据','','- `data/sources.jsonl`：文档来源和验证状态。','- `data/benchmarks.jsonl`：由本地记录重算的逐点速度比。','- `data/cases.jsonl`：19 张人工复核案例卡片。','- `data/error-signatures.jsonl`：166 个去重后的诊断签名。','- `data/baseline-manifest.json`：原始压缩包文件哈希和中文文件名恢复记录。','', '## 使用边界','','搜索结果同时可能命中官方资料、历史会话和本地实测。回答性能数字时先读取案例卡片和来源文件，区分 NPU 实测、CPU/portable 检查、Host 驱动复现和待验证推断。']
(KB/'INDEX.md').write_text('\n'.join(index)+'\n',encoding='utf-8')
print(json.dumps({'readme':str(KB/'README-使用说明.md'),'index':str(KB/'INDEX.md'),'base_files':sum(len(files_in(x)) for x in base_folders),'all_markdown':len(list(CORPUS.rglob('*.md')))},ensure_ascii=False))
