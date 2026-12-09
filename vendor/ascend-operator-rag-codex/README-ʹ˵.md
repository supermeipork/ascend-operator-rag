# ascend-operator-rag-codex

这是面向华为昇腾算子开发的本地 RAG。语料使用 Markdown，检索使用零依赖的 BM25 脚本，也可通过 MCP 暴露给 Codex。

## 本次补全结果

| 内容 | 数量 | 说明 |
|---|---:|---|
| 原有基线语料 | 145 | 从原压缩包恢复，保留 A、B、B2、B3、B4、C、D 分层 |
| 历史会话文档 | 137 | 扫描 544 个归档，覆盖 2026 年 05–11 月，保留 438 轮技术讨论 |
| 本地证据文档 | 770 | 国赛目录、调优、练习题、影分身及 ZIP/RAR 内文本、表格、日志、DOCX/PDF 提取结果 |
| 算子案例卡片 | 19 | 编译报错、语义错数、UB、路由和性能退化，带来源与验证状态 |
| 性能账本记录 | 1780 | 从本地 CSV/JSON/Profiler 结果重算速度比和延迟变化 |
| 报错签名 | 166 | 编译器/运行时诊断去重索引 |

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
