# Ascend Operator RAG

**Where is this API actually defined?** Give an agent a CANN symbol and it can look up the header, find Ascend kernels that call it and read the tuning notes.

<p align="center">
  <a href="src/ascend_rag/service.py#L136-L167" title="See how the header lookup resolves a symbol"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://cdn.jsdelivr.net/gh/supermeipork/ascend-operator-rag@e671d43bc31a11a1225127d50e59558cdc2b7f0e/docs/evaluation/still/lookup.svg"><img width="100%" src="https://cdn.jsdelivr.net/gh/supermeipork/ascend-operator-rag@e671d43bc31a11a1225127d50e59558cdc2b7f0e/docs/evaluation/lookup.svg" alt="A lookup for DataCopyExtParams in CANN 9.2.1 returns kernel_struct_data_copy.h, line 187. 点击查看接口声明查询的实现。"></picture></a>
</p>

以 `DataCopyExtParams` 为例，仓库里的 CANN 9.2.1 声明把它定位到 `kernel_struct_data_copy.h` 第 **187** 行。点击上图查看查询实现，或[在本机查一遍](#在普通电脑上试跑)。

这个工具还可以把代码、调优笔记、性能采样和历史实验交给智能体，帮助它判断下一步该验证什么。

- **检索质量**　把「起始偏移」四个字从句尾挪到句首，向量分没变，目标段落却从第 2 升到第 1。[看八次检索和排序分项](docs/evaluation/retrieval.md)
- **静态分析**　同一份索引、同一批 70 个用例，为什么有两项只在装了 C++ 解析器后才命中？[复现实验](docs/evaluation/README.md) · [循环图解](docs/evaluation/loop.svg) · [循环检查源码](src/ascend_rag/ast_auditor.py#L298-L334)

## 一个问题，三种证据

假设你在排查 `DataCopyPad` 的步长设置。让模型直接补一个参数很容易，难的是确认它适用于哪个版本、哪里用了它、性能问题到底出在哪。

| 要确认的事 | 调用入口 | 返回证据 |
| --- | --- | --- |
| `DataCopyExtParams` 的字段如何声明 | `lookup_cann_header` | 版本、头文件、行号、声明片段 |
| 哪段代码使用了这组 API | `search_ascend_code` | 符号、调用关系、源码位置 |
| 这个改动值得实测吗 | `build_optimization_brief` | 采样指标、匹配规则、历史实验和待验证假设 |

打开结构体声明后，还要核对目标架构。这里的构造函数会按架构宏选择不同的步长参数类型。

## 在普通电脑上试跑

Try the lookup from the repository root with Python 3.12 and SQLite FTS5. The commands below index the bundled corpus and run offline after setup.

下面使用本地语料。安装依赖后可离线运行，无需昇腾卡、模型权重或 API 密钥。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy requests PyYAML tree-sitter tree-sitter-cpp
export ASCEND_RAG_NEURAL=0 ASCEND_RAG_ZMD_ENABLED=0
cli=src/ascend_rag/cli.py

python "$cli" ingest --format json
python "$cli" header DataCopyExtParams --kind struct --limit 1 --format json
python "$cli" code DataCopyPad --top 3 --no-zmd
python "$cli" audit 'void k(){ for(int i=0;i<n;i++){ PipeBarrier<PIPE_ALL>(); } }' --format json
python tests/eval_rag_metrics.py
```

索引默认保存在 `storage/rag.db`。如已有实验记录，先将 `ASCEND_RAG_DB` 指向一个新文件。留意检索结果的 `compat_note`，相同的 API 名可能出现在不同架构的文档中。静态检查应返回 `pipeline_bubble`，提示复核循环内的全流水线屏障。

## 检索和评测

[一次离线建库](docs/evaluation/paired-ingest.json)得到 26,030 个文档片段、6,006 条向量、11,310 条接口与平台记录，并导入 41 组历史实验。向量数与片段数口径不同。

1. [建库](src/ascend_rag/ingest.py)将文档、代码符号、接口声明和实验记录分别写入 SQLite。
2. [混合检索](src/ascend_rag/retrieval.py)结合 FTS5/BM25、向量相似度、证据等级和目标环境。结果包含来源、行号与排序信号，可追溯到原文。
3. [静态检查](src/ascend_rag/ast_auditor.py)读取 C++ 语法树，补充循环上下文。[性能分析](src/ascend_rag/profiler.py)可以读取仓库中的 [msprof 样本](tests/fixtures/msprof_910b4_cann921)。
4. [实验记录](src/ascend_rag/experiments.py)按算子和输入规格保存结果，[简报](src/ascend_rag/brief.py)把历史失败与当前指标一起交给调用方。

在[固定索引的实验](docs/evaluation/README.md)中，基础环境命中 **68/70**，加入 Tree-sitter 后命中 **70/70**。两处变化均来自静态检查。该脚本检查预设关键词，也涵盖简报和规则，不能据此推断开放问答准确率。[看一个关键词命中却要读到第三条结果的例子](docs/evaluation/README.md#为什么命中了还要读原文)。

## 接入智能体

建库后在同一环境运行。两个 stdio 模式任选一个，也可以单独启动本机 HTTP 服务。

```bash
python src/ascend_rag/mcp_server.py --profile extreme
python src/ascend_rag/mcp_server.py --profile full
python src/ascend_rag/cli.py serve --host 127.0.0.1 --port 8765
```

- [`extreme`](src/ascend_rag/mcp_server.py#L525-L542) 暴露 10 个工具，覆盖检索、声明查询、审计、简报和实验读写。它也能写入记录。
- `full` 暴露 22 个工具，增加代码查询、仓库索引、评测执行等能力。使用前核对 [runner 配置](config.yaml) 和 [执行逻辑](src/ascend_rag/runner.py)。仅在可信环境使用。
- HTTP 提供 `/health`、`/openapi.json` 与 `/mcp`。客户端示例见 [Codex](integrations/codex/config.toml.snippet)、[Claude](integrations/claude/plugin/README.md)、[Pi](integrations/pi/README.md) 与 [Antigravity](integrations/antigravity/README.md)。

<details>
<summary>可选模型、外部知识库和真机实验</summary>

基础示例使用 [384 维哈希投影](src/ascend_rag/embeddings.py)。如需本地神经向量和交叉编码器重排，可在虚拟环境运行 `python -m pip install -e '.[neural]'`，启用 `ASCEND_RAG_NEURAL=1`，另建索引。首次使用可能下载模型。用 `search --format json` 检查 `neural_backends`，确认实际使用的后端。

远程知识库由 `ASCEND_RAG_ZMD_ENABLED` 控制。[完整集成测试](tests/test_rag_eval.py)依赖远程知识库和本地 HTTP 服务，与上面的离线评测分开运行。

[设备标定工具](tools/calibrate_ascendc_910b4.py)、[实验脚本](tools/closed_loop_harness.py)和[硬件基线](corpus/hardware_baselines)用于进一步排查。测量值取决于设备、版本、输入和缓存状态，迁移环境后需要重新验证。

</details>
