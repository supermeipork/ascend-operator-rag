# 两个漏检，都在循环里

同一份 SQLite 索引，同一批 70 个用例。第一次有两项没命中。仅在运行时加入 Tree-sitter C++ 后重跑，这两项都通过了。差异出在静态分析器对循环体的识别，两次检索用的向量完全相同。

| 运行方式 | 静态检查 | 其余六组 | 合计命中 | MRR |
| --- | ---: | ---: | ---: | ---: |
| [基础环境](baseline.json) | 8 / 10 | 60 / 60 | 68 / 70 | 0.9381 |
| [加入 C++ 解析器](tree-sitter.json) | 10 / 10 | 60 / 60 | 70 / 70 | 0.9667 |

[原始用例](../../tests/eval_rag_metrics.py#L98-L108) · [循环分析实现](../../src/ascend_rag/ast_auditor.py#L298-L334) · [索引构建记录](paired-ingest.json) · [返回项目](../../README.md)

## 先看失败的代码

第 64 和 65 个用例各测一种操作。把它们放进同一个循环，就得到下面这个最小示例。静态分析只需要源码片段，无需编译。

```cpp
void k() {
    for (int i = 0; i < n; i++) {
        PipeBarrier<PIPE_ALL>();
        int x = i / stride;
    }
}
```

- [基础环境的输出](baseline-loop.json)标注 `regex-fallback`。这两项规则都依赖语法树，缺少解析器时不会执行，所以结果为空。
- [加入解析器的输出](tree-sitter-loop.json)标注 `tree-sitter-cpp`。遍历器进入循环体后，分别检查调用表达式和二元运算，产生 `pipeline_bubble` 与 `scalar_overhead` 两个提示。
- [对照输入的输出](tree-sitter-control.json)为零条。把屏障移出循环，再把除数换成常量 8，当前规则就不再提示这两项。这个对照不计入那 70 项。

这里检测的是潜在开销。要确认是否真的拖慢算子，仍需用相同输入做硬件测量。

## 复现实验

在仓库根目录打开一个新终端，使用 Python 3.12 和带 FTS5 的 SQLite。以下脚本创建独立的虚拟环境和数据库，不使用已有实验库。安装依赖需要网络，构建索引和评测使用仓库内的语料。

```bash
work=$(mktemp -d)
python3 -m venv "$work/venv"
source "$work/venv/bin/activate"
python -m pip install numpy==2.5.2 requests==2.34.2 PyYAML==6.0.4
export ASCEND_RAG_DB="$work/paired.db"
export ASCEND_RAG_NEURAL=0 ASCEND_RAG_ZMD_ENABLED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cli=src/ascend_rag/cli.py
sample='void k(){ for(int i=0;i<n;i++){ PipeBarrier<PIPE_ALL>(); int x = i / stride; } }'

python "$cli" ingest --format json
python tests/eval_rag_metrics.py
python "$cli" audit "$sample" --format json

# 保留同一个索引，只增加 C++ 解析器
python -m pip install tree-sitter==0.27.0 tree-sitter-cpp==0.23.4
python tests/eval_rag_metrics.py
python "$cli" audit "$sample" --format json
python "$cli" audit 'void k(){ PipeBarrier<PIPE_ALL>(); for(int i=0;i<n;i++){ int x = i / 8; } }' --format json
```

复核版本为 [dc3479d](https://github.com/supermeipork/ascend-operator-rag/tree/dc3479d48820a6b4343031f3c82aaa516d4cae6c)。第一次建库使用基础解析路径和 `local-hash-384` 向量。若先装 Tree-sitter 再建库，代码图谱也会改变，无法单独观察运行时解析器的影响。原始 JSON 中的耗时为单次运行记录，受系统负载和缓存影响。

## 70 / 70 能说明什么

[评测脚本](../../tests/eval_rag_metrics.py#L112-L227)包含 API、代码、硬件兼容性、历史实验与错误、优化简报、语义与源码、静态检查共七组，每组十项。它按返回顺序检查序列化结果中是否包含任一预设关键词，忽略大小写。

- `recall_at_5` 在这里表示前五项内至少命中一次的用例占比。简报和静态检查将整份响应作为一项。
- MRR 对每个用例取首个命中位置的倒数，再求平均。未命中的用例记为 0。
- 用例由项目自带，部分预期词和查询词重合。结果用于发现回归，不能外推为开放问答准确率、真实用户满意度或线上延迟。

## 为什么命中了还要读原文

[第 53 项](../../tests/eval_rag_metrics.py#L89)问“片上缓存同时读两条数据流变慢怎么加偏移错开”。在上面的环境中运行下面这条命令。

```bash
python "$cli" search '片上缓存同时读两条数据流变慢怎么加偏移错开' --no-zmd --top 5 --format json
```

[第一条结果](../../vendor/ascend-operator-rag-codex/corpus/C-enhanced/06-padv3grad.md?plain=1#L58)提到 bank conflict，已满足关键词条件。细读后会发现，作者是在解释为什么某个特定算子的主要问题是串行搬运。

[第三条结果](../../vendor/ascend-operator-rag-codex/corpus/A-local/fundamentals/bank-conflict-and-span-professional-guide.md?plain=1#L155-L168)才直接演示了如何改变两条流的起始偏移，并说明额外缓冲空间的代价。这个例子里，**命中术语和找到可操作的段落是两个判断**。若要评估回答质量，还要标注能支持答案的段落，并检查答案是否引用了正确的前提。

继续看[八次检索的排名变化](retrieval.md)。把同样四个字放到原问的句首或句尾，目标段落的向量分都为 0.335，排名却相差一位。
