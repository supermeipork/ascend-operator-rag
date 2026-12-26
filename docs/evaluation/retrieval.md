# 把「起始偏移」挪到句首，为什么就排第一了？

> 片上缓存同时读两条数据流变慢怎么加偏移错开

这是[回归集的第 53 题](../../tests/eval_rag_metrics.py#L89)。原问的[第一条结果](../../vendor/ascend-operator-rag-codex/corpus/C-enhanced/06-padv3grad.md?plain=1#L58-L65)包含 `bank conflict`，已经能让关键词检查通过。但它主要解释某个具体算子的串行瓶颈。

如果要给出通用的偏移公式和缓冲空间开销，我会引用[第 3 条的第 155–168 行](../../vendor/ascend-operator-rag-codex/corpus/A-local/fundamentals/bank-conflict-and-span-professional-guide.md?plain=1#L155-L168)。原文的示例把第 `k` 条流的起点错开 `k` 个块，`S` 条流需要额外留出 `S − 1` 个块。下面固定这个段落的文件路径和起始行，观察它在不同问法下排第几。

## 只换位置，向量分没变

| 查询 | 段落排名 | BM25 归一化分 | 向量分 |
| --- | ---: | ---: | ---: |
| 原问 | 3 | 0.821 | 0.246 |
| 原问 + 空格 + 起始偏移 | 2 | 0.821 | **0.335** |
| 起始偏移 + 空格 + 原问 | **1** | **1.000** | **0.335** |

后两次查询包含相同的字和词，只换了顺序。两条检索路径对这个变化的反应不同。

- **全文检索**先[切分中文](../../src/ascend_rag/db.py#L39-L50)，再[按出现顺序取前 18 个去重词项](../../src/ascend_rag/retrieval.py#L176-L181)。原问已经占满 18 个位置，末尾再加词不会改变传给 FTS5 的内容。放到句首后，`起始`、`偏移` 等组合进入检索式。
- **本地向量**按[单字和相邻字对](../../src/ascend_rag/embeddings.py#L31-L57)累计特征。空格隔开两段中文，交换两段的位置保留了这组特征。这里用的是 `local-hash-384`，没有启用神经重排。

[排序器](../../src/ascend_rag/retrieval.py#L312-L342)还参考环境兼容性和证据等级。表中 BM25 分数按[每次查询的候选集](../../src/ascend_rag/retrieval.py#L210-L230)归一化。1.000 表示该段在这次词法检索中拿到最高分。

## 只给模型前三条，会漏掉什么？

围绕同一个问题试了七种问法，又加了一条词序对照。八次里，目标段落有 **2 次排第一，7 次进入前三，8 次进入前五**。下表第 5 行把需求写得更完整，却恰好会被前三条的截断策略漏掉。

| # | 输入 | 目标排名 |
| ---: | --- | ---: |
| 1 | 片上缓存同时读两条数据流变慢怎么加偏移错开 | 3 |
| 2 | 原问后加「起始偏移」 | 2 |
| 3 | 原问后加「相位错开」 | 2 |
| 4 | 原问后加「额外空间」 | 3 |
| 5 | 两条数据流同时读片上缓存，怎么错开起始地址，额外需要多少空间 | **5** |
| 6 | 多流起始偏移 bank conflict | 3 |
| 7 | 两条数据流怎么错开起始偏移，需要增加多少缓冲空间 | 1 |
| 8 | 原问前加「起始偏移」 | 1 |

这是读过原文后构造的单题诊断，改写可能带入标题中的词。其他段落也可能提供有用信息。要决定实际传几条给模型，还需要用独立问题标注可引用段落，比较相同上下文预算下的答案和引用质量。

## 复现八次检索

先按[离线实验](README.md#复现实验)建库，保留同一个终端和数据库。在仓库根目录执行下列命令。脚本读取[记录文件](rankings.json)中的问句和目标位置，重新检索并逐条核对排名。

```bash
PYTHONPATH=src python - <<'PY'
import json
from pathlib import Path
from ascend_rag.config import load_config
from ascend_rag.service import AscendRAGService

log = json.loads(Path("docs/evaluation/rankings.json").read_text(encoding="utf-8"))
service = AscendRAGService(load_config())
target = log["target"]
for case in log["runs"]:
    response = service.search_cann_docs(case["query"], include_zmd=False, top=5)
    hits = response["results"]
    rank = next((i for i, hit in enumerate(hits, 1)
                 if hit["handle"] == target["handle"] and hit["line"] == target["line"]), None)
    print(rank, case["query"], hits[rank - 1]["signals"] if rank else "前五条未找到")
    if rank != case["target_rank"]:
        raise SystemExit(f"记录的排名为 {case['target_rank']}，请核对语料和检索配置")
PY
```

[查看 40 条候选的标题与排序分项](rankings.json) · [返回 70 项回归实验](README.md) · [返回项目](../../README.md)
