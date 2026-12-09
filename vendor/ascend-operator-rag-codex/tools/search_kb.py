#!/usr/bin/env python3
"""Search the Ascend operator corpus using BM25 and source metadata."""
import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

CORPUS = Path(__file__).resolve().parent.parent / "corpus"
IDENTIFIER = re.compile(r"[a-z0-9_][a-z0-9_.-]*")


def tokenize(text):
    text = text.lower()
    tokens = []
    for word in IDENTIFIER.findall(text):
        word = word.rstrip(".-")
        tokens.append(word)
        tokens.extend(part for part in re.split(r"[_.-]", word) if len(part) > 1 and part != word)
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        tokens.extend(run)
        tokens.extend(run[i:i+2] for i in range(len(run)-1))
    return tokens


def split_chunks(path, text):
    heading = []
    lines = []
    fenced = None
    for number, line in enumerate(text.splitlines(), 1):
        fence = re.match(r"^\s*(`{3,}|~{3,})", line)
        match = re.match(r"^(#{1,6})\s+(.+)", line) if fenced is None else None
        if match or (lines and size + len(line) > 4200):
            body = "\n".join(lines).strip()
            if body:
                yield {"file": path, "heading": " > ".join(title for _, title in heading), "line": start, "text": body}
            lines = []
        if match:
            level = len(match[1])
            heading = [(depth, title) for depth, title in heading if depth < level]
            heading.append((level, match[2].strip()))
        else:
            if not lines:
                start, size = number, 0
            lines.append(line)
            size += len(line) + 1
        if fence:
            if fenced is None:
                fenced = fence[1][0]
            elif fenced == fence[1][0]:
                fenced = None
    if lines and (body := "\n".join(lines).strip()):
        yield {"file": path, "heading": " > ".join(title for _, title in heading), "line": start, "text": body}


def load_corpus(root):
    root = Path(root)
    manifest = root.parent / "data" / "sources.jsonl"
    metadata = {}
    if manifest.is_file():
        with manifest.open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                metadata[record["corpus_file"]] = record
    for file in sorted(root.rglob("*.md")):
        path = file.relative_to(root).as_posix()
        source = metadata.get(path, {})
        try:
            text = file.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as error:
            print(f"skipped {path}: {error}", file=sys.stderr)
            continue
        if source.get("source_type") == "curated_case":
            title, _, body = text.partition("\n")
            chunks = [{"file": path, "heading": title.removeprefix("# "), "line": 2, "text": body.strip()}]
        else:
            chunks = split_chunks(path, text)
        for chunk in chunks:
            yield {**chunk, "source_id": source.get("source_id"), "source_type": source.get("source_type"), "verification_status": source.get("verification_status")}


def excerpt(body, query, limit):
    if len(body) <= limit:
        return body
    needle = max((word for word in query if len(word) >= 3 and word in body.lower()), key=len, default="")
    start = max(0, body.lower().find(needle) - limit // 4)
    return ("…" if start else "") + body[start:start+limit].rstrip() + "…"


class SearchIndex:
    def __init__(self, root=CORPUS):
        self.docs = list(load_corpus(root))
        self.postings = defaultdict(list)
        lengths = []
        for index, doc in enumerate(self.docs):
            counts = Counter(tokenize(doc["heading"] + "\n" + doc["text"]))
            lengths.append(sum(counts.values()))
            for term, count in counts.items():
                self.postings[term].append((index, count))
        average = sum(lengths) / max(len(lengths), 1) or 1
        self.norm = [1.5 * (0.25 + 0.75 * length / average) for length in lengths]

    def search(self, query, top=8, max_chars=1200, layer=None):
        terms = set(tokenize(query))
        scores = defaultdict(float)
        for term in sorted(terms):
            postings = self.postings.get(term, ())
            if not postings:
                continue
            idf = math.log1p((len(self.docs) - len(postings) + 0.5) / (len(postings) + 0.5))
            for index, count in postings:
                scores[index] += idf * count * 2.5 / (count + self.norm[index])
        ranked = []
        for index, score in scores.items():
            doc = self.docs[index]
            if layer and doc["file"].split("/", 1)[0] != layer:
                continue
            if doc["source_type"] == "curated_case":
                score *= 1.45
            elif doc["source_type"] == "conversation":
                score *= 0.72
            elif doc["source_type"] in {"error_index", "execution_log"}:
                score *= 0.85
            ranked.append((score, index))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        results = []
        for score, index in ranked[:max(0, top)]:
            doc = self.docs[index]
            body = doc["text"]
            preview = body[:max_chars] if doc["source_type"] == "curated_case" else excerpt(body, terms, max_chars)
            results.append({**doc, "score": round(score, 2), "text": preview})
        return results


def format_results(results):
    return "\n\n".join(
        f"== [{row['score']}] {row['file']}:{row['line']} :: {row['heading']}\n"
        f"{row['source_id'] or ''} {row['verification_status'] or ''}\n{row['text']}"
        for row in results
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--layer")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--max-chars", type=int, default=1200)
    args = parser.parse_args()
    index = SearchIndex(args.corpus)
    if not index.docs:
        print(f"corpus is empty: {args.corpus}", file=sys.stderr)
        return 1
    results = index.search(args.query, args.top, args.max_chars, args.layer)
    print(json.dumps(results, ensure_ascii=False, indent=2) if args.json else format_results(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
