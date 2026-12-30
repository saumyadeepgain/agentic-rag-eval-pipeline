"""Inspect query-level misses on complete RAGBench documents without calling a model."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from scripts.prepare_ragbench import DOMAINS, convert

CUTOFFS = (1, 5, 10)


def rank(scores):
    """Break ties in corpus order. Zero similarity provides no evidence."""
    return [i for i in np.argsort(-scores, kind="stable") if scores[i] > 0]


def fuse(*scores):
    """Reciprocal rank fusion over the positive results of each retriever."""
    result = np.zeros_like(scores[0], dtype=float)
    for values in scores:
        for position, index in enumerate(rank(values), start=1):
            result[index] += 1 / (60 + position)
    return result


def similarities(documents, questions, analyzer):
    words = analyzer == "word"
    vectorizer = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=(1, 2) if words else (3, 5),
        sublinear_tf=True,
        stop_words="english" if words else None,
    )
    matrix = vectorizer.fit_transform([d["text"] for d in documents])
    return (vectorizer.transform([q["question"] for q in questions]) @ matrix.T).toarray()


def audit(documents, questions):
    ids = [d["doc_id"] for d in documents]
    if not ids or len(ids) != len(set(ids)) or not questions:
        raise ValueError("Expected unique documents and at least one question")
    words = similarities(documents, questions, "word")
    chars = similarities(documents, questions, "char_wb")
    rows = []
    for q, w, c in zip(questions, words, chars, strict=True):
        gold = set(q["gold_doc_ids"])
        if not gold or not gold.issubset(ids):
            raise ValueError(f"Check relevance labels for {q['query_id']}")
        for method, scores in (("Words", w), ("Characters", c), ("Fusion", fuse(w, c))):
            hits = [ids[i] for i in rank(scores)[: max(CUTOFFS)]]
            row = {"domain": q["metadata"]["domain"], "query": q["query_id"], "method": method}
            for k in CUTOFFS:
                row[f"recall@{k}"] = len(gold.intersection(hits[:k])) / len(gold)
            row["top5"] = " ".join(hits[:5])
            row["missed_at5"] = " ".join(sorted(gold.difference(hits[:5])))
            rows.append(row)
    return rows


def report(rows):
    print("| Scope | Method | Queries | R@1 | R@5 | R@10 | Zero hits at 5 |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for domain in ["All", *DOMAINS]:
        for method in ("Words", "Characters", "Fusion"):
            group = [r for r in rows if r["method"] == method and domain in ("All", r["domain"])]
            recalls = " | ".join(f"{mean(r[f'recall@{k}'] for r in group):.1%}" for k in CUTOFFS)
            misses = sum(r["recall@5"] == 0 for r in group)
            print(f"| {domain.capitalize()} | {method} | {len(group)} | {recalls} | {misses} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=Path("data/ragbench_samples"))
    parser.add_argument("--out", type=Path, default=Path("retrieval_audit.csv"))
    args = parser.parse_args()
    rows = audit(*convert(args.samples, list(DOMAINS)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report(rows)


if __name__ == "__main__":
    main()
