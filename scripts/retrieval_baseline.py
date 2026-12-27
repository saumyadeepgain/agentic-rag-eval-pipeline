"""Measure BM25 over complete documents in the bundled RAGBench excerpts."""

from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from scripts.prepare_ragbench import DOMAINS, convert
from src.evaluator import retrieval_metrics
from src.retriever import BM25Index, rank_indices


def evaluate(documents: list[dict[str, Any]], questions: list[dict[str, Any]]) -> str:
    ids = [row["doc_id"] for row in documents]
    known = set(ids)
    if not questions or not ids or len(known) != len(ids):
        raise ValueError("Supply questions and a nonempty corpus with unique document IDs")
    index = BM25Index([row["text"] for row in documents])
    rows = defaultdict(list)
    for q in questions:
        gold = set(q["gold_doc_ids"])
        if not gold or not gold.issubset(known):
            raise ValueError(f"Missing relevance labels or documents for {q['query_id']}")
        order = rank_indices(index.scores(q["question"]), len(ids), positive_only=True)
        scores = retrieval_metrics([ids[i] for i in order], gold, [1, 5])
        rows[q["metadata"]["domain"]].append(scores)
        rows["Overall"].append(scores)

    lines = [
        f"{len(ids)} documents, {len(questions)} questions",
        "",
        "| Domain | Questions | Recall@1 | Recall@5 | MRR | nDCG@5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in sorted(rows, key=lambda key: key == "Overall"):
        group = rows[name]
        means = [mean(r[key] for r in group) for key in ("recall@1", "recall@5", "mrr", "ndcg@5")]
        metrics = " | ".join(f"{value:.3f}" for value in means)
        lines.append(f"| {name.capitalize()} | {len(group)} | {metrics} |")
    return "\n".join(lines)


if __name__ == "__main__":
    samples = Path(__file__).resolve().parents[1] / "data" / "ragbench_samples"
    print(evaluate(*convert(samples, list(DOMAINS))))
