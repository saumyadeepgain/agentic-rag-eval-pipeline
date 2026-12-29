"""Optional parity check against the repository's native lexical baseline (no API calls).

Run from the repository root after installing that repository's normal offline
runtime dependencies. The separate comparison itself does not require these.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts import retrieval_comparison as comparison


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-dir", type=Path, default=Path("data/ragbench_samples"))
    args = parser.parse_args(argv)
    # Lazy imports: none of these functions initiate a provider/model/index call.
    from scripts.prepare_ragbench import convert

    from src.evaluator import retrieval_metrics
    from src.retriever import BM25Index, rank_indices

    docs, queries, _ = comparison.load_samples(args.samples_dir, text_mode="rendered")
    native_docs, native_queries = convert(args.samples_dir, list(comparison.DOMAINS))
    assert docs == [row["text"] for row in native_docs], "Different corpus text/order"
    assert [q["query"] for q in queries] == [q["question"] for q in native_queries], "Different queries/order"
    positions = {row["doc_id"]: i for i, row in enumerate(native_docs)}
    assert [q["gold"] for q in queries] == [[positions[x] for x in q["gold_doc_ids"]] for q in native_queries], (
        "Different associated document labels"
    )
    original = BM25Index(docs)
    candidate = comparison.BM25Index(docs)
    for q in queries:
        expected = original.scores(q["query"])
        actual = candidate.scores(q["query"])
        np.testing.assert_array_equal(actual, expected)
        ranking = comparison.rank_indices(actual)
        assert ranking == rank_indices(expected, len(docs), positive_only=True), "Different ranking"
        assert comparison.metric_values(ranking, q["gold"]) == retrieval_metrics(ranking, q["gold"], [1, 5, 10])
    print(f"PASS: {len(queries)} exact BM25 score vectors, rankings, gold labels and metrics")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
