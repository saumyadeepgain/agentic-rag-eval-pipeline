"""Dependency-light tests for the additive offline comparison."""

from __future__ import annotations

import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.retrieval_comparison import (
    BM25Index,
    content_terms,
    evaluate,
    load_samples,
    metric_values,
    rank_indices,
    render_table,
    rrf_scores,
    tfidf_scores,
)

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


class RetrievalComparisonTests(unittest.TestCase):
    def test_bm25_tokenization_positive_filters_and_ties(self):
        self.assertEqual(content_terms("What is 42? Orchard, ORCHARD!"), ["42", "orchard", "orchard"])
        index = BM25Index(["Orchard", "Orchard", "Generic"])
        self.assertEqual(rank_indices(index.scores("orchard")), [0, 1])
        self.assertEqual(rank_indices(index.scores("unknown")), [])
        np.testing.assert_array_equal(index.scores("orchard orchard"), index.scores("orchard"))

    def test_tie_order_not_labels_and_nonfinite_rejected(self):
        self.assertEqual(rank_indices([0, 1, 1, -1, 2]), [4, 1, 2])
        with self.assertRaises(ValueError):
            rank_indices([0, float("nan")])
        with self.assertRaises(ValueError):
            rank_indices([[1]])

    def test_reciprocal_rank_fusion_one_based_and_duplicate_safe(self):
        scores = rrf_scores([[2, 2, 1], [1, 0]], 4, k=60)
        self.assertAlmostEqual(scores[1], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(scores[2], 1 / 61)
        self.assertAlmostEqual(scores[0], 1 / 62)
        self.assertEqual(rank_indices(scores), [1, 2, 0])
        with self.assertRaises(ValueError):
            rrf_scores([[4]], 4)

    def test_metric_recall_ndcg_and_mrr_at_different_cutoffs(self):
        metrics = metric_values([9, 1, 1, 2], [1, 2, 3], (1, 2, 5))
        self.assertEqual(metrics["recall@1"], 0)
        self.assertAlmostEqual(metrics["recall@2"], 1 / 3)
        self.assertAlmostEqual(metrics["recall@5"], 2 / 3)
        self.assertEqual(metrics["mrr"], 1 / 2)
        self.assertAlmostEqual(metrics["ndcg@5"], (1 / math.log2(3) + 1 / 2) / (1 + 1 / math.log2(3) + 1 / 2))
        self.assertEqual(metric_values([], [1])["mrr"], 0)
        with self.assertRaises(ValueError):
            metric_values([1], [])

    def test_table_rendering_and_source_id_order(self):
        raw = '[["Year", "Income"], ["2020", "5"]]'
        self.assertEqual(render_table(raw), "| Year | Income |\n| 2020 | 5 |")
        self.assertEqual(render_table("plain sentence"), "plain sentence")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            counts = {"finance": [3] * 9 + [2], "biomedical": [5] * 10, "legal": [1] * 10}
            for domain, per_query in counts.items():
                rows = [{"question": f"{domain} q{i}", "documents": [raw] * size} for i, size in enumerate(per_query)]
                (root / f"{domain}_10.json").write_text(json.dumps(rows), encoding="utf-8")
            docs, queries, provenance = load_samples(root)
            self.assertEqual((len(docs), len(queries)), (89, 30))
            self.assertEqual(queries[0]["gold"], [0, 1, 2])
            self.assertEqual(queries[10]["gold"], list(range(29, 34)))
            self.assertEqual(queries[-1]["gold"], [88])
            self.assertEqual(provenance["table_documents"], 89)
            raw_docs, _, _ = load_samples(root, text_mode="raw")
            self.assertEqual(raw_docs[0], raw)

    def test_non_mapping_record_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "finance_10.json").write_text(json.dumps([None] * 10), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid record"):
                load_samples(root)

    def test_corrupted_sample_count_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "finance_10.json").write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly 10"):
                load_samples(root)

    @unittest.skipUnless(HAS_SKLEARN, "optional TF-IDF comparison dependency missing")
    def test_tfidf_and_fusion_share_gold_and_positive_rankings(self):
        docs = ["orchard apples", "orchard apples", "marine ocean", "unrelated data"]
        queries = [{"query": "orchard apples", "id": "q1", "domain": "synthetic", "gold": [0, 1]}]
        summary, ranks = evaluate(docs, queries)
        for method, group in summary.items():
            self.assertEqual(group["Overall"]["recall@5"], 1.0, method)
            self.assertEqual(group["synthetic"]["queries"], 1)
            self.assertEqual(ranks["q1"][method][:2], [0, 1])
        np.testing.assert_array_equal(tfidf_scores(["the", "and"], ["x"], "word", (1, 2)), [[0, 0]])

    @unittest.skipUnless(HAS_SKLEARN, "optional TF-IDF comparison dependency missing")
    def test_missing_gold_rejected(self):
        docs = ["orchard apples", "marine ocean"]
        with self.assertRaises(ValueError):
            evaluate(docs, [{"query": "orchard", "id": "q1", "domain": "synthetic", "gold": [5]}])


if __name__ == "__main__":
    unittest.main()
