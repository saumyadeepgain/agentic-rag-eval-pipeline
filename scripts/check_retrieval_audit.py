"""Run with python -m scripts.check_retrieval_audit from the repository root."""
import unittest

import numpy as np

from scripts.retrieval_audit import audit, fuse, rank


class AuditTests(unittest.TestCase):
    def test_ties_and_missing_hits(self):
        self.assertEqual(rank(np.array([2, 0, 2, 1])), [0, 2, 3])
        scores = fuse(np.array([0, 1, 2]), np.array([0, 1, 0]))
        self.assertEqual(rank(scores), [1, 2])
        self.assertAlmostEqual(scores[1], 1/62 + 1/61)

    def test_partial_recall_and_unknown_label(self):
        documents = [dict(doc_id="a", text="river"), dict(doc_id="b", text="xyzzy")]
        query = dict(gold_doc_ids=["a", "b"], query_id="x", question="river",
                     metadata=dict(domain="finance"))
        for row in audit(documents, [query]):
            self.assertEqual(row["missed_at5"], "b")
            self.assertEqual(row["recall@5"], 0.5)
        with self.assertRaises(ValueError):
            audit(documents, [dict(query, gold_doc_ids=["missing"])])


if __name__ == "__main__":
    unittest.main()
