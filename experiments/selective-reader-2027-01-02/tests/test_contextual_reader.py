import hashlib
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "contextual_reader_experiment", ROOT / "studies/models/rag_upgrade/contextual_reader.py"
)
assert SPEC is not None and SPEC.loader is not None
READER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(READER)
ContextualReader = READER.ContextualReader
legal_span = READER.legal_span


class SpanTests(unittest.TestCase):
    def test_streaming_checksum_across_block_boundary(self):
        data = b"safer evidence" * 100_000
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.bin"
            path.write_bytes(data)
            self.assertEqual(READER.checksum(path), hashlib.sha256(data).hexdigest())
            path.write_bytes(b"")
            self.assertEqual(READER.checksum(path), hashlib.sha256(b"").hexdigest())

    def test_missing_optional_dependencies_only_block_inference(self):
        with patch.dict(sys.modules, {"onnxruntime": None, "tokenizers": None}):
            with self.assertRaisesRegex(RuntimeError, "optional requirements-contextual"):
                ContextualReader(Path("unused"))
            self.assertEqual(legal_span(np.array([0.0, 1.0]), np.array([0.0, 2.0]), [1]), (1, 1, 3.0))

    def test_legal_outer_sum_not_independent_argmax(self):
        st = np.array([0.0, 0.0, 8.0, 1.0, 0.0])
        en = np.array([0.0, 100.0, 1.0, 9.0, 0.0])
        self.assertEqual(legal_span(st, en, [1, 2, 3, 4]), (1, 1, 100.0))
        en[1] = 0.0
        self.assertEqual(legal_span(st, en, [1, 2, 3, 4]), (2, 3, 17.0))

    def test_limit_and_order(self):
        st = np.array([0.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        en = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0])
        a, b, s = legal_span(st, en, [1, 2, 3, 4, 5, 6], max_span_tokens=2)
        self.assertLessEqual(a, b)
        self.assertLess(b - a, 2)
        self.assertIsNone(legal_span(st, en, []))

    def test_pinned_actual_cpu_inference_and_source_verification(self):
        model_dir = os.environ.get("RAG_QA_MODEL_DIR")
        if not model_dir:
            self.skipTest("Set RAG_QA_MODEL_DIR to local pinned checkpoint")
        r = ContextualReader(Path(model_dir))
        text = "The East Hall library opened in May 2018. The archive is in Chennai."
        a = r.read("When did the library open?", [{"doc": 4, "text": text}])
        self.assertEqual(a["doc"], 4)
        self.assertEqual(a["quote"], text[a["start"] : a["end"]])
        self.assertIn("2018", a["quote"])
        self.assertGreater(a["margin"], 0)
        bad = r.read("When was the satellite launched?", [{"doc": 4, "text": text}])
        self.assertLess(bad["margin"], a["margin"])
        self.assertIsNone(r.read("When did it open?", []))
        with self.assertRaises(ValueError):
            r.read("a" * 251, [{"doc": 0, "text": text}])


if __name__ == "__main__":
    unittest.main()
