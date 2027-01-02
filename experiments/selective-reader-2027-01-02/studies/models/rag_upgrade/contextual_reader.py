"""CPU-only optional contextual span reader, pinned quantized ONNX checkpoint.
No model download or network at inference, no pickle loading or external model
code. Input/answer stays local. This is an imported pretrained model, not a new
trained model or browser deployment. The small browser reader remains usable
without these dependencies.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

MODEL_REV = "7c9f69b7e6228375169a4553bcfa6639152e3a69"
TOKENIZER_SHA = "7b62d797c95d1563d3467f48daad0eca3e150f2d587e7e687b557c9ef1b25473"
MODEL_SHA = "4db70e7a019e32bf652fb9d30a5c24d18b6949fae2f1dd00d9fe6d43052b77cd"


def checksum(path):
    # Streaming SHA-256 also works on Python 3.10 (hashlib.file_digest arrived in 3.11).
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def legal_span(start_logits, end_logits, valid, max_span_tokens=30):
    """Return token indices and logit sum over all legal start/end pairs."""
    valid = np.asarray(valid, dtype=np.int64)
    if not len(valid):
        return None
    # Explicit broadcasting is essential: advanced indexing [i,None,valid]
    # places the advanced axis first; it would not make the desired outer sum.
    score = start_logits[valid][:, None] + end_logits[valid][None, :]
    legal = (valid[None, :] >= valid[:, None]) & (valid[None, :] - valid[:, None] < max_span_tokens)
    score = np.where(legal, score, -np.inf)
    j, k = np.unravel_index(np.argmax(score), score.shape)
    return int(valid[j]), int(valid[k]), float(score[j, k])


class ContextualReader:
    def __init__(self, root: Path):
        # The span logic and offline unit tests must remain usable without optional model dependencies.
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Contextual inference requires the optional requirements-contextual.txt dependencies."
            ) from exc

        root = Path(root)
        for p, d in [("model_quantized.onnx", MODEL_SHA), ("tokenizer.json", TOKENIZER_SHA)]:
            if checksum(root / p) != d:
                raise ValueError("Model artifact checksum mismatch: " + p)
        self.tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tok.enable_truncation(max_length=384, stride=96, strategy="only_second")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(root / "model_quantized.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )
        if [i.name for i in self.session.get_inputs()] != ["input_ids", "attention_mask"]:
            raise ValueError("Unexpected pinned model signature")
        self.pad = self.tok.token_to_id("<pad>")

    def read(self, question, retrieved_contexts):
        if not isinstance(question, str) or not 0 < len(question.strip()) <= 250:
            raise ValueError("Question requires 1–250 characters.")
        if not isinstance(retrieved_contexts, list) or len(retrieved_contexts) > 3:
            raise ValueError("Pass at most three retrieved contexts.")
        windows = []
        nchar = 0
        for context in retrieved_contexts:
            text = context["text"]
            doc = context["doc"]
            if not isinstance(text, str) or not isinstance(doc, int):
                raise ValueError("Invalid context")
            nchar += len(text)
            if nchar > 30000:
                raise ValueError("Context budget exceeded (30,000 characters).")
            if not text.strip():
                continue
            encoding = self.tok.encode(question, text)
            for chunk in [encoding, *encoding.overflowing]:
                windows.append((doc, text, chunk))
        if len(windows) > 80:
            raise ValueError("Tokenizer window budget exceeded.")
        if not windows:
            return None
        best = None
        for start in range(0, len(windows), 8):
            batch = windows[start : start + 8]
            length = max(len(e.ids) for _, _, e in batch)
            ids = np.full((len(batch), length), self.pad, dtype=np.int64)
            masks = np.zeros((len(batch), length), dtype=np.int64)
            for i, (_, _, e) in enumerate(batch):
                ids[i, : len(e.ids)] = e.ids
                masks[i, : len(e.ids)] = e.attention_mask
            start_logit, end_logit = self.session.run(
                ["start_logits", "end_logits"], {"input_ids": ids, "attention_mask": masks}
            )
            if not np.isfinite(start_logit).all() or not np.isfinite(end_logit).all():
                raise ValueError("Non-finite model output; cannot answer.")
            for i, (doc, text, e) in enumerate(batch):
                valid = np.asarray(
                    [
                        n
                        for n, (sid, (a, b)) in enumerate(zip(e.sequence_ids, e.offsets, strict=True))
                        if sid == 1 and b > a
                    ],
                    dtype=np.int64,
                )
                if not len(valid):
                    continue
                # Evaluate every legal span up to 30 tokens, not separate argmax
                # starts/ends (which can yield invalid reversed spans).
                j, k, span_score = legal_span(start_logit[i], end_logit[i], valid)
                raw = float(span_score - start_logit[i, 0] - end_logit[i, 0])
                left = e.offsets[j][0]
                right = e.offsets[k][1]
                if not 0 <= left < right <= len(text):
                    continue
                while left < right and text[left].isspace():
                    left += 1
                while right > left and text[right - 1].isspace():
                    right -= 1
                if not left < right:
                    continue
                item = {
                    "doc": doc,
                    "start": left,
                    "end": right,
                    "quote": text[left:right],
                    "margin": raw,
                    "offset_unit": "unicode_codepoint",
                }
                if best is None or raw > best["margin"]:
                    best = item
        return best


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument(
        "input_json", type=Path, help="Private local JSON {question, sources:[text,...]}; no remote transfer."
    )
    ap.add_argument(
        "--threshold", type=float, required=True, help="Acceptance margin; select before test using calibration report."
    )
    ap.add_argument("--binary", default="node")
    args = ap.parse_args()
    payload = json.loads(args.input_json.read_text(encoding="utf-8"))
    q = payload["question"]
    sources = payload["sources"]
    if (
        not isinstance(q, str)
        or not 0 < len(q.strip()) <= 250
        or not isinstance(sources, list)
        or not 1 <= len(sources) <= 100
        or any(not isinstance(d, str) for d in sources)
        or sum(map(len, sources)) > 30000
    ):
        raise SystemExit("Question 1–250 chars; 1–100 sources; total 30,000 chars max.")
    script = Path(__file__).with_name("retrieve_contextual.js")
    run = subprocess.run(
        [args.binary, str(script)], input=json.dumps(payload), encoding="utf-8", capture_output=True, check=True
    )
    indices = json.loads(run.stdout)["indices"]
    result = ContextualReader(args.model_dir).read(q, [{"doc": i, "text": sources[i]} for i in indices])
    print(
        json.dumps(
            {
                "answer": result if result and result["margin"] >= args.threshold else None,
                "decision": "supported-candidate" if result and result["margin"] >= args.threshold else "abstain",
                "threshold": args.threshold,
                "retrieved_doc_indices": indices,
                "note": "Extractive evidence; not verified truth.",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    cli()
