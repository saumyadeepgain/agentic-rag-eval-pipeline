"""Calibrate on a deterministic sample of 11 dev articles; score disjoint
held-out 24 dev articles. Imported checkpoint model card used dev, therefore
this is a controlled paired demo, not independent new-dataset validation.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from contextual_reader import MODEL_REV, MODEL_SHA, TOKENIZER_SHA, ContextualReader

ap = argparse.ArgumentParser()
ap.add_argument("model_dir", type=Path)
ap.add_argument("private_cases", type=Path)
ap.add_argument("output", type=Path)
a = ap.parse_args()
raw = json.loads(a.private_cases.read_text())
cal = [r for r in raw if r["split"] == "calibration"]
test = [r for r in raw if r["split"] == "test"]
assert len(cal) == 120 and len(test) == 200
assert not {x["article"] for x in cal} & {x["article"] for x in test}
assert sum(x["impossible"] for x in cal) == 60 and sum(x["impossible"] for x in test) == 100
model = ContextualReader(a.model_dir)


def norm(a):
    return re.sub(r"\b(a|an|the)\b", " ", re.sub(r"[^\w\s]", " ", a.lower())).split()


def f1(a, b):
    x, y = norm(a), norm(b)
    if not x or not y:
        return float(not x and not y)
    return 2 * sum((Counter(x) & Counter(y)).values()) / (len(x) + len(y))


def em(a, refs):
    return any(norm(a) == norm(r) for r in refs)


def score_rows(rows):
    for i, r in enumerate(rows):
        o = model.read(r["question"], r["contexts"])
        if o:
            src = next(x["text"] for x in r["contexts"] if x["doc"] == o["doc"])
            assert src[o["start"] : o["end"]] == o["quote"] and o["offset_unit"] == "unicode_codepoint"
        r["contextual"] = o
        if (i + 1) % 40 == 0:
            print("Scored", i + 1, "/", len(rows), flush=True)


def metrics(rows, key, threshold=None):
    alln = len(rows)
    na = sum(not r["impossible"] for r in rows)
    ni = alln - na
    fa = accepted = exact = gold_support = top_correct = 0
    F1 = 0.0
    cites = 0
    for r in rows:
        o = r[key]
        if o and threshold is not None and o["margin"] < threshold:
            o = None
        if r["impossible"]:
            fa += int(o is not None)
            continue
        if o:
            accepted += 1
            cites += 1
            quote = o.get("quote", o.get("text", ""))
            exact += int(em(quote, r["refs"]))
            F1 += max(f1(quote, g) for g in r["refs"])
            # For sentence baselines, this means sentence encloses annotated span;
            # for an exact extracted span, use gold paragraph plus exact match.
            gold_support += int(o.get("support", o["doc"] == r["goldDoc"] and em(quote, r["refs"])))
            top_correct += int(o["doc"] == r["goldDoc"])
    return {
        "answerable": na,
        "unsupported": ni,
        "accepted_answerable": accepted,
        "unsupported_accepted": fa,
        "unsupported_rejected": ni - fa,
        "answerable_exact_matches": exact,
        "answerable_token_f1": F1 / na,
        "answerable_exact_match": exact / na,
        "unsupported_rejection": (ni - fa) / ni,
        "gold_paragraph_hit": top_correct,
        "exact_span_or_sentence_support": gold_support,
        "overall_squad_style_f1": (F1 + ni - fa) / alln,
        "total_accepted": accepted + fa,
    }


score_rows(cal)
# Fix threshold without looking at held-out test results. Maximum F1 on
# calibration subject to <= 20% false acceptance among unsupported prompts.
thresholds = sorted(
    set([-1000.0, 1000.0] + [float(np.nextafter(r["contextual"]["margin"], np.inf)) for r in cal if r["contextual"]])
)
valid = [(t, metrics(cal, "contextual", t)) for t in thresholds]
threshold, c = max(
    ((t, m) for t, m in valid if m["unsupported_accepted"] / m["unsupported"] <= 0.20),
    key=lambda z: (z[1]["answerable_token_f1"], z[1]["unsupported_rejection"], z[0]),
)
print("Calibration frozen", threshold, c, flush=True)
score_rows(test)
out = {
    "model": {
        "name": "onnx-community/tinyroberta-squad2-ONNX",
        "base_model": "deepset/tinyroberta-squad2",
        "revision": MODEL_REV,
        "license": "CC BY 4.0",
        "artifact_sha256": MODEL_SHA,
        "tokenizer_sha256": TOKENIZER_SHA,
        "imported_pretrained_not_own_training": True,
    },
    "protocol": {
        "sample_rule": (
            "sha256(dev article title with fixed salt) mod 3 determines split; take lowest "
            "SHA256(question id with fixed salt) balanced by answerability, 60+60 calibration "
            "and 100+100 test. Same candidate pool as old browser reader: top 3 distinct docs "
            "by existing neural sentence reader then ranking fallback."
        ),
        "source_sha256": "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
        "calibration_articles": sorted({r["article"] for r in cal}),
        "test_articles": sorted({r["article"] for r in test}),
        "calibration_target_max_false_acceptance": 0.20,
        "max_window_tokens": 384,
        "stride": 96,
        "max_span_tokens": 30,
        "threshold_frozen": threshold,
        "test_used_in_model_developer_report": True,
        "not_independent_checkpoint_generalization": True,
        "selection_digest": hashlib.sha256("".join(sorted(r["questionDigest"] for r in test)).encode()).hexdigest(),
    },
    "calibration": c,
    "test": {
        k: metrics(test, k, threshold if k == "contextual" else None)
        for k in ("lexical", "prior_default", "prior_strict", "contextual")
    },
    "private_source_text_not_exported": True,
    "citation_verbatim_checks_passed": True,
}
a.output.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out["test"], indent=2), flush=True)
