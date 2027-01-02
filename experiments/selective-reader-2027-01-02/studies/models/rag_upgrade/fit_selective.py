"""Fit on original neural reranker's held-out SQuAD TRAIN articles only.
Fixed date-stamped protocol. Never read SQuAD dev or RAGBench for fitting,
model choice, confidence thresholds, or hyperparameter optimization.
"""

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits


def p(path):
    return Path(path)


ap = argparse.ArgumentParser()
ap.add_argument("features", type=p)
ap.add_argument("destination", type=p)
a = ap.parse_args()
records = [json.loads(line) for line in a.features.open()]
assert all(q["a"] % 10 == 0 for q in records)
rankfit = [q for q in records if q["a"] % 50 in (0, 10, 20)]
gatefit = [q for q in records if q["a"] % 50 == 30]
cal = [q for q in records if q["a"] % 50 == 40]
assert len({q["a"] for q in rankfit} & {q["a"] for q in gatefit}) == 0
assert len({q["a"] for q in rankfit + gatefit} & {q["a"] for q in cal}) == 0
assert len(rankfit) + len(gatefit) + len(cal) == len(records)


def export(model):
    trees = []
    for pred_group in model._predictors:
        assert len(pred_group) == 1
        tree = []
        for n in pred_group[0].nodes:
            if n["is_leaf"]:
                tree.append([1, float(n["value"])])
            else:
                tree.append(
                    [
                        0,
                        int(n["feature_idx"]),
                        float(n["num_threshold"]),
                        int(n["left"]),
                        int(n["right"]),
                        int(n["missing_go_to_left"]),
                    ]
                )
        trees.append(tree)
    return {"bias": float(model._baseline_prediction[0, 0]), "trees": trees}


def sigmoid(x):
    return 1 / (1 + math.exp(-max(-60, min(60, x))))


def runtime_tree(x, model):
    v = model["bias"]
    for tree in model["trees"]:
        n = tree[0]
        while not n[0]:
            n = tree[n[3] if x[n[1]] <= n[2] else n[4]]
        v += n[1]
    return sigmoid(v)


def fit_ranker():
    features = []
    labels = []
    weights = []
    for q in rankfit:
        for r in q["rows"]:
            features.append(r["featuresV2"])
            labels.append(r["hit"])
            weights.append(1 / len(q["rows"]))
    x = np.array(features, np.float32)
    y = np.asarray(labels)
    weights = np.asarray(weights) * 12
    model = HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=15,
        learning_rate=0.08,
        l2_regularization=1,
        min_samples_leaf=30,
        random_state=20270102,
        early_stopping=False,
    )
    with threadpool_limits(2):
        model.fit(x, y, sample_weight=weights)
    serialized = export(model)
    sample = x[:: max(1, len(x) // 40)][:40]
    with threadpool_limits(2):
        p0 = model.predict_proba(sample)[:, 1]
    assert np.max(np.abs(np.array([runtime_tree(row, serialized) for row in sample]) - p0)) < 1e-6
    return model, serialized, len(x), int(y.sum())


def get_ranked(groups, model, kind):
    flat = [r["featuresV2"] for q in groups for r in q["rows"]]
    with threadpool_limits(2):
        pred = model.predict_proba(np.array(flat))[:, 1] if kind == "tree" and len(flat) else None
    i = 0
    for q in groups:
        rows = []
        for r in q["rows"]:
            rows.append(dict(r, rankScore=float(pred[i]) if pred is not None else r["oldScore"]))
            i += 1
        rows.sort(key=lambda r: (-r["rankScore"], -r["lexical"], r["doc"], r["start"]))
        yield q, rows


def rank_metrics(groups, model, kind):
    n = sum(not q["impossible"] for q in groups)
    hit = sum(bool(rows and rows[0]["hit"]) for q, rows in get_ranked(groups, model, kind) if not q["impossible"])
    return {"supported": hit, "answerable": n, "recall": hit / n}


def gate_features(rows):
    b = rows[0]
    s = rows[1] if len(rows) > 1 else b
    lex = max(rows, key=lambda r: r["lexical"])
    old = max(rows, key=lambda r: r["oldScore"])
    denom = sum(math.exp(min(50, r["oldScore"])) for r in rows) + 1
    probs = [r["rankScore"] for r in rows]
    return b["featuresV2"] + [
        b["rankScore"],
        b["rankScore"] - s["rankScore"],
        math.exp(min(50, b["oldScore"])) / denom,
        b["oldScore"] - s["oldScore"],
        float((b["doc"], b["start"]) == (lex["doc"], lex["start"])),
        float((b["doc"], b["start"]) == (old["doc"], old["start"])),
        float(b["doc"] == s["doc"]),
        probs[0] - sum(probs) / len(probs),
        b["lexical"] / lex["lexical"],
        sum(r["doc"] == b["doc"] for r in rows) / len(rows),
    ]


def fit_gate(rank_model, kind):
    x = []
    y = []
    for _q, rows in get_ranked(gatefit, rank_model, kind):
        if rows:
            x.append(gate_features(rows))
            y.append(rows[0]["hit"])
    x = np.array(x, np.float32)
    y = np.asarray(y)
    model = HistGradientBoostingClassifier(
        max_iter=80,
        max_leaf_nodes=9,
        learning_rate=0.08,
        l2_regularization=3,
        min_samples_leaf=30,
        random_state=20270102,
        early_stopping=False,
    )
    with threadpool_limits(2):
        model.fit(x, y)
    ser = export(model)
    with threadpool_limits(2):
        pred = model.predict_proba(x[:40])[:, 1]
    err = max(abs(runtime_tree(row, ser) - z) for row, z in zip(x[:40], pred, strict=True))
    assert err < 1e-6
    return model, ser, len(x), int(y.sum()), err


rank_model, rank_export, nrank, rankpos = fit_ranker()
rank_comp = {k: rank_metrics(gatefit, rank_model, k) for k in ("tree", "old")}
kind = max(rank_comp, key=lambda k: (rank_comp[k]["recall"], k == "old"))
if kind == "old":
    rank_export = None
print("Ranker selection (gate-fit held-out article group)", rank_comp, kind, flush=True)
gate_model, gate_export, ngate, gatepos, err = fit_gate(rank_model, kind)
scores = []
for q, rows in get_ranked(cal, rank_model, kind):
    x = gate_features(rows) if rows else None
    score = runtime_tree(x, gate_export) if x is not None else -1.0
    scores.append(
        {"impossible": q["impossible"], "hit": bool(rows and rows[0]["hit"]), "score": score, "candidate": bool(rows)}
    )


def metrics(scores, t):
    ni = sum(r["impossible"] for r in scores)
    na = len(scores) - ni
    reject = sum(r["impossible"] and r["score"] < t for r in scores)
    hits = sum(not r["impossible"] and r["hit"] and r["score"] >= t for r in scores)
    ans = sum(not r["impossible"] and r["score"] >= t for r in scores)
    fa = ni - reject
    return {
        "answerable": na,
        "unsupported": ni,
        "correct_supported": hits,
        "answerable_accepted": ans,
        "unsupported_rejected": reject,
        "unsupported_accepted": fa,
        "supported_recall": hits / na,
        "false_acceptance": fa / ni,
        "rejection": reject / ni,
        "accepted_answerable_precision": hits / max(ans, 1),
        "micro_accepted_precision": hits / max(ans + fa, 1),
    }


# Predeclared constraints. Negative rate target strictly evaluated over every
# unsupported calibration item, including no-candidate questions.
threshold_grid = sorted(
    set([0.0, 1.00000001] + [float(np.nextafter(r["score"], np.inf)) for r in scores if r["score"] >= 0])
)
cal_metrics = [(t, metrics(scores, t)) for t in threshold_grid]
# choose maximum supported recall subject to upper false acceptance bound; tie prefer higher rejection.
thresholds = {}
report = {}
for name, cap in [("balanced", 0.40), ("strict", 0.10), ("recall", 0.70)]:
    elig = [(t, m) for t, m in cal_metrics if m["false_acceptance"] <= cap]
    t, m = max(elig, key=lambda z: (z[1]["supported_recall"], z[1]["rejection"], z[0]))
    thresholds[name] = t
    report[name] = dict(target_false_acceptance=cap, threshold=t, **m)
result = {
    "version": 2,
    "rankerKind": kind,
    "ranker": rank_export,
    "gate": gate_export,
    "thresholds": thresholds,
    "protocol": {
        "training_source": "SQuAD v2.0 official train only; article%10==0 (excluded from original neural fitting)",
        "rank_fit_article_mod50": [0, 10, 20],
        "rank_selection_and_gate_fit_mod50": [30],
        "calibration_article_mod50": [40],
        "rank_fit_queries": len(rankfit),
        "gate_fit_queries": len(gatefit),
        "calibration_queries": len(cal),
        "article_counts": {
            "rank": len({q["a"] for q in rankfit}),
            "gate": len({q["a"] for q in gatefit}),
            "cal": len({q["a"] for q in cal}),
        },
        "candidate_rows": nrank,
        "positive_rows": rankpos,
        "gate_rows": ngate,
        "gate_positive": gatepos,
        "rank_selection": rank_comp,
        "calibration": report,
        "serialized_gate_parity_max_abs_error": err,
        "feature_fixture": {
            "rank_count": len(rankfit[0]["rows"][0]["featuresV2"])
            if rankfit[0]["rows"]
            else len(next(r for q in rankfit for r in q["rows"])["featuresV2"]),
            "gate_count": len(gate_features(next(rows for q, rows in get_ranked(gatefit, rank_model, kind) if rows))),
        },
        "caveat": (
            "Original checkpoint selection used all article%10==0; the new rank/gate/calibration "
            "partitions are disjoint for this refinement. Dev has been reported previously but "
            "is not read by fit; no tuning after final evaluation."
        ),
    },
}
a.destination.write_text("const selectiveWeights=" + json.dumps(result, separators=(",", ":"), allow_nan=False) + ";\n")
print(json.dumps(result["protocol"], indent=2), flush=True)
print("Saved thresholds", thresholds, "bytes", a.destination.stat().st_size, flush=True)
