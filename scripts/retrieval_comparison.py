"""Compare whole-document lexical retrieval offline; report only aggregated evidence.

The BM25 tokenization/scoring mirrors the repository's existing BM25Index.
All methods share the same document universe, relevance IDs, ranking policy and metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import mean

import numpy as np

DOMAINS = ("finance", "biomedical", "legal")
STOPWORDS = frozenset(
    (
        "a an the of to in on for and or is are was were be been being by with as at from that this "
        "these those it its what which who whom whose when where why how do does did can could should "
        "would will may might there their than then into about over under between during per vs not "
        "no any all each other such only own same so too very just also"
    ).split()
)
WORD = re.compile(r"\w+", re.UNICODE)
METHODS = ("BM25", "Word_TFIDF", "Character_TFIDF", "Word_Character_RRF")


def content_terms(text: str) -> list[str]:
    """Match src.llm.content_terms: lower-case Unicode words without its stopwords."""
    return [word for word in WORD.findall(text.lower()) if word not in STOPWORDS]


def render_table(text: str) -> str:
    """Match scripts.prepare_ragbench.render_table, preserving non-table text."""
    try:
        rows = json.loads(text)
    except ValueError:
        return text
    if not (isinstance(rows, list) and len(rows) >= 2 and all(isinstance(r, list) and r for r in rows)):
        return text
    return "\n".join("| " + " | ".join(str(cell).strip() or "-" for cell in row) + " |" for row in rows)


def load_samples(samples_dir: Path, *, text_mode: str = "rendered") -> tuple[list[str], list[dict], dict]:
    if text_mode not in ("rendered", "raw"):
        raise ValueError("Unknown text mode")
    docs: list[str] = []
    queries: list[dict] = []
    input_hashes = {}
    n_tables = 0
    for domain in DOMAINS:
        file = samples_dir / f"{domain}_10.json"
        payload = file.read_bytes()
        input_hashes[file.name] = hashlib.sha256(payload).hexdigest()
        rows = json.loads(payload)
        if not isinstance(rows, list) or len(rows) != 10:
            raise ValueError(f"{domain} must contain exactly 10 sample records")
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"Invalid record {domain}-{i + 1}")
            if not isinstance(row.get("question"), str) or not row["question"].strip():
                raise ValueError(f"Empty query {domain}-{i + 1}")
            source = row.get("documents")
            if not isinstance(source, list) or not source or not all(isinstance(s, str) and s.strip() for s in source):
                raise ValueError(f"Invalid document list for {domain}-{i + 1}")
            gold = list(range(len(docs), len(docs) + len(source)))
            for text in source:
                transformed = render_table(text)
                n_tables += int(transformed != text)
                docs.append(transformed if text_mode == "rendered" else text)
            queries.append({"id": f"{domain}-{i + 1}", "domain": domain, "query": row["question"], "gold": gold})
    if len(docs) != 89 or len(queries) != 30:
        raise ValueError(f"Expected 89 document IDs and 30 queries; found {len(docs)} and {len(queries)}")
    return docs, queries, {"input_sha256": input_hashes, "table_documents": n_tables}


class BM25Index:
    """Exact scoring policy of src.retriever.BM25Index, without provider imports."""

    def __init__(self, texts: Sequence[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n_docs = len(texts)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for doc, text in enumerate(texts):
            terms = Counter(content_terms(text))
            lengths.append(sum(terms.values()))
            for term, tf in terms.items():
                self.postings[term].append((doc, tf))
        self.doc_len = np.asarray(lengths, dtype=np.float64)
        self.avg_len = float(self.doc_len.mean()) if self.n_docs and self.doc_len.sum() else 1.0
        self.idf = {
            term: math.log(1.0 + (self.n_docs - len(p) + 0.5) / (len(p) + 0.5)) for term, p in self.postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.n_docs, dtype=np.float64)
        for term in dict.fromkeys(content_terms(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc, tf in self.postings[term]:
                norm = self.k1 * (1.0 - self.b + self.b * self.doc_len[doc] / self.avg_len)
                out[doc] += idf * tf * (self.k1 + 1.0) / (tf + norm)
        return out


def rank_indices(scores: Sequence[float]) -> list[int]:
    """Positive scores only; ties break by zero-based document order, not labels."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not np.all(np.isfinite(scores)):
        raise ValueError("Expected finite one-dimensional scores")
    candidates = np.flatnonzero(scores > 0)
    return candidates[np.lexsort((candidates, -scores[candidates]))].tolist()


def rrf_scores(rankings: Sequence[Sequence[int]], n_docs: int, k: int = 60) -> np.ndarray:
    if k <= 0:
        raise ValueError("Fusion constant must be positive")
    result = np.zeros(n_docs, dtype=float)
    for ranking in rankings:
        seen: set[int] = set()
        for doc in ranking:
            if not 0 <= doc < n_docs:
                raise ValueError("Out-of-range document in ranking")
            if doc not in seen:
                seen.add(doc)
                result[doc] += 1 / (k + len(seen))
    return result


def tfidf_scores(docs: Sequence[str], queries: Sequence[str], analyzer: str, span: tuple[int, int]) -> np.ndarray:
    """Match Studio: fit corpus only, sublinear TF; cosine via normalized dot product."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(
        analyzer=analyzer, ngram_range=span, sublinear_tf=True, stop_words="english" if analyzer == "word" else None
    )
    try:
        corpus = vec.fit_transform(docs)
    except ValueError as exc:
        if "empty vocabulary" not in str(exc):
            raise
        return np.zeros((len(queries), len(docs)), dtype=float)
    return (vec.transform(queries) @ corpus.T).toarray()


def metric_values(
    ranking: Sequence[int], relevant: Sequence[int], cutoffs: Sequence[int] = (1, 5, 10)
) -> dict[str, float]:
    gold = set(relevant)
    if not gold or any(k <= 0 for k in cutoffs):
        raise ValueError("Require nonempty gold and positive cutoffs")
    unique = list(dict.fromkeys(ranking))
    out = {}
    for k in cutoffs:
        out[f"recall@{k}"] = len(gold.intersection(unique[:k])) / len(gold)
        dcg = sum(1 / math.log2(i + 1) for i, doc in enumerate(unique[:k], 1) if doc in gold)
        ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(gold)) + 1))
        out[f"ndcg@{k}"] = dcg / ideal
    out["mrr"] = next((1 / i for i, doc in enumerate(unique, 1) if doc in gold), 0.0)
    return out


def evaluate(docs: Sequence[str], queries: Sequence[dict]) -> tuple[dict, dict]:
    """Return summaries and in-memory rank IDs; CLI writes summaries only."""
    if not docs or not queries:
        raise ValueError("Empty retrieval sample")
    texts = [row["query"] for row in queries]
    index = BM25Index(docs)
    bm25 = [index.scores(q) for q in texts]
    words = tfidf_scores(docs, texts, "word", (1, 2))
    chars = tfidf_scores(docs, texts, "char_wb", (3, 5))
    rows: dict[str, dict[str, list]] = {m: defaultdict(list) for m in METHODS}
    rankings: dict[str, dict[str, list[int]]] = {}
    for i, q in enumerate(queries):
        if not q["gold"] or any(doc < 0 or doc >= len(docs) for doc in q["gold"]):
            raise ValueError("Missing/out-of-range associated document ID")
        a, b = rank_indices(words[i]), rank_indices(chars[i])
        fused = rank_indices(rrf_scores([a, b], len(docs)))
        ranks = dict(zip(METHODS, [rank_indices(bm25[i]), a, b, fused], strict=True))
        rankings[q["id"]] = ranks
        for method, ranking in ranks.items():
            scores = metric_values(ranking, q["gold"])
            rows[method][q["domain"]].append(scores)
            rows[method]["Overall"].append(scores)
    summary = {}
    for method, domains in rows.items():
        summary[method] = {
            domain: {"queries": len(group), **{key: mean(row[key] for row in group) for key in group[0]}}
            for domain, group in domains.items()
        }
    return summary, rankings


def result(samples_dir: Path, text_mode: str) -> dict:
    import sklearn

    docs, queries, provenance = load_samples(samples_dir, text_mode=text_mode)
    summary, _rankings = evaluate(docs, queries)
    return {
        "protocol": "whole-document-lexical-v1",
        "document_ids": len(docs),
        "queries": len(queries),
        "text_mode": text_mode,
        "provenance": provenance,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "summary": summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-dir", type=Path, default=Path("data/ragbench_samples"))
    parser.add_argument("--text-mode", choices=["rendered", "raw"], default="rendered")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    data = result(args.samples_dir, args.text_mode)
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
