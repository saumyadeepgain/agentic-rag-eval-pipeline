# Evaluating retrieval and answer quality in an agentic RAG pipeline

[**Explore retrieval and citations**](https://saumyadeep-gain.onrender.com/models/rag.html) · [Training and evaluation notes](https://github.com/saumyadeepgain/feature-prioritization-engine/blob/main/studies/validation.md)

The [new browser reader](https://github.com/saumyadeepgain/feature-prioritization-engine/tree/main/studies/round2) uses 65 features per candidate sentence. On 11,873 SQuAD 2.0 development questions, balanced mode found 2,941 supported sentences and correctly rejected 4,219 unsupported questions. Overall accuracy was **60.30%**, up from 56.64% for the prior confidence gate and 42.17% for the original reader. High-recall mode improved evidence hits from 77.02% to 79.82% and unsupported rejection from 7.42% to 14.42%. Strict mode rejected 88.71% but missed most supported answers. These are evidence checks. On 30 longer RAGBench questions balanced mode answered only two.

On 30 RAGBench queries, the document BM25 baseline reached 77.1% mean Recall@5. A separate chunked BM25 and MiniLM pipeline with an extractive reader reached 69.1% and cited a paired source for 17 of 30 answers. The different indexing units matter. The website lets you inspect the saved results and search project notes locally.

When a question goes unanswered, did search miss the evidence, did reranking discard it, or did the model decline to answer? This project records each step so that dense retrieval, hybrid search, reranking and an agent loop can be compared on the same questions.

[Run without an API key](#offline-retrieval-baseline) · [Evaluation logic](src/evaluator.py) · [Compare runs](src/compare_runs.py) · [Engineering audit](docs/AUDIT.md)

## Offline retrieval baseline

**BM25 recovered 77.1% of associated documents in the top five on average.** The lowest recall was on the ten legal questions. Review missed documents there before deciding whether an extra model call is worthwhile.

89 associated document IDs, 30 questions

| Domain | Questions | Recall@1 | Recall@5 | MRR | nDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Finance | 10 | 0.350 | 0.833 | 1.000 | 0.861 |
| Biomedical | 10 | 0.200 | 0.880 | 1.000 | 0.906 |
| Legal | 10 | 0.200 | 0.600 | 0.377 | 0.399 |
| Overall | 30 | 0.250 | 0.771 | 0.792 | 0.722 |

The [baseline](scripts/retrieval_baseline.py) ranks whole documents by text alone against the pooled [RAGBench excerpts](data/ragbench_samples). It uses the repository’s BM25 implementation and deterministic tie breaking. MRR uses the first relevant hit in the full positive-score ranking. Recall and nDCG use the cutoffs in the table.

The source documents paired with each question serve as approximate relevance labels. Some can be off-topic. Ten questions per domain support a reproducible example, with limited evidence for generalization. These results measure retrieval only. The agent, answer generation and model-based judges have separate evaluation paths.

From the repository root with a fresh Python 3.12 environment, run the following.

```bash
python -m pip install -e ".[dev]"
python -m scripts.retrieval_baseline
python -m pytest -q
```

## Which questions lose evidence?

**All five complete misses for word TF-IDF at five results were legal queries.** Moving to ten results recovers two of those five. The current BM25 baseline still has the best overall recall at five. Before increasing the context budget for every request, inspect [the missed document IDs](docs/retrieval_audit.csv) for `legal-01`, `legal-03` and `legal-08`. Those three still have no match in the top ten for word search.

The [audit](scripts/retrieval_audit.py) reuses the baseline document IDs, table rendering, corpus order and approximate relevance labels. It fits TF-IDF on documents alone, then scores questions with cosine similarity. Words use unigrams and bigrams with English stop words removed. Characters use within-word 3–5 grams. Fusion sums 1 / (60 + rank) over positive hits from both retrievers. Each question gets equal weight. A complete miss means zero associated documents in the first five results.

| Scope | Method | Queries | R@1 | R@5 | R@10 | Zero hits at 5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All | Words | 30 | 25.0% | 72.4% | 83.8% | 5 |
| All | Characters | 30 | 18.3% | 70.2% | 89.3% | 7 |
| All | Fusion | 30 | 25.0% | 70.9% | 91.3% | 6 |
| Finance | Words | 10 | 35.0% | 83.3% | 93.3% | 0 |
| Finance | Characters | 10 | 35.0% | 86.7% | 90.0% | 0 |
| Finance | Fusion | 10 | 35.0% | 86.7% | 90.0% | 0 |
| Biomedical | Words | 10 | 20.0% | 84.0% | 88.0% | 0 |
| Biomedical | Characters | 10 | 20.0% | 94.0% | 98.0% | 0 |
| Biomedical | Fusion | 10 | 20.0% | 86.0% | 94.0% | 0 |
| Legal | Words | 10 | 20.0% | 50.0% | 70.0% | 5 |
| Legal | Characters | 10 | 0.0% | 30.0% | 80.0% | 7 |
| Legal | Fusion | 10 | 20.0% | 40.0% | 90.0% | 6 |

Use a separate environment for this optional audit. The output contains IDs and scores only. The source questions and answer text stay in the original sample files.

```bash
python -m pip install numpy scikit-learn
python -m scripts.check_retrieval_audit
python -m scripts.retrieval_audit --out retrieval_audit.csv
```

The next test is to label relevant passages in a larger held-out legal sample and compare a reranked top ten with the original five. The current sample cannot establish an improvement in generated answers.

## How it works

```mermaid
flowchart TD
    subgraph ingest ["Ingestion (make ingest)"]
        C["corpus JSONL<br/>stable doc_id"] --> CH["chunker: sentence- and table-aware,<br/>token-bounded, with overlap"]
        CH --> EMB["embeddings, L2-normalised"]
        EMB --> IDX[("index + manifest<br/>(embedding model recorded)")]
    end

    Q["question"] --> M{"agent.enabled?"}
    M -- "no: naive / hybrid / hybrid_rerank" --> R1["retrieve once"]
    R1 --> E1{"anything retrieved?"}
    E1 -- yes --> GEN
    E1 -- no --> AB

    M -- "yes: agentic" --> RT["router"]
    RT -- refuse --> AB["abstain:<br/>fixed message + reason"]
    RT -- retrieve --> R["retrieve: dense + BM25 → RRF → rerank"]
    R --> G["grade each new chunk<br/>against the ORIGINAL question"]
    G -- "≥ min_relevant" --> GEN
    G -- "too few and steps left" --> RW["rewrite the search query"]
    RW --> R
    G -- "max_steps reached<br/>or no new query" --> CHK{"any relevant chunk?"}
    CHK -- yes --> GEN["generate: context packed under the token budget,<br/>JSON answer + cited chunk IDs"]
    CHK -- no --> AB
    IDX -.-> R
    IDX -.-> R1

    GEN --> T["AgentTrace: steps, IDs, tokens, latency, cost"]
    AB --> T

    subgraph evaluate ["Evaluation (make eval)"]
        T --> RM["Recall@K · MRR · NDCG<br/>on document IDs"]
        T --> J["judges at temperature 0, cached:<br/>faithfulness · relevancy · context precision"]
        RM --> AGG["means + 95% bootstrap CIs,<br/>p50/p95 latency, cost per query"]
        J --> AGG
        AGG --> RUN[("results/&lt;timestamp&gt;_&lt;mode&gt;/")]
    end
```

**Design choices**

- **One chunk ID everywhere.** `chunk_id = "<doc_id>::<position>"` is produced by the
  chunker and used by the dense index, BM25, RRF, citations and metrics. In the old
  code dense and BM25 hits had different IDs, so "hybrid" search never fused anything.
- **Exact cosine search on normalised vectors**, with the embedding model recorded in the
  index manifest; querying with a different model raises `IndexMismatchError` instead of
  returning silently wrong neighbours. Exact search keeps every vector in memory, which is
  comfortable for tens of thousands of chunks; beyond that, put FAISS or a vector database
  behind `Retriever`.
- **BM25 with Lucene's IDF** (always positive) and punctuation-free tokens, fused with the
  dense ranking by Reciprocal Rank Fusion, which needs ranks only, not comparable scores.
- **A bounded loop in plain Python.** `for` over `agent.max_steps`; rewrites change only the
  search query, never the question that is graded and answered. Every LLM failure has a
  recorded fallback (router → retrieve, grader → not relevant, rewriter → stop, generator →
  abstain), and an empty or irrelevant retrieval abstains instead of answering from memory.
- **Budgets in tokens.** Retrieved text is packed under `budgets.max_context_tokens`, and the
  whole prompt, including the JSON-schema instruction, is checked against
  `budgets.max_prompt_tokens` before the call.
- **Structured, cached, deterministic LLM calls.** Every call (router, grader, rewriter,
  generator, judges) runs at temperature 0, returns JSON validated by a Pydantic schema
  with one repair retry, goes through an SQLite cache keyed by (provider, model, prompt
  hash), retries rate limits and 5xx with exponential backoff, and records tokens, cost
  and latency.
- **Ablations change one stage at a time.** All modes share one index; `naive` → `hybrid`
  adds BM25 + RRF, `hybrid_rerank` adds the reranker, `agentic` adds the loop.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
make install-dev
```

```bash
cp .env.example .env
```

Put your key in `.env` (`OPENAI_API_KEY=...`). Keys are read only from the environment;
`config.yaml` names the variable (`llm.api_key_env`) and never holds a key. For the
cross-encoder reranker also run `pip install "sentence-transformers>=3.0"`.

**Gemini or another OpenAI-compatible API** needs no code change, only configuration.
Add your Gemini models to `pricing:` in `config.yaml` to get costs. The defaults are
OpenAI's, and Gemini's model names change, so check the current ones; untested here.

```bash
make eval ARGS="--set llm.api_key_env=GEMINI_API_KEY --set llm.base_url=https://generativelanguage.googleapis.com/v1beta/openai/ --set models.generator=gemini-2.5-flash --set models.agent=gemini-2.5-flash --set models.judge=gemini-2.5-pro --set models.embedding=gemini-embedding-001 --set llm.seed=null"
```

## Smoke test without an API key

`make smoke` runs ingestion, the `naive` and `agentic` evaluations and the comparison with
the **offline provider**: hashed bag-of-words embeddings, a lexical reranker and
word-overlap heuristics in place of every LLM call. It checks that the plumbing works end
to end, in a few seconds. Its scores say nothing about model quality.

```bash
make smoke
```

## Ingest, evaluate, compare

```bash
make ingest
```

```bash
make eval MODE=naive
```

```bash
make eval MODE=agentic
```

```bash
make compare
```

`make compare` compares the latest `naive` run (A) with the latest `agentic` run (B);
pass `A=results/<run> B=results/<run>` for any other pair. Run all four modes with
`make eval-all`. Any config key can be overridden, either through `ARGS` or directly:

```bash
python -m src.run_eval --mode agentic --top_k 5 --max_steps 3 --set retrieval.rrf_k=30 --limit 20
```

**The 30-question RAGBench set.** `make ragbench` builds a pooled corpus and an
evaluation set from the RAGBench samples in `data/ragbench_samples/` (finance, biomedical
and legal). Each question's gold documents are the documents RAGBench paired with it, and
its reference answer is RAGBench's LLM-generated `response`, marked as such.

```bash
make ragbench
```

```bash
make ingest ARGS="--corpus data/ragbench_corpus.jsonl --index-dir .cache/ragbench-index"
```

```bash
make eval-all ARGS="--dataset data/ragbench_eval.jsonl --set ingestion.index_dir=.cache/ragbench-index"
```

### What a run saves

Each run writes `results/<UTC timestamp>_<mode>[_<name>]/`:

| File | Contents |
|---|---|
| `config.resolved.yaml` | the exact configuration after presets and overrides |
| `report.json` | metrics with 95% bootstrap CIs and `n`, p50/p95 latency per stage, cost, git commit, dataset and index fingerprints |
| `traces.jsonl` | per question: retrieved chunk IDs, every agent step, queries tried, the answer and citations, judge rationales, tokens, latency |
| `worst_cases.jsonl`, `worst_cases.md` | the lowest-scoring questions with full traces, for error analysis |
| `run.log` | the run's log as JSON lines |

## Compare full pipeline configurations

Full model results remain unmeasured. The provider-backed commands above can incur charges. Report retrieval, answer quality, abstention, latency and cost separately. Compare matched queries and include sample counts and uncertainty for each metric.

## Evaluation methodology

- **Retrieval metrics** compare the document IDs of the context the generator saw (in
  order, duplicates removed) with `gold_doc_ids`: Recall@K, MRR and binary NDCG@K, for
  answerable questions with gold IDs.
- **Judges** use `models.judge`, which should differ from the generator to limit
  self-preference bias; `config.yaml` warns when they are the same. Each judge writes its
  reasoning before the verdict:
  - *faithfulness*: the answer is split into atomic claims, each marked supported or not;
    the score is supported / total.
  - *answer relevancy*: a 1–5 rubric mapped to 0–1.
  - *context precision*: each chunk is judged on its own, so the order of the other chunks
    cannot sway the verdict; the score is the average precision of the useful chunks.

  All judges are pointwise, so the position bias of pairwise A/B judging does not arise.
- **Abstention is scored explicitly.** For an unanswerable question, abstaining is correct
  (`abstention_accuracy`). For an answerable one, abstaining scores 0 relevancy. An
  abstention has no claims to check, so faithfulness is `None` rather than a free 1.0.
- **Failures are counted, never invented.** A judge that returns unusable output gives
  `None` with the error stored, and the report counts queries with errors (`n_errors`).
- **Uncertainty.** Every metric reports its `n` and a 95% percentile-bootstrap interval.

## Tests and CI

`make test` runs 107 tests in about two seconds with **no API key and no network**:
LLM calls go to a scripted fake or to the offline backend, and the OpenAI SDK itself is
exercised through `httpx.MockTransport`.

| File | Covers |
|---|---|
| `tests/test_agent_loops.py` | multi-step retrieval and synthesis; stopping at exactly `max_steps`; malformed JSON (repaired or falling back); empty retrieval; router refusal; retries; token budgets; concurrent queries not sharing state |
| `tests/test_retrieval_metrics.py` | Recall@K, MRR, NDCG and RRF against hand-computed values, with empty lists, duplicate IDs and K beyond the list; BM25 tokenisation and IDF; filters; index/model mismatch |
| `tests/test_evaluator.py` | judges with valid, malformed, refused and out-of-range replies; abstention edge cases; aggregates finite and within [0, 1] |
| `tests/test_ingestion.py` | token limits, preserved overlap, sentence and table boundaries, deterministic IDs, manifest |
| `tests/test_llm.py` | temperature 0, cache hits and provider namespacing, retry policy, costs, the OpenAI request format via mocked HTTP |
| `tests/test_cli.py` | ingest → eval → compare end to end, cached re-runs, CLI overrides and error exits |

```bash
make test
```

```bash
make lint
```

GitHub Actions runs ruff (lint and format) and the tests on Python 3.10 with dependency
ranges and on Python 3.13 with the pinned `requirements.txt`, followed by `make smoke`.

## Project structure

```
├── config.yaml             # every tunable, plus the ablation presets under `modes`
├── src/
│   ├── schemas.py          # Pydantic contracts shared by all modules (and the config schema)
│   ├── utils.py            # config + CLI overrides, logging, token counting, SQLite cache, provenance
│   ├── llm.py              # async OpenAI-compatible and offline clients: JSON outputs, retries, cost
│   ├── ingestion.py        # chunking and index build (python -m src.ingestion)
│   ├── retriever.py        # cosine index, BM25, RRF, reranking, filters
│   ├── agent.py            # router, grader, rewriter, bounded loop, budgeted generation
│   ├── evaluator.py        # retrieval metrics, judges, aggregation
│   ├── run_eval.py         # benchmark CLI (python -m src.run_eval)
│   └── compare_runs.py     # run comparison (python -m src.compare_runs)
├── data/
│   ├── sample_corpus.jsonl # 79 RAGBench finance + biomedical documents
│   ├── sample_eval.jsonl   # 5 questions, human-written references, 1 unanswerable
│   └── ragbench_samples/   # raw RAGBench samples (source for make ragbench)
├── scripts/prepare_ragbench.py
├── tests/                  # offline test suite
└── docs/AUDIT.md           # audit of the previous version
```

## Limitations

- Nothing here has been run against a real model API, because this environment had no
  key. The OpenAI request and response handling is tested through the real SDK with mocked
  HTTP; the Gemini settings above are untested.
- The cross-encoder reranker path is not exercised in CI, because it needs a model
  download.
- The sample set has 5 questions and the RAGBench set 30: enough to compare
  configurations roughly, not to rank them precisely. RAGBench gold documents are the
  documents paired with each question, so a few are off-topic; its reference answers are
  LLM output.
- Exact search loads all embeddings into memory.

## Changes from the previous version

The mock-data scripts, the generated `results/`, and the committed Chroma databases were
removed. So were the Streamlit app, the notebook and the adversarial suite: they were
built on the old modules and displayed the generated numbers, and the adversarial runner
could not fail (a pipeline that crashes on every input scored 90%). Prompt-injection
hygiene is kept in the generation prompt: documents are delimited and treated as data,
and closing tags inside them are escaped.

## Data

`data/` contains samples of [RAGBench](https://huggingface.co/datasets/rungalileo/ragbench)
(FinQA, PubMedQA and CUAD subsets); see the dataset card for its licence.

## Aggregate evidence and privacy boundary

[Open the offline retrieval evidence report](docs/retrieval-evidence.html) locally. It presents only study-level counts and scores, not question text, source documents or generated answers. The 90 audit observations are not an independent answer-quality benchmark. The main pipeline's configuration defaults to a remote OpenAI provider; offline research scripts do not. Do not send confidential data to a remote provider without authorization. The benchmark dataset card does not establish rights to all underlying document excerpts; verify original-source permissions before expanding use or redistributing source content.

## Offline lexical comparison (optional)

The [lexical comparison](docs/RETRIEVAL_COMPARISON.md) evaluates word and character TF-IDF and rank fusion alongside BM25 on the same 30-query/89-ID pooled RAGBench sample. Under common table rendering, mean Recall@5 is 77.1% BM25, 72.4% word TF-IDF, 70.2% character TF-IDF and 70.9% word/character fusion. Source-associated document IDs are approximate relevance labels, not verified answer quality. The original raw-input comparison is separately documented. No model API or new dataset redistribution is needed.
