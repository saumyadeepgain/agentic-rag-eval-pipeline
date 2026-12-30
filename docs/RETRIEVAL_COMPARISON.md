# Reproducible offline lexical retrieval comparison

This additive comparison extends the existing 30-query BM25 baseline without changing model, agent, evaluation, or corpus files. The four methods rank the same 89 *whole document IDs* with identical relevance, cutoffs and tie conventions. No LLM API, vector model, reranking service, database, internet, or GPU is used.

## Result on repository's 30 RAGBench queries

All four methods below use the repository's table normalization for the 10 JSON-encoded financial tables. Figures are macro mean Recall@5 (% associated document IDs retrieved), 10 questions per domain. Each source question's paired documents are treated as binary proxy relevance labels. Some may be off-topic, and duplicates across questions remain separate document IDs. These are **not human-verified gold evidence labels**.

| Method | Finance | Biomedical | Legal | Overall |
|---|---:|---:|---:|---:|
| BM25 | 83.333% | 88.000% | 60.000% | **77.111%** |
| Word TF-IDF | 83.333% | 84.000% | 50.000% | 72.444% |
| Character TF-IDF | 86.667% | 94.000% | 30.000% | 70.222% |
| Word + character RRF | 86.667% | 86.000% | 40.000% | 70.889% |

| Method | Recall@5 (overall) | MRR (full positive rank) | Binary nDCG@5 |
|---|---:|---:|---:|
| BM25 | 0.771111 | 0.79231 | 0.72214 |
| Word TF-IDF | 0.724444 | 0.78652 | 0.70040 |
| Character TF-IDF | 0.702222 | 0.73627 | 0.67074 |
| Word + character RRF | 0.708889 | 0.77673 | 0.69184 |

**Decision:** BM25 leads on this small pooled sample, while character matching is strongest on biomedical alone. Legal evidence remains the largest weak spot. These aggregate results justify targeted retrieval experiments (document length, query tokenization, hard negatives), not claims of better generated answers, reduced hallucinations, or domain-general superiority. There are only 10 queries per domain, no independent holdout and no graded relevance/adjudication. Do not claim causal superiority or statistical significance.

## Why the Project Studio numbers differ

The earlier Project Studio comparison fit word and character TF-IDF on the raw JSON text of each document, without rendering the finance tables. The repository BM25 baseline converts tables to pipe-separated rows. This comparison uses a common rendered input by default, and provides a separate `raw` sensitivity mode. All 90 historical Studio method-query top-10 rank lists were reproduced exactly using raw text (compared against the Studio's local `reports/retrieval.json`; the rank IDs themselves are not redistributed here). The historical Recall@5 values were word 72.444%, character 68.000%, fusion 69.778%; BM25 is 77.111% in both raw and rendered modes on these inputs. The old and new results are reproducible but should not be mixed as if they were a single preprocessing condition.

| Method | Raw JSON representation | Common rendered tables |
|---|---:|---:|
| BM25 | 77.111% | 77.111% |
| Word TF-IDF | 72.444% | 72.444% |
| Character TF-IDF | 68.000% | 70.222% |
| Word + character RRF | 69.778% | 70.889% |

The methods intentionally have different tokenizers. BM25 follows the repository's `content_terms` (Unicode `\w+`, lower-case, its own stopword set, unique query terms, Lucene positive IDF, k1=1.2, b=0.75). Word TF-IDF uses scikit-learn word unigrams/bigrams, its English stopwords, sublinear TF and L2 normalization. Character TF-IDF uses `char_wb` 3–5 character n-grams, sublinear TF and L2 normalization. TF-IDF vocabularies and weights fit the corpus only. RRF adds reciprocal ranks of positive-score word and character rankings, with one-based rank and constant 60; its score is not a probability. It is **not** the repository's dense+BM25 hybrid and does not exercise a cross-encoder. All methods exclude zero scores, break equal scores by original corpus index, use Recall@1/5/10 and binary nDCG at the same cutoffs, and compute MRR over the full strictly positive ranking. Macro means weight each question equally. Matching a document ID does not establish passage usefulness for the answer.

## Reproduce (offline after Python dependencies are available)

Copy only the additive files in this patch into their corresponding paths in your repository. The existing `data/ragbench_samples/finance_10.json`, `biomedical_10.json`, and `legal_10.json` are read locally; no new dataset payload is bundled or published here. Preserve the upstream samples and their rights constraints. The output contains only aggregated metrics, data hashes, document counts and package versions, not document or question text.

```sh
# Use a virtual environment; the requirements below contain only optional lexical comparison extras.
python -m pip install -r requirements-retrieval-comparison.txt
python scripts/retrieval_comparison.py --output results/retrieval_rendered.json
python scripts/retrieval_comparison.py --text-mode raw --output results/retrieval_raw.json
python -m unittest discover -s tests -p test_retrieval_comparison.py -v
# Optional: with the existing repository's normal runtime dependencies already installed
python -m scripts.check_retrieval_native_parity
```

The script rejects wrong sample row counts and malformed or empty inputs, requires 89 IDs/30 questions, and fingerprints input bytes with SHA-256. Python 3.12.16, NumPy 2.3.5 and scikit-learn 1.8.0 were used for the recorded results. Small numerical differences or tie changes can occur with other package versions; compare hashes and versions before quoting results. `results/retrieval_rendered.json` and `results/retrieval_raw.json` contain all per-domain aggregate metrics.

## Verification performed for this patch

- Repository tree `a731c2318b635836141118ef4af1fddf994f4f5f` was read through the authorized GitHub connector. The three sampled data files matched their original Git blob SHA-1s (`finance`: `1c770dd11a2b5f23c86d5243809d3aea43f0e86a`; `biomedical`: `35755d97b094cf87ea06263a4376bfde8714b85c`; `legal`: `b5794e2a401f1a09cb119dc0b43589d790b92852`). Their text was used privately for evaluation and excluded from the patch.
- The exact tokenizer, BM25 scoring/ranking functions, converter, and metrics from the same repository tree were verified locally by compiling only those inspected function/class definitions and required constants (full module imports need unavailable runtime dependencies). All 30 score vectors matched exactly; corpus order and associated ID mapping, full BM25 ranks and metric values matched for all 30 queries. The optional normal-import parity command above is supplied for the repository's environment; the full provider/agent stack was not run here.
- The 90 raw Studio top-10 method-query lists matched exactly. Nine comparison-specific unittest cases, including positive-score filtering/ties, duplicate-safe RRF, exact retrieval metrics, table conversion, sample counts, synthetic text ranking, and missing-gold checks, passed.

## Honest interview-ready statement

“Benchmarked whole-document lexical retrievers on 30 RAGBench questions and 89 pooled document IDs; BM25 achieved 77.1% macro Recall@5 of associated source IDs. I compared it offline with word and character TF-IDF and rank fusion under a shared input and relevance protocol, and documented table-preprocessing sensitivity. The experiment measures retrieval, not answer quality or production performance.”
