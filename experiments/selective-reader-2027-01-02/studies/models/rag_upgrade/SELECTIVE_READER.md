# Agentic RAG continuation — calibrated evidence and contextual spans
**January 2, 2027 • locally implemented and evaluated; not deployed.**

This restores the exact January 1 portfolio reader rather than replacing its
existing evidence, old models or prior benchmark. The six pre-existing reader
assets/application scripts checked against the public portfolio repository's
downloaded main tree were byte-identical to the supplied release archive. The
standalone RAG repo's latest inspected commit was
[815b911](https://github.com/saumyadeepgain/agentic-rag-eval-pipeline/commit/815b911f91f3e9602692cedf61fa3619e8f87979).

## Browser: fewer unsupported answers, explicit coverage trade-offs

The new browser page retains the prior neural and lexical modes. It adds an
80-tree, local confidence gate that decides whether to show a selected source
sentence or abstain. A tree-based candidate reranker was investigated, but
lost the prespecified internal ranker selection comparison (1,219 vs 1,228
correct support sentences on 1,552 answerable train-holdout questions). The
original 22→32→12→1 neural ranker was **retained**; this is a confidence
refinement, not an asserted reranker-accuracy breakthrough.

The 52 candidate features augment the original 22 with rank score, lexical
coverage, context coverage, capitalised/numeric question terms, ordering,
co-occurrence, query type and other lexical signals. The 62-feature gate adds
candidate margin, old softmax mass, lexical/neural agreement and document
concentration. There is no remote LLM/API, user note upload, judge, retrieval
of hidden documents, or generation outside source text. The candidate score is
not a probability that the answer is true. A selected source is clearly
distinguished from unselected/rejected candidates; it is rendered using exact
source substring offsets and DOM text, not HTML interpretation of user notes.

### Frozen, same-protocol full development evaluation

Original SQuAD v2.0 train articles excluded from the original reranker fitting
(article index divisible by ten) contained 13,309 queries across 45 articles.
Mod-50 article groups 0/10/20 (27 articles, 8,103 queries) fit the attempted
ranker; group 30 (9 articles, 2,611 queries) selects the ranker and fits the
gate; group 40 (9 articles, 2,595 queries) chooses thresholds. They are
disjoint for this refinement, though the original checkpoint selection had
seen all these held-out training articles. Threshold targets are **at most**
40%, 10% and 70% false acceptance on the calibration unsupported examples.
Each threshold maximises supported recall under that constraint, without
viewing the dev file. They are targets, not guarantees.

The final replay uses all 11,873 official SQuAD v2.0 development questions,
unchanged 12-paragraph article batching and candidate shortlist. The earlier
five benchmark counts reproduced exactly, including the lexical tie rule
(stable lexical sort *after* neural sort). There was no dev-based policy
tuning. This development set was already reported historically, and is not a
novel hidden external corpus.

| Operating point | Supported / 5,928 | Unsupported rejected / 5,945 | Precision among all accepted | Overall selective accuracy* |
|---|---:|---:|---:|---:|
| Prior neural default | 4,566 (77.02%) | 441 (7.42%) | 40.80% | 42.17% |
| Prior neural strict | 1,317 (22.22%) | 5,207 (87.59%) | 62.30% | 54.95% |
| New balanced | 3,092 (52.16%) | 3,633 (61.11%) | 54.95% | 56.64% |
| New strict | 1,254 (21.15%) | 5,338 (89.79%) | 65.52% | 55.52% |
| New higher coverage | 4,184 (70.58%) | 1,910 (32.13%) | 47.20% | 51.33% |

*Selective accuracy = (accepted correct supporting sentences on answerable
questions + refused unanswerable questions) / all questions. Precision =
correct supporting sentence / all accepted answerable and unanswerable
questions. A support hit means the selected sentence in the selected source
paragraph encloses an annotated reference span. It does not certify factual
correctness. Answerable recall falls under the gate; **no broad accuracy
improvement is claimed.** Paired 95% article-bootstrap intervals in
[selective-results.json](../../../web/models/selective-results.json)
quantify these differences. New balanced vs prior default: unsupported
rejection +53.69 pp (95% CI +50.14 to +57.50 pp); evidence precision +14.15 pp
(+12.19 to +16.05 pp), support recall −24.87 pp. The answerable sentence F1
also drops with abstentions. The previous RAGBench .228 and .047 answer
numbers used a different output granularity/retrieval pipeline, and must not
be treated as a comparable accuracy improvement.

## Reproduce the lightweight gate

From the candidate root, use original local source files
`train-v2.0.json` and `dev-v2.0.json` from the
[SQuAD Explorer](https://rajpurkar.github.io/SQuAD-explorer/) (Rajpurkar et
al., SQuAD 2.0, CC BY-SA 4.0 source corpus). The scripts pin their SHA-256
values. Do not commit corpora, generated feature data, raw questions,
personal notes or answer text.

```sh
python -m pip install -r studies/models/rag_upgrade/requirements-selective.txt
node studies/models/rag_upgrade/collect_selective.js train /local/train-v2.0.json /local/train_features.jsonl
python studies/models/rag_upgrade/fit_selective.py /local/train_features.jsonl web/models/selective-weights.js
node studies/models/rag_upgrade/eval_selective.js /local/dev-v2.0.json web/models/selective-results.json
node studies/models/rag_upgrade/build_selective_data.js
node --test tests/selective_reader.test.js tests/ui_static.test.js
python -m http.server 8769 --bind 127.0.0.1 --directory web
# Open http://127.0.0.1:8769/models/rag.html
```

Rebuild the JS display data only from aggregate reports. The baseline
unmodified RAGBench viewer remains present; its original evidence is
historical. Actual Chromium 141 browser regression was completed using a previously
installed portable browser on this machine (1440×960 and 390×844).
The first run found page-level overflow from the added benchmark table on
mobile. A scoped, keyboard-focusable horizontally scrollable table region
fixed the issue; both viewport runs then passed. Verified accepted and
rejected source-note workflows, selected-citation semantics, all reader mode
switches, inert pasted markup, no page errors, no external requests and no
page-level horizontal overflow. Node tests 10/10 also cover source quotes,
Unicode offsets, method switching, unsupported illustrations, input budgets,
strict subset consistency, old probe, full-dev count parity and a DOM stub.
This is interaction/overflow QA, not a comprehensive accessibility audit.
Run `CHROME=/path/to/chromium python tests/browser_selective.py` locally
after installing Playwright and Chromium.

## Optional contextual span reader (CPU-only; separate from browser)

The optional local Python engine retrieves the top three distinct documents
using the existing Node neural reader, then runs a **pretrained imported**
TinyRoBERTa model to select a short span. It validates model hashes, uses a
384-token sliding window (96-token overlap), jointly searches valid start/end
pairs up to 30 tokens, scores versus the CLS null answer, checks exact source
offsets, and accepts only above a frozen threshold. No model data is sent to
external services at inference. No pickle or model-provided executable code
is loaded. It is not the browser gate, a new user-trained model, a paid API,
or a deployed service. The model and corpus are not part of the deliverable.

Model credit: [deepset/tinyroberta-squad2](https://huggingface.co/deepset/tinyroberta-squad2),
[onnx-community/tinyroberta-squad2-ONNX](https://huggingface.co/onnx-community/tinyroberta-squad2-ONNX),
CC BY 4.0; ONNX conversion original model attributed to deepset, pinned
revision `7c9f69b7e6228375169a4553bcfa6639152e3a69`.
The model author's card reports historical SQuAD dev performance. Our
sampled article-disjoint calibration/test replay on dev is therefore a
paired local implementation benchmark, **not independent model-level
generalisation or a new hidden test.**

```sh
python -m pip install -r studies/models/rag_upgrade/requirements-contextual.txt
mkdir -p /local/qa_model
base=https://huggingface.co/onnx-community/tinyroberta-squad2-ONNX/resolve/7c9f69b7e6228375169a4553bcfa6639152e3a69
curl -fL "$base/tokenizer.json" -o /local/qa_model/tokenizer.json
curl -fL "$base/onnx/model_quantized.onnx" -o /local/qa_model/model_quantized.onnx
# Reader automatically verifies both file SHA-256 hashes.
node studies/models/rag_upgrade/contextual_cases.js /local/dev-v2.0.json /local/contextual_cases_PRIVATE.json
python studies/models/rag_upgrade/eval_contextual.py /local/qa_model /local/contextual_cases_PRIVATE.json web/models/contextual-results.json
node studies/models/rag_upgrade/build_selective_data.js
RAG_QA_MODEL_DIR=/local/qa_model python -m unittest discover -s tests -p test_contextual_reader.py
```

The contextual sample JSON contains raw dataset text; keep it locally and
never publish it or copy it into the deliverable. To use custom local notes,
make a JSON file `{"question":"When did the library open?","sources":["The library opened in May 2018."]}`
and run:

```sh
python studies/models/rag_upgrade/contextual_reader.py /local/qa_model /local/my_notes.json --threshold 0.9080295562744142
```

The returned answer is an exact quote with source number (zero-based) and
Unicode code-point offsets or a null refusal. The CLI never emits arbitrary
generated text. The threshold was frozen before inspecting held-out test
outcomes; outside this dataset its transfer is not independently validated.

### Measured contextual reader result (paired local demo)

After the article-disjoint calibration sample (60 answerable + 60 unsupported;
11 articles), a margin threshold of **0.9080295562744142** was frozen under a
maximum 20% unsupported acceptance calibration target. The test used 100
answerable and 100 unsupported prompts from 24 other development articles,
selected using a fixed SHA-256 rule. No threshold tuning on test results.
Each method searched the same paragraph pool; the optional contextual reader
processed only the three ranked documents available to it (not a supplied
gold paragraph).

| Paired benchmark method | Answerable token F1 | Exact answer match (normalised) | Unsupported rejection | Answerable accepted |
|---|---:|---:|---:|---:|
| Prior neural default (sentence) | 0.2120 | 1/100 | 10/100 | 96/100 |
| Prior neural strict (sentence) | 0.0466 | 0/100 | 82/100 | 20/100 |
| Imported TinyRoBERTa (short span) | 0.8144 | 75/100 | 77/100 | 87/100 |

Token F1 uses a shared normalisation and counts answerable abstentions as
zero. Exact-match comparison is output-length sensitive: the prior reader
returns a complete sentence, while the contextual reader extracts a short
answer span. This is a controlled feature comparison, not a claim that a new
model was trained or improved over its original authors. The contextual
reader's 77% rejection is lower than prior strict (82%) and below the
calibration target of 80%; thresholds do not guarantee out-of-sample rates.
All selected contextual quote offsets were checked against the relevant
input source. The JSON report additionally preserves its test sample digest,
model revision, data hash, exact-match and gold paragraph counts.

A deterministic outer-sum indexing bug discovered during calibration was
fixed before reading any test metrics; the valid start/end pair selection
is regression-tested. Source code now factors that same unchanged operation
into `legal_span`. The actual pinned CPU model was exercised with independent
synthetic source notes and exact quote checks.

See [contextual-results.json](../../../web/models/contextual-results.json).
