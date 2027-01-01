# RAG evidence continuation — runnable local review
Start with `studies/models/rag_upgrade/SELECTIVE_READER.md`. It gives the
frozen evaluation protocol, complete measurements, caveats, source credits,
reproduction commands, and model download instructions.

This isolated candidate contains the revised RAG viewer and its existing
baseline assets. Launch it from this folder with
`python -m http.server 8769 --bind 127.0.0.1 --directory web`, then open
`http://127.0.0.1:8769/models/rag.html`. Other portfolio navigation links
belong to the full parent website and are not included in this isolated
review archive.

The optional CPU contextual reader needs the separately downloaded, pinned
CC BY 4.0 ONNX checkpoint and the listed dependencies. This archive omits
source corpora, model checkpoints from external services, private notes,
credentials, raw feature data and dataset questions. It contains only source,
original published lightweight reader weights, aggregate evidence, QA and
synthetic screenshots. No public deployment or third-party communication
was performed.
