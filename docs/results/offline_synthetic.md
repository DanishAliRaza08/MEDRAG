# MedRAG evaluation (offline mode)

> Offline-mode figures exercise the harness with deterministic stand-ins and synthetic images; they are **not** clinical results.

Corpus: 61 documents, 497 chunks (HashingEmbedder + LexicalReranker).

## Retrieval: sample corpus (26 queries, complete labels)

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR | Mean ms | P95 ms |
|---|---|---|---|---|---|---|
| dense | 0.904 | 1.000 | 1.000 | 0.974 | 0.08 | 0.11 |
| sparse | 0.942 | 1.000 | 1.000 | 1.000 | 0.02 | 0.05 |
| hybrid | 0.904 | 1.000 | 1.000 | 0.981 | 0.11 | 0.15 |
| hybrid+rerank | 0.942 | 1.000 | 1.000 | 1.000 | 1.12 | 1.19 |

## Retrieval: full corpus incl. PubMed Central (46 developer-annotated queries)

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR | Mean ms | P95 ms |
|---|---|---|---|---|---|---|
| dense | 0.681 | 0.920 | 0.993 | 0.800 | 0.15 | 0.21 |
| sparse | 0.899 | 1.000 | 1.000 | 0.957 | 0.84 | 1.22 |
| hybrid | 0.790 | 1.000 | 1.000 | 0.902 | 1.22 | 1.51 |
| hybrid+rerank | 0.877 | 1.000 | 1.000 | 0.942 | 7.10 | 8.12 |


Models: embedder `hashing (offline)`, re-ranker `lexical (offline)`, VLM `offline-heuristic-vlm`, generator `offline-extractive`, verifier `Verifier/v2`.

## Clinical drafting (ablations)

| Variant | Ungrounded-claim rate | Report similarity | Finding accuracy | Verified | Iterations | Mean ms |
|---|---|---|---|---|---|---|
| full | 0.000 | 0.516 | 1.000 | 1.000 | 1.07 | 48.5 |
| single_pass | 0.071 | 0.507 | 1.000 | 0.929 | 1.00 | 47.2 |
| text_only | 0.000 | 0.115 | 0.500 | 1.000 | 1.00 | 30.9 |
| no_retrieval | 0.905 | 0.299 | 0.857 | 0.000 | 1.00 | 31.9 |

## Release gates

- retrieval_recall_at_5 (pmc set): **PASS** (value 1.0, threshold 0.8)
- full_hallucination_rate: **PASS** (value 0.0, threshold 0.1)
