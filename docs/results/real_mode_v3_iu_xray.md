# MedRAG evaluation (real mode)



Corpus: 61 documents, 497 chunks (BGEM3Embedder + CrossEncoderReranker).

## Retrieval: sample corpus (26 queries, complete labels)

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR | Mean ms | P95 ms |
|---|---|---|---|---|---|---|
| hybrid+rerank | 0.942 | 1.000 | 1.000 | 1.000 | 3277.69 | 3525.02 |

## Retrieval: full corpus incl. PubMed Central (46 developer-annotated queries)

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR | Mean ms | P95 ms |
|---|---|---|---|---|---|---|
| hybrid+rerank | 0.920 | 1.000 | 1.000 | 0.967 | 3101.44 | 5027.22 |


Models: embedder `BAAI/bge-m3`, re-ranker `BAAI/bge-reranker-v2-m3`, VLM `qwen2.5-vl+specialist`, generator `llm`, verifier `NLIVerifier/v2`.

## Real chest X-rays: IU X-ray (real mode, 20 studies with radiologist reports)

| Variant | Precision | Recall | F1 | Normal/abnormal acc. | Ungrounded rate | Similarity | Claims supported/total | Verified | Iterations | Mean s |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.400 | 0.429 | 0.414 | 0.850 | 0.167 | 0.929 | 2.0/2.5 | 0.80 | 1.40 | 120.3 |

## Release gates

- retrieval_recall_at_5 (pmc set): **PASS** (value 1.0, threshold 0.8)
- full_hallucination_rate: **FAIL** (value 0.1667, threshold 0.1)
