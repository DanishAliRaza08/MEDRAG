# MedRAG evaluation (real mode)



Corpus: 46 documents, 340 chunks (BGEM3Embedder + CrossEncoderReranker).

## Retrieval: sample corpus (26 queries, complete labels)

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR | Mean ms | P95 ms |
|---|---|---|---|---|---|---|
| hybrid+rerank | 0.942 | 1.000 | 1.000 | 1.000 | 1399.39 | 1548.13 |

## Retrieval: full corpus incl. PubMed Central (31 developer-annotated queries)

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR | Mean ms | P95 ms |
|---|---|---|---|---|---|---|
| hybrid+rerank | 0.946 | 1.000 | 1.000 | 0.984 | 2147.20 | 2608.48 |


Models: embedder `BAAI/bge-m3`, re-ranker `BAAI/bge-reranker-v2-m3`, VLM `qwen2.5-vl+specialist`, generator `llm`, verifier `NLIVerifier/v2`.

## Real chest X-rays: IU X-ray (real mode, 20 studies with radiologist reports)

| Variant | Precision | Recall | F1 | Normal/abnormal acc. | Ungrounded rate | Similarity | Claims supported/total | Verified | Iterations | Mean s |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.400 | 0.429 | 0.414 | 0.850 | 0.067 | 0.929 | 2.4/2.5 | 0.90 | 1.40 | 80.9 |
| single_pass | 0.400 | 0.429 | 0.414 | 0.850 | 0.100 | 0.929 | 2.2/2.5 | 0.80 | 1.00 | 68.4 |
| text_only | 0.000 | 0.000 | 0.000 | 0.650 | 0.667 | 0.941 | 1.0/3.0 | 0.00 | 3.00 | 97.2 |
| no_retrieval | 0.400 | 0.429 | 0.414 | 0.850 | 0.850 | 0.923 | 0.5/1.4 | 0.15 | 1.00 | 38.5 |

## Release gates

- retrieval_recall_at_5 (pmc set): **PASS** (value 1.0, threshold 0.8)
- full_hallucination_rate: **PASS** (value 0.0667, threshold 0.1)
