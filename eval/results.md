### Retrieval ablation (BAAI/bge-small-en-v1.5)

| Config | Recall@1 | Recall@4 | MRR | Off-topic refused | ms/query |
|---|---|---|---|---|---|
| Dense only | 0.47 | 0.76 | 0.62 | – | 11 |
| BM25 only | 0.29 | 0.56 | 0.43 | – | 5 |
| Hybrid (RRF) | 0.47 | 0.82 | 0.63 | – | 16 |
| Hybrid + rerank | 0.56 | 0.74 | 0.65 | – | 199 |
| Hybrid + rerank + threshold | 0.56 | 0.74 | 0.65 | 0.83 | 133 |
