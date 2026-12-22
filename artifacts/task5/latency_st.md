# Task 5 - search latency before/after (st:sentence-transformers/all-MiniLM-L6-v2)

Operation: Hybrid top-20 retrieval (filters on, graph off) + reranker feature extraction, ten public questions, full library.
Hardware: Intel64 Family 6 Model 154 Stepping 3, GenuineIntel, 12 logical cores, 15.7 GiB RAM, GPU: none used; 1 process.
Corpus: 244 records, 1,000,000 words, 5413 passages. Index build: 21.2 s. Units: ms per request.

| Configuration | requests | mean ms | median ms | p90 ms | first-pass mean ms |
|---|---|---|---|---|---|
| A baseline (no reuse) | 50 | 142.81 | 126.91 | 220.27 | 132.94 |
| B optimised, first-time requests (cache cleared before every request) | 50 | 57.09 | 55.52 | 74.65 | 78.25 |
| C optimised, repeated requests (cache warm after first pass) | 50 | 11.99 | 8.12 | 28.46 | 28.65 |

Median speed-up: B/A x2.29, C/A x15.63. Rankings identical: True; features identical: True.
Quality (Recall@5 / MRR@5 over the ten questions): baseline 0.600 / 0.417; optimised 0.600 / 0.417.
RAM (MiB): before index 112.4, after baseline 621.5, after cached runs 621.6, peak None; cache holds 0.41 MiB.
Client switch reuses nothing: True.

## Growth

| fraction | words | passages | sparse build s | dense build s | hybrid median ms | sparse query ms | dense query ms | RSS MiB |
|---|---|---|---|---|---|---|---|---|
| 0.25 | 292,947 | 1584 | 0.41 | 147.07 | 29.6 | 2.96 | 27.76 | 754.1 |
| 0.5 | 533,705 | 2886 | 0.8 | 252.66 | 25.69 | 2.19 | 17.44 | 706.5 |
| 1.0 | 1,000,000 | 5413 | 1.68 | 0.0 | 24.03 | 3.46 | 32.41 | 826.7 |

Linear extrapolation to 10M words: {'sparse_build_s': 17.8, 'dense_build_s': 0.0, 'hybrid_median_ms': 24.0, 'sparse_query_ms': 9.8, 'dense_query_ms': 91.6}