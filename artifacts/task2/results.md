# Task 2 results

Dense backend: **sentence-transformers/all-MiniLM-L6-v2** 

Coverage: 244/244 records, 1,000,000 words, 5413 passages (Sparse, Dense and Hybrid all index the same passages).

## Retrieval (strict 50% overlap rule)

| Query | Sparse R@5 / MRR@5 | Dense R@5 / MRR@5 | Hybrid R@5 / MRR@5 |
|---|---|---|---|
| Q01 | 1.00 / 0.33 | 0.00 / 0.00 | 1.00 / 0.33 |
| Q02 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Q03 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| Q04 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Q05 | 1.00 / 1.00 | 1.00 / 0.50 | 1.00 / 1.00 |
| Q06 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Q07 | 1.00 / 0.20 | 1.00 / 0.25 | 1.00 / 0.33 |
| Q08 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| Q09 | 1.00 / 1.00 | 1.00 / 0.50 | 1.00 / 0.50 |
| Q10 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| **mean** | **0.600 / 0.453** | **0.500 / 0.325** | **0.600 / 0.417** |
| mean, 25% overlap (sensitivity only) | 0.800 / 0.600 | 0.600 / 0.425 | 0.800 / 0.553 |

## First document IDs (top 3 documents per method)

| Query | Reference doc(s) | Sparse | Dense | Hybrid |
|---|---|---|---|---|
| Q01 | sc-796c056cd27c4167 | sc-2438a5933b0f5db1, sc-796c056cd27c4167, sc-26aa2adfaf277f30 | sc-26aa2adfaf277f30, sc-796c056cd27c4167, sc-7e4e483983b04ca5 | sc-796c056cd27c4167, sc-26aa2adfaf277f30, sc-7e4e483983b04ca5 |
| Q02 | sc-7e4e483983b04ca5 | sc-2438a5933b0f5db1, sc-26aa2adfaf277f30, sc-7e4e483983b04ca5 | sc-26aa2adfaf277f30, sc-2438a5933b0f5db1, sc-7e4e483983b04ca5 | sc-26aa2adfaf277f30, sc-7e4e483983b04ca5, sc-2438a5933b0f5db1 |
| Q03 | sc-2438a5933b0f5db1 | sc-2438a5933b0f5db1, sc-26aa2adfaf277f30, sc-7e4e483983b04ca5 | sc-2438a5933b0f5db1, sc-796c056cd27c4167, sc-26aa2adfaf277f30 | sc-2438a5933b0f5db1, sc-26aa2adfaf277f30, sc-796c056cd27c4167 |
| Q04 | sc-efbf193a24e75f12 | sc-efbf193a24e75f12, sc-ab2a746e4d3deaf9, sc-d49d61fc4803b680 | sc-ab2a746e4d3deaf9, sc-efbf193a24e75f12, sc-d49d61fc4803b680 | sc-ab2a746e4d3deaf9, sc-efbf193a24e75f12, sc-d49d61fc4803b680 |
| Q05 | sc-4c4284c9c3e39208 | sc-4c4284c9c3e39208, sc-d49d61fc4803b680, sc-71a194b827fe7b96 | sc-d49d61fc4803b680, sc-4c4284c9c3e39208, sc-cda23a965265eca6 | sc-4c4284c9c3e39208, sc-d49d61fc4803b680, sc-71a194b827fe7b96 |
| Q06 | sc-abaf0e20b5b849c1 | sc-abaf0e20b5b849c1, sc-d49d61fc4803b680, sc-b054af6aaabcea54 | sc-abaf0e20b5b849c1, sc-d49d61fc4803b680, sc-cda23a965265eca6 | sc-abaf0e20b5b849c1, sc-ab2a746e4d3deaf9, sc-d49d61fc4803b680 |
| Q07 | sc-8fcec41b4f558d04 | sc-8fcec41b4f558d04, sc-03d72be4fab2889e, sc-e81b93f8b137786f | sc-8fcec41b4f558d04, sc-eca0bff456758075, sc-8b9e5a05744ade23 | sc-8fcec41b4f558d04, sc-03d72be4fab2889e, sc-dbf4fc5fb3102d53 |
| Q08 | sc-cda23a965265eca6 | sc-cda23a965265eca6, sc-6bad088d09bc41c0, sc-2438a5933b0f5db1 | sc-cda23a965265eca6, sc-2438a5933b0f5db1, sc-d49d61fc4803b680 | sc-cda23a965265eca6, sc-2438a5933b0f5db1, sc-f779aac6b4d00d4a |
| Q09 | statute-contract-extract | statute-contract-extract, statute-arbitration-extract, statute-limitation-extract | statute-contract-extract, statute-limitation-extract, statute-arbitration-extract | statute-contract-extract, statute-limitation-extract, statute-arbitration-extract |
| Q10 | sc-ab2a746e4d3deaf9, sc-efbf193a24e75f12 | sc-ab2a746e4d3deaf9, sc-efbf193a24e75f12, sc-2438a5933b0f5db1 | sc-ab2a746e4d3deaf9, sc-d49d61fc4803b680, sc-efbf193a24e75f12 | sc-ab2a746e4d3deaf9, sc-efbf193a24e75f12, sc-d49d61fc4803b680 |

## Graph off / on (Hybrid)

| Case | off R@5/MRR@5 | on (guarded slots) | on (equal-weight RRF, ablation) |
|---|---|---|---|
| Q01 | 1.00 / 0.33 | 1.00 / 0.33 | 0.00 / 0.00 |
| Q03 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.20 |
| Q09 | 1.00 / 0.50 | 1.00 / 0.50 | 1.00 / 1.00 |