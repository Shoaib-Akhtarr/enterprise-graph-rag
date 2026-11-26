# Enterprise GraphRAG Benchmark Report

- **Graph Scale:** 15 SEC 10-K filings, 32 entities, 55 triples, 5 communities
- **PyTorch TransE Link Prediction:** MRR = **0.8315**, Hits@3 = **0.9273**

| Seed Entity | Hops | Nodes Reached | Edges | Filings Cited | Latency (ms) |
|---|---:|---:|---:|---:|---:|
| Carl Zeiss SMT | 4 | 29 | 71 | 13 | 0.227 |
| Synopsys Inc. | 3 | 32 | 88 | 15 | 0.166 |
| Constellation Energy | 3 | 18 | 34 | 10 | 0.07 |
| ASML Holding N.V. | 4 | 32 | 103 | 15 | 0.129 |