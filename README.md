# 🌐 Enterprise GraphRAG Engine (SEC 10-K Supply Chain Prototype)

Knowledge Graph + Hierarchical Community Summarization RAG engine over 15 curated SEC 10-K semiconductor & cloud supply-chain filings (`data/sec_10k_corpus.json`).

- **k-Hop Local Traversal:** Bidirectional BFS entity graph traversal across 32 nodes / 55 edges.
- **PyTorch TransE Integration (`artifacts/kge_transe.pt`):** Loaded directly into `EnterpriseGraphRAG.local_search()` to score latent link predictions alongside explicit graph paths (MRR = 0.8315, Hits@3 = 0.9273).
- **Global Search:** Community summary synthesis across 5 supply-chain clusters.

> *Part of the broader research prototypes supporting [`unified-enterprise-rag-platform`](https://github.com/Shoaib-Akhtarr/unified-enterprise-rag-platform).*

```bash
python training/train_link_predictor.py
python benchmarks/run_graph_benchmark.py
pytest -v tests/
```
