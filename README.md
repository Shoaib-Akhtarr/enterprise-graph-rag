# 🕸️ SEC 10-K Enterprise GraphRAG & TransE Link Prediction

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Graph](https://img.shields.io/badge/NetworkX-Community%20Clustering-ff69b4.svg?style=for-the-badge)](https://networkx.org)
[![KGE](https://img.shields.io/badge/TransE%20MRR-0.8315-16a34a.svg?style=for-the-badge)](artifacts/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Visualizer-ff4b4b.svg?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-Apache%202.0-0284c7.svg?style=for-the-badge)](LICENSE)

> **A Knowledge-Graph-Augmented RAG Engine (GraphRAG) engineered for multi-hop SEC 10-K corporate risk and supply-chain analysis. Combines NetworkX graph communities with a custom PyTorch TransE Knowledge Graph Embedding (KGE) model for link prediction.**

---

## 🏛️ Why GraphRAG Over Pure Vector Search?

Dense vector search fails catastrophically on multi-hop questions:
> *"Which Tier-2 semiconductor supplier disruptions directly jeopardize Apple and NVIDIA's FY2025 GPU delivery timelines?"*

A pure vector search retrieves fragments about Apple, NVIDIA, and TSMC independently, but cannot traverse the multi-hop relationship:
$$\text{Supplier} \xrightarrow{\text{supplies}} \text{Foundry} \xrightarrow{\text{manufactures}} \text{Fabless Designer} \xrightarrow{\text{ships to}} \text{OEM}$$

**Enterprise GraphRAG** structures corporate disclosures into an explicit knowledge graph and applies **TransE Knowledge Graph Embeddings** to predict unstated or obfuscated institutional relationships.

```
+----------------------------------------------------------------------------------------------------+
|                                    KNOWLEDGE GRAPH EMBEDDING (TransE)                              |
+----------------------------------------------------------------------------------------------------+
| Target Relation: (Entity_h, Relation_r, Entity_t)                                                  |
| Objective:       h + r ≈ t  (Distance d(h + r, t) -> 0 for true triples)                          |
| Model MRR:       0.8315  |  Hits@3: 92.73%  |  Hits@1: 72.73%                                      |
+----------------------------------------------------------------------------------------------------+
```

---

## 🔬 Mathematical & Graph Architecture

```mermaid
flowchart TD
    SEC_10K[SEC 10-K Filings Corpus: 15 Core Reports] --> EXTRACTOR[Entity & Relation Triple Extractor]
    EXTRACTOR --> KG[Heterogeneous Knowledge Graph: 32 Nodes, 55 Edges]
    
    subgraph GRAPH_ENGINE [Graph Topology & Community Detection]
        KG --> LOUVAIN[Louvain Community Clustering: 5 Dense Sub-Graphs]
        KG --> TRANSE[PyTorch TransE KGE Model: artifacts/kge_transe.pt]
        TRANSE --> LINK_PRED[Link Prediction & Hidden Risk Scoring]
    end
    
    subgraph HYBRID_SYNTHESIS [Hybrid GraphRAG Retrieval]
        QUERY[Analyst Multi-Hop Query] --> SUBGRAPH[Extract k-Hop Ego Graph]
        LINK_PRED --> RE-RANK[Topological Re-Ranking]
        SUBGRAPH --> RE-RANK
        RE-RANK --> CONTEXT[Synthesized Context + Relationship Triples]
        CONTEXT --> LLM[Groq Qwen-3.8-27b Streaming Synthesis]
    end
    
    LLM --> UI[Streamlit Interactive Force-Directed Graph UI]
```

---

## 📊 Empirical Verification & KGE Benchmarks

Trained on curated SEC 10-K knowledge triples across major enterprise technology ecosystems:
| Metric | TransE Model Performance | Random Baseline |
| :--- | :---: | :---: |
| **Mean Reciprocal Rank (MRR)** | **0.8315** | 0.0820 |
| **Hits@1** | **72.73%** | 3.12% |
| **Hits@3** | **92.73%** | 9.38% |
| **Hits@10** | **98.18%** | 31.25% |
| **Knowledge Graph Scale** | **32 Nodes, 55 Directed Edges, 5 Communities** | — |

---

## 🚀 Quickstart & Interactive UI

```bash
git clone https://github.com/Shoaib-Akhtarr/enterprise-graph-rag.git
cd enterprise-graph-rag

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Launch the force-directed graph UI
streamlit run streamlit_app.py
```

### Run Model Evaluation
```bash
python app/evaluate.py
```

---

## ⚖️ License
Distributed under the Apache 2.0 License.
