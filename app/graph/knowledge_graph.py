import json
import os
from collections import deque
from typing import Any, Dict, List, Set
import torch


class EnterpriseGraphRAG:
    """
    Knowledge Graph + Community Summarization RAG Engine over SEC 10-K Filings.
    Combines k-hop BFS traversal, global community synthesis, and trained PyTorch TransE
    link prediction (artifacts/kge_transe.pt) for latent dependency inference.
    """

    def __init__(self, data_path: str = None):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if data_path is None:
            data_path = os.path.join(root, "data", "sec_10k_corpus.json")
        with open(data_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.filings = {f["filing_id"]: f for f in self.data["filings"]}
        self.triples = self.data["triples"]
        self.communities = self.data["communities"]

        self.adjacency: Dict[str, List[Dict[str, str]]] = {}
        self.nodes: Set[str] = set()
        for t in self.triples:
            src, rel, tgt, fid = t["source"], t["relation"], t["target"], t["filing"]
            self.nodes.add(src)
            self.nodes.add(tgt)
            self.adjacency.setdefault(src, []).append({"target": tgt, "relation": rel, "direction": "OUT", "filing": fid})
            self.adjacency.setdefault(tgt, []).append({"target": src, "relation": rel, "direction": "IN", "filing": fid})

        self.kge_ckpt = None
        ckpt_path = os.path.join(root, "artifacts", "kge_transe.pt")
        if os.path.exists(ckpt_path):
            self.kge_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    def predict_transe_links(self, entity: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Uses trained PyTorch TransE embeddings to score top implied supply-chain targets."""
        if not self.kge_ckpt:
            return []
        ent2id = self.kge_ckpt["ent2id"]
        rel2id = self.kge_ckpt["rel2id"]
        if entity not in ent2id or not rel2id:
            return []

        ent_emb = self.kge_ckpt["state_dict"]["ent_emb.weight"]
        rel_emb = self.kge_ckpt["state_dict"]["rel_emb.weight"]
        h_vec = ent_emb[ent2id[entity]]
        id2ent = {i: e for e, i in ent2id.items()}

        scored = []
        with torch.no_grad():
            for rel_name, r_idx in rel2id.items():
                proj = h_vec + rel_emb[r_idx]
                dists = torch.norm(ent_emb - proj.unsqueeze(0), p=2, dim=-1)
                best_idx = int(torch.argmin(dists).item())
                target_name = id2ent[best_idx]
                if target_name != entity:
                    scored.append((float(dists[best_idx].item()), rel_name, target_name))
        scored.sort(key=lambda x: x[0])
        return [
            {"source": entity, "relation": r, "predicted_target": t, "transe_l2_distance": round(dist, 4)}
            for dist, r, t in scored[:top_k]
        ]

    def find_matching_entities(self, query: str) -> List[str]:
        q_lower = query.lower()
        matched = [node for node in self.nodes if node.lower() in q_lower]
        if not matched:
            for node in self.nodes:
                if any(tok in q_lower for tok in node.lower().split() if len(tok) > 3):
                    matched.append(node)
        return matched

    def local_search(self, query: str, max_hops: int = 3) -> Dict[str, Any]:
        seeds = self.find_matching_entities(query)
        visited = set(seeds)
        queue = deque([(s, 0) for s in seeds])
        discovered_edges = []
        cited_filings = set()

        while queue:
            curr, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for edge in self.adjacency.get(curr, []):
                tgt = edge["target"]
                discovered_edges.append({
                    "from": curr,
                    "relation": edge["relation"],
                    "direction": edge["direction"],
                    "to": tgt,
                    "filing": edge["filing"],
                })
                cited_filings.add(edge["filing"])
                if tgt not in visited:
                    visited.add(tgt)
                    queue.append((tgt, depth + 1))

        transe_preds = self.predict_transe_links(seeds[0], top_k=3) if seeds else []
        return {
            "search_mode": "LOCAL_GRAPH_TRAVERSAL",
            "seed_entities": seeds,
            "hops_traversed": max_hops,
            "nodes_reached": sorted(list(visited)),
            "edges": discovered_edges,
            "cited_filings": sorted(list(cited_filings)),
            "transe_predicted_links": transe_preds,
        }

    def global_search(self, query: str) -> Dict[str, Any]:
        q_tokens = set(query.lower().split())
        scored_comms = []
        for comm in self.communities:
            text = (comm["title"] + " " + comm["summary"] + " " + " ".join(comm["entities"])).lower()
            overlap = sum(1 for t in q_tokens if t in text and len(t) > 3)
            scored_comms.append((overlap, comm))

        scored_comms.sort(key=lambda x: x[0], reverse=True)
        selected = [c for _, c in scored_comms]
        return {
            "search_mode": "GLOBAL_COMMUNITY_SYNTHESIS",
            "communities_analyzed": len(selected),
            "summaries": selected,
            "synthesized_insight": " | ".join(c["summary"] for c in selected),
        }


graph_rag = EnterpriseGraphRAG()
