import json
import os
from collections import deque
from typing import List, Dict, Any, Set

class EnterpriseGraphRAG:
    """
    Knowledge Graph + Community Summarization RAG Engine over SEC 10-K Filings.
    Supports Local Search (k-hop BFS entity traversal) and Global Search (community summaries).
    """
    def __init__(self, data_path: str = None):
        if data_path is None:
            data_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "sec_10k_corpus.json"
            )
        with open(data_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.filings = {f["filing_id"]: f for f in self.data["filings"]}
        self.triples = self.data["triples"]
        self.communities = self.data["communities"]

        # Build bidirectional adjacency list for fast k-hop traversal
        self.adjacency: Dict[str, List[Dict[str, str]]] = {}
        self.nodes: Set[str] = set()
        for t in self.triples:
            src, rel, tgt, fid = t["source"], t["relation"], t["target"], t["filing"]
            self.nodes.add(src)
            self.nodes.add(tgt)
            self.adjacency.setdefault(src, []).append({"target": tgt, "relation": rel, "direction": "OUT", "filing": fid})
            self.adjacency.setdefault(tgt, []).append({"target": src, "relation": rel, "direction": "IN", "filing": fid})

    def find_matching_entities(self, query: str) -> List[str]:
        q_lower = query.lower()
        matched = [node for node in self.nodes if node.lower() in q_lower]
        # Partial token fallback
        if not matched:
            for node in self.nodes:
                if any(tok in q_lower for tok in node.lower().split() if len(tok) > 3):
                    matched.append(node)
        return matched

    def local_search(self, query: str, max_hops: int = 3) -> Dict[str, Any]:
        """
        K-Hop BFS Traversal from anchor entities discovered in the query.
        Returns connected subgraph paths and cited 10-K filings.
        """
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
                    "filing": edge["filing"]
                })
                cited_filings.add(edge["filing"])
                if tgt not in visited:
                    visited.add(tgt)
                    queue.append((tgt, depth + 1))

        return {
            "search_mode": "LOCAL_GRAPH_TRAVERSAL",
            "seed_entities": seeds,
            "hops_traversed": max_hops,
            "nodes_reached": sorted(list(visited)),
            "edges": discovered_edges,
            "cited_filings": sorted(list(cited_filings))
        }

    def global_search(self, query: str) -> Dict[str, Any]:
        """
        Global Search over Leiden/hierarchical community summaries.
        Answers holistic systemic questions spanning the entire corpus.
        """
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
            "synthesized_insight": " | ".join(c["summary"] for c in selected)
        }

graph_rag = EnterpriseGraphRAG()
