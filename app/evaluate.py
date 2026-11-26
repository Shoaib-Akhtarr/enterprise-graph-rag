import time
from app.graph.knowledge_graph import graph_rag

def run_benchmark():
    start = time.perf_counter()
    # Multi-hop query: Zeiss -> ASML -> TSMC -> NVIDIA -> Microsoft Azure
    local_res = graph_rag.local_search("How does Carl Zeiss SMT affect Microsoft Azure?", max_hops=4)
    global_res = graph_rag.global_search("What are the systemic supply chain bottlenecks across all 10-K filings?")
    elapsed = (time.perf_counter() - start) * 1000

    reached_msft = "Microsoft Azure" in local_res["nodes_reached"]
    reached_tsmc = "TSMC" in local_res["nodes_reached"]
    return {
        "graph_nodes": len(graph_rag.nodes),
        "graph_edges": len(graph_rag.triples),
        "4_hop_supply_chain_resolved": reached_msft and reached_tsmc,
        "global_communities_synthesized": global_res["communities_analyzed"],
        "avg_latency_ms": round(elapsed, 2)
    }

if __name__ == "__main__":
    print("=== ENTERPRISE GRAPHRAG (SEC 10-K) BENCHMARK ===")
    for k, v in run_benchmark().items():
        print(f"  {k}: {v}")
