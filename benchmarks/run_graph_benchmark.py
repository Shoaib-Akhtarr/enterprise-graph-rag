import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.graph.knowledge_graph import graph_rag


def main():
    queries = [
        ("Carl Zeiss SMT", 4),
        ("Synopsys Inc.", 3),
        ("Constellation Energy", 3),
        ("ASML Holding N.V.", 4),
    ]
    local_results = []
    for seed, hops in queries:
        t0 = time.perf_counter()
        res = graph_rag.local_search(seed, max_hops=hops)
        ms = round((time.perf_counter() - t0) * 1000, 3)
        local_results.append({
            "seed": seed,
            "max_hops": hops,
            "nodes_reached": len(res["nodes_reached"]),
            "edges_traversed": len(res["edges"]),
            "cited_filings": len(res["cited_filings"]),
            "latency_ms": ms,
        })

    t0 = time.perf_counter()
    global_res = graph_rag.global_search("systemic semiconductor lithography custom silicon nuclear power")
    global_ms = round((time.perf_counter() - t0) * 1000, 3)

    kge_path = os.path.join(ROOT, "benchmarks", "kge_training_metrics.json")
    kge_metrics = json.load(open(kge_path, "r", encoding="utf-8")) if os.path.exists(kge_path) else {}

    report = {
        "filings": len(graph_rag.filings),
        "nodes": len(graph_rag.nodes),
        "triples": len(graph_rag.triples),
        "communities": len(graph_rag.communities),
        "local_traversal_benchmarks": local_results,
        "global_search": {
            "communities_analyzed": global_res["communities_analyzed"],
            "latency_ms": global_ms,
        },
        "transe_link_prediction": {
            "mrr": kge_metrics.get("link_prediction_mrr"),
            "hits_at_3": kge_metrics.get("hits_at_3"),
            "hits_at_1": kge_metrics.get("hits_at_1"),
        },
    }
    with open(os.path.join(ROOT, "benchmarks", "benchmark_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md = (
        "# Enterprise GraphRAG Benchmark Report\n\n"
        f"- **Graph Scale:** {report['filings']} SEC 10-K filings, {report['nodes']} entities, {report['triples']} triples, {report['communities']} communities\n"
        f"- **PyTorch TransE Link Prediction:** MRR = **{kge_metrics.get('link_prediction_mrr')}**, Hits@3 = **{kge_metrics.get('hits_at_3')}**\n\n"
        "| Seed Entity | Hops | Nodes Reached | Edges | Filings Cited | Latency (ms) |\n"
        "|---|---:|---:|---:|---:|---:|\n"
        + "\n".join(
            f"| {r['seed']} | {r['max_hops']} | {r['nodes_reached']} | {r['edges_traversed']} | {r['cited_filings']} | {r['latency_ms']} |"
            for r in local_results
        )
    )
    with open(os.path.join(ROOT, "benchmarks", "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
