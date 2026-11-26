from fastapi.testclient import TestClient
from app.main import app
from app.graph.knowledge_graph import graph_rag

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["nodes"] >= 20
    assert r.json()["edges"] >= 50

def test_multihop_local_traversal():
    # Carl Zeiss SMT -> ASML -> TSMC -> NVIDIA -> Microsoft Azure (4 hops)
    res = graph_rag.local_search("Carl Zeiss SMT", max_hops=4)
    assert "ASML Holding N.V." in res["nodes_reached"]
    assert "TSMC" in res["nodes_reached"]
    assert "NVIDIA Corporation" in res["nodes_reached"]
    assert "Microsoft Azure" in res["nodes_reached"]

def test_global_community_search():
    r = client.post("/api/v1/graph/global-search", json={"query": "systemic risks semiconductor chokepoint"})
    assert r.status_code == 200
    assert r.json()["communities_analyzed"] >= 5
