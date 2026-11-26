from fastapi import FastAPI
from pydantic import BaseModel
from app.graph.knowledge_graph import graph_rag

app = FastAPI(title="Enterprise GraphRAG Engine (SEC 10-K)", version="1.0.0")

class QueryReq(BaseModel):
    query: str
    max_hops: int = 3

@app.get("/health")
def health():
    return {"status": "healthy", "nodes": len(graph_rag.nodes), "edges": len(graph_rag.triples)}

@app.post("/api/v1/graph/local-search")
def local_search(req: QueryReq):
    return graph_rag.local_search(req.query, max_hops=req.max_hops)

@app.post("/api/v1/graph/global-search")
def global_search(req: QueryReq):
    return graph_rag.global_search(req.query)
