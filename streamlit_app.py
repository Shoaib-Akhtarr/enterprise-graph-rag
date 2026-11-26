import os
import sys
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.graph.knowledge_graph import graph_rag

st.set_page_config(page_title="Enterprise GraphRAG (SEC 10-K)", page_icon="🕸️", layout="wide")
st.title("🕸️ Enterprise GraphRAG — SEC EDGAR 10-K Explorer")
st.caption("K-Hop BFS Supply-Chain Traversal & Hierarchical Community Synthesis")

with st.sidebar:
    st.header("Knowledge Graph Stats")
    st.metric("10-K Filings", len(graph_rag.filings))
    st.metric("Graph Entities (Nodes)", len(graph_rag.nodes))
    st.metric("Verified Triples (Edges)", len(graph_rag.triples))
    st.metric("Leiden Communities", len(graph_rag.communities))

mode = st.radio("Search Mode:", ["Local Search (k-Hop BFS)", "Global Search (Community Synthesis)"], horizontal=True)

if mode.startswith("Local"):
    presets = [
        "Carl Zeiss SMT",
        "Synopsys Inc.",
        "Constellation Energy",
        "NVIDIA Corporation",
        "Broadcom Inc.",
    ]
    chosen = st.selectbox("Sample Anchor Entity / Query:", presets)
    query = st.text_input("Entity or supply-chain query:", value=chosen)
    max_hops = st.slider("Max BFS Hops:", min_value=1, max_value=5, value=4)

    if st.button("Traverse Knowledge Graph", type="primary"):
        res = graph_rag.local_search(query, max_hops=max_hops)
        c1, c2, c3 = st.columns(3)
        c1.metric("Seed Entities", len(res["seed_entities"]))
        c2.metric("Nodes Reached", len(res["nodes_reached"]))
        c3.metric("Cited 10-K Filings", len(res["cited_filings"]))

        st.subheader("Nodes Reached")
        st.write(", ".join(f"`{n}`" for n in res["nodes_reached"]))

        st.subheader("Discovered Supply-Chain & Corporate Edges")
        if res["edges"]:
            st.dataframe(pd.DataFrame(res["edges"]), use_container_width=True)
        else:
            st.warning("No matching edges found for that query.")

        st.subheader("Cited SEC 10-K Filings")
        for fid in res["cited_filings"]:
            filing = graph_rag.filings.get(fid)
            if filing:
                with st.expander(f"[{fid}] {filing['company']} — {filing['section']}"):
                    st.write(filing["text"])
else:
    query = st.text_input(
        "Global systemic query:",
        value="What are the systemic semiconductor lithography, custom XPU, and nuclear power bottlenecks?",
    )
    if st.button("Run Global Community Synthesis", type="primary"):
        res = graph_rag.global_search(query)
        st.metric("Communities Analyzed", res["communities_analyzed"])
        st.subheader("Synthesized Systemic Insight")
        st.info(res["synthesized_insight"])
        for comm in res["summaries"]:
            with st.expander(f"[{comm['community_id']}] {comm['title']}"):
                st.write(comm["summary"])
                st.caption("Key Entities: " + ", ".join(comm["entities"]))
