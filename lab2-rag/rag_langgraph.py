"""
Lab 2, framework version: the same RAG pipeline orchestrated with LangGraph.

The steps (chunking, embedding, retrieval, generation) are reused from rag_core.py.
LangGraph adds the structure: named steps (nodes), the order between them (edges),
a shared state object, and a branch that skips the model when nothing relevant is found.

    START -> retrieve -> (relevant?) -> generate -> END
                              \\-> not_covered -> END

Run it:
    pip install langgraph
    export OPENAI_API_KEY=sk-...
    python rag_langgraph.py "My VPN keeps dropping at home"
"""

from __future__ import annotations

import sys
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

import rag_core as rag


class RAGState(TypedDict, total=False):
    question: str
    hits: list          # list of (Chunk, score)
    answer: str


def make_graph(index: rag.Index):
    """Build the graph once; it can then answer many questions."""

    def retrieve_node(state: RAGState) -> RAGState:
        return {"hits": rag.retrieve(state["question"], index)}

    def route_after_retrieve(state: RAGState) -> str:
        best_score = state["hits"][0][1] if state["hits"] else 0.0
        return "generate" if best_score >= rag.MIN_SCORE else "not_covered"

    def generate_node(state: RAGState) -> RAGState:
        return {"answer": rag.generate(state["question"], state["hits"])}

    def not_covered_node(state: RAGState) -> RAGState:
        return {"answer": f"{rag.NOT_COVERED}: I couldn't find this in our help articles. Please raise a ticket."}

    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("not_covered", not_covered_node)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", route_after_retrieve,
                                {"generate": "generate", "not_covered": "not_covered"})
    graph.add_edge("generate", END)
    graph.add_edge("not_covered", END)
    return graph.compile()


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "My VPN disconnects every few minutes when I work from home"
    app = make_graph(rag.build_index())
    result = app.invoke({"question": question})
    for chunk, score in result["hits"]:
        print(f"  {score:.2f}  {chunk.article_id} / {chunk.section}")
    print("\n" + result["answer"])
