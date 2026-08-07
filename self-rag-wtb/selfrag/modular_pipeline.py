"""Canonical four-stage Self-RAG pipeline using injected RAGSpace components.

This modular topology is separate from the original Self-RAG decision and
evidence-scoring graphs.  It exclusively uses ``modular_*`` nodes so restoring
the original retrieval/generation modules cannot overwrite adapter glue.
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from ragspace.components import (
    Chunking,
    Document,
    Generation,
    Query,
    Reranking,
    Retrieval,
)

from .metadata import component_trace_entry
from .nodes.modular_generation_node import build_node as generation_node
from .nodes.modular_query_node import build_node as query_node
from .nodes.modular_reranking_node import build_node as reranking_node
from .nodes.modular_retrieval_node import build_node as retrieval_node
from .state import SelfRAGModularState


def build_selfrag_modular_graph(
    *,
    retrieval: Retrieval,
    generation: Generation,
    reranking: Reranking | None = None,
    query: Query | None = None,
):
    """Return a compiled modular graph ready for direct invocation."""

    return build_selfrag_modular_state_graph(
        retrieval=retrieval,
        generation=generation,
        reranking=reranking,
        query=query,
    ).compile()


def build_selfrag_modular_state_graph(
    *,
    retrieval: Retrieval,
    generation: Generation,
    reranking: Reranking | None = None,
    query: Query | None = None,
):
    """Return the uncompiled modular ``StateGraph`` required by WTB."""

    graph = StateGraph(SelfRAGModularState)
    graph.add_node("query_processing", query_node(query))
    graph.add_node("retrieval", retrieval_node(retrieval))
    graph.add_node("reranking", reranking_node(reranking))
    graph.add_node("generation", generation_node(generation))

    graph.set_entry_point("query_processing")
    graph.add_edge("query_processing", "retrieval")
    graph.add_edge("retrieval", "reranking")
    graph.add_edge("reranking", "generation")
    graph.add_edge("generation", END)
    return graph


async def run_selfrag_five_slot(
    *,
    documents: list[Document],
    raw_query: str,
    chunking: Chunking,
    retrieval: Retrieval,
    generation: Generation,
    reranking: Reranking | None = None,
    query: Query | None = None,
) -> SelfRAGModularState:
    """Execute chunking plus the four online Self-RAG modular graph stages.

    Index resources supplied to ``retrieval`` remain explicit dependencies;
    the chunker can populate its document store before the graph starts.  The
    returned state contains both canonical chunks and a concrete per-slot
    provenance trace, which makes child-backed and swapped runs auditable.
    """

    chunks = chunking.chunk(documents)
    graph = build_selfrag_modular_graph(
        retrieval=retrieval,
        generation=generation,
        reranking=reranking,
        query=query,
    )
    return await graph.ainvoke(
        {
            "query": raw_query,
            "chunks": chunks,
            "component_trace": [
                component_trace_entry(stage="chunking", component=chunking)
            ],
        }
    )


__all__ = [
    "build_selfrag_modular_graph",
    "build_selfrag_modular_state_graph",
    "run_selfrag_five_slot",
]
