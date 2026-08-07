"""Modular reranking node accepting a RAGSpace ``Reranking`` via DI."""

from __future__ import annotations

from ragspace.adapters.common import IdentityReranking
from ragspace.components import Reranking
from selfrag.metadata import append_component_trace


def build_node(reranking: Reranking | None = None):
    """Build a reranking node that uses the canonical Reranking protocol."""
    _reranking = reranking or IdentityReranking()

    async def node(state):
        query = state.get("query", state.get("question", ""))
        results = state.get("retrieval_results", [])
        reranked = _reranking.rerank(query, results, top_k=10)
        return {
            "retrieval_results": reranked,
            "component_trace": append_component_trace(
                state, stage="reranking", component=_reranking
            ),
        }

    return node
