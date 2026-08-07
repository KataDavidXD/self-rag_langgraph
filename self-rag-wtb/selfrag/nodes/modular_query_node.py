"""Modular query-processing node accepting a RAGSpace ``Query`` via DI."""

from __future__ import annotations

from ragspace.adapters.common import IdentityQuery
from ragspace.components import Query, QueryContext
from selfrag.metadata import append_component_trace


def build_node(query: Query | None = None):
    """Build a query-processing node that uses the canonical Query protocol."""
    _query = query or IdentityQuery()

    async def node(state):
        raw_query = state.get("query", state.get("question", ""))
        context = QueryContext(topic=raw_query)
        expanded = _query.process(raw_query, context)
        return {
            "expanded_queries": expanded,
            "query": raw_query,
            "component_trace": append_component_trace(
                state, stage="query", component=_query
            ),
        }

    return node
