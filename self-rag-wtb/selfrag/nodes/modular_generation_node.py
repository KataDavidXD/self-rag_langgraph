"""Modular generation node accepting a RAGSpace ``Generation`` via DI."""

from __future__ import annotations

from ragspace.components import Generation
from selfrag.metadata import append_component_trace


def build_node(generation: Generation):
    """Build a generation node that calls the canonical Generation protocol."""

    async def node(state):
        query = state.get("query", state.get("question", ""))
        context = state.get("retrieval_results", [])
        result = generation.generate(query=query, context=context)
        return {
            "generation_result": result,
            "final_pred": result.output,
            "component_trace": append_component_trace(
                state, stage="generation", component=generation
            ),
        }

    return node
