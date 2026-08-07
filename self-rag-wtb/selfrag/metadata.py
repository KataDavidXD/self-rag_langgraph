"""Neutral inter-stage metadata keys shared by Self-RAG adapters."""

from __future__ import annotations

from typing import Any

METADATA_SELFRAG_PRED = "_selfrag_pred"


def component_trace_entry(*, stage: str, component: Any) -> dict[str, str]:
    """Describe the concrete implementation that executed one RAG slot."""

    component_type = type(component)
    return {
        "stage": stage,
        "component": f"{component_type.__module__}.{component_type.__qualname__}",
    }


def append_component_trace(
    state: dict[str, Any],
    *,
    stage: str,
    component: Any,
) -> list[dict[str, str]]:
    """Append a stable component provenance record without mutating state."""

    entry = component_trace_entry(stage=stage, component=component)
    return [*state.get("component_trace", []), entry]


__all__ = [
    "METADATA_SELFRAG_PRED",
    "append_component_trace",
    "component_trace_entry",
]
