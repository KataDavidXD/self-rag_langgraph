"""Lazy exports for the original Self-RAG graph nodes.

Importing a submodule first executes this package initializer.  Keeping these
exports lazy therefore matters: graph construction that does not execute the
model-backed nodes must not require Torch, NumPy, or vLLM at import time.
"""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "build_aggregate_node": (".aggregate_node", "build_aggregate_node"),
    "build_assemble_node": (".assemble_node", "build_assemble_node"),
    "build_chunk_node": (".chunk_node", "build_chunk_node"),
    "build_embedding_node": (".embedding_node", "build_embedding_node"),
    "build_init_beam_node": (".init_beam_node", "build_init_beam_node"),
    "build_prompt_node": (".prompt_node", "build_prompt_node"),
    "build_retrieval_node": (".retrieval_node", "build_retrieval_node"),
}


def __getattr__(name: str):
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc

    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value

__all__ = list(_EXPORTS)
