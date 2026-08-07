from __future__ import annotations

import contextlib
import importlib
import sys
import types
import unittest
from pathlib import Path

SELF_WTB_ROOT = Path(__file__).resolve().parents[1]
OMINIRAG_ROOT = Path(__file__).resolve().parents[3]
for path in (SELF_WTB_ROOT, OMINIRAG_ROOT / "src"):
    value = str(path)
    if value not in sys.path:
        sys.path.insert(0, value)


@contextlib.contextmanager
def _heavy_import_stubs():
    """Provide import-only GPU modules without manufacturing model output."""

    import langgraph  # noqa: F401 - load before temporarily stubbing numpy

    sentinel = object()
    previous = {
        name: sys.modules.get(name, sentinel)
        for name in ("numpy", "torch", "vllm")
    }

    numpy = types.ModuleType("numpy")
    torch = types.ModuleType("torch")
    vllm = types.ModuleType("vllm")

    class SamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    vllm.SamplingParams = SamplingParams
    sys.modules.update({"numpy": numpy, "torch": torch, "vllm": vllm})
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is sentinel:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


class _Query:
    def process(self, query, context):
        return [query]


class _Retrieval:
    def retrieve(self, queries, top_k=10):
        return []


class _Reranking:
    def rerank(self, query, results, top_k=10):
        return results[:top_k]


class _Generation:
    def generate(self, query, context, instruction=""):
        from ragspace.components import GenerationResult

        return GenerationResult(output="answer")


class _Config:
    ndocs = 2
    max_new_tokens = 8
    w_rel = 1.0
    w_sup = 1.0
    w_use = 0.5
    use_seqscore = False


class TestOriginalAndModularCoexistence(unittest.TestCase):
    def test_all_original_and_modular_state_schemas_exist(self) -> None:
        state = importlib.import_module("selfrag.state")

        for name in (
            "IndexState",
            "QueryState",
            "LongFormQueryState",
            "SelfRAGModularState",
        ):
            self.assertTrue(hasattr(state, name), name)

    def test_original_query_and_index_graphs_build(self) -> None:
        with _heavy_import_stubs():
            graph_query = importlib.import_module("selfrag.graph_query")
            graph_index = importlib.import_module("selfrag.graph_index")

            query_graph = graph_query.build_query_graph(
                object(),
                {"[Retrieval]": 1},
                {"[Relevant]": 2},
                {"[Fully supported]": 3},
                {"[Utility:5]": 4},
                _Config(),
            )
            index_graph = graph_index.build_index_graph(
                object(), object(), object(), object()
            )

        self.assertEqual(
            set(query_graph.nodes),
            {
                "prepare_prompt",
                "retrieval_decision",
                "retrieve",
                "evidence_generation",
                "no_retrieval_generation",
                "aggregate",
            },
        )
        self.assertEqual(set(index_graph.nodes), {"chunk", "embedding"})

    def test_modular_graph_has_compiled_and_uncompiled_builders(self) -> None:
        module = importlib.import_module("selfrag.modular_pipeline")
        kwargs = {
            "query": _Query(),
            "retrieval": _Retrieval(),
            "reranking": _Reranking(),
            "generation": _Generation(),
        }

        state_graph = module.build_selfrag_modular_state_graph(**kwargs)
        compiled = module.build_selfrag_modular_graph(**kwargs)

        self.assertEqual(
            set(state_graph.nodes),
            {"query_processing", "retrieval", "reranking", "generation"},
        )
        self.assertTrue(callable(getattr(compiled, "invoke", None)))


if __name__ == "__main__":
    unittest.main()
