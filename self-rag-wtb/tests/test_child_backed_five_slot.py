# ruff: noqa: E402 -- the sibling RAGSpace source path is installed below.

from __future__ import annotations

import asyncio
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

SELF_WTB_ROOT = Path(__file__).resolve().parents[1]
OMINIRAG_ROOT = Path(__file__).resolve().parents[3]
for path in (SELF_WTB_ROOT, OMINIRAG_ROOT / "src"):
    value = str(path)
    if value not in sys.path:
        sys.path.insert(0, value)

from selfrag.adapters import (
    SelfRAGChunking,
    SelfRAGGeneration,
    SelfRAGQuery,
    SelfRAGReranking,
    SelfRAGRetrieval,
)
from selfrag.metadata import METADATA_SELFRAG_PRED
from selfrag.modular_pipeline import run_selfrag_five_slot

from ragspace.components import Document


class InMemoryDocStore:
    def __init__(self) -> None:
        self.records: dict[str, dict[str, object]] = {}

    def upsert(self, key: str, **record: object) -> None:
        self.records[key] = dict(record)

    def get(self, key: str):
        return self.records.get(key)


class InMemoryVectorStore:
    def __init__(self, doc_store: InMemoryDocStore) -> None:
        self.doc_store = doc_store
        self.search_calls: list[tuple[list[float], int]] = []

    def search(self, query_vector, top_k: int = 10):
        vector = np.asarray(query_vector, dtype=float).tolist()
        self.search_calls.append((vector, top_k))
        return [
            (chunk_id, 1.0 - index * 0.1)
            for index, chunk_id in enumerate(self.doc_store.records)
        ][:top_k]


class PredictionOutput:
    def __init__(self, text: str) -> None:
        self.text = text
        self.token_ids = [2, 3, 10]
        self.logprobs = [
            {1: -5.0, 2: -0.1},
            {3: -0.1, 4: -5.0, 5: -5.0},
            {6: -5.0, 7: -5.0, 8: -5.0, 9: -5.0, 10: -0.1},
        ]
        self.cumulative_logprob = -0.3


class Prediction:
    def __init__(self, text: str) -> None:
        self.outputs = [PredictionOutput(text)]


class DeterministicSelfRAGModel:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def generate(self, prompts, sampling_params=None):
        del sampling_params
        self.calls.append(list(prompts))
        return [
            Prediction("[Relevant]Paris[Fully supported][Utility:5]")
            for _ in prompts
        ]


class TestChildBackedFiveSlot(unittest.TestCase):
    def test_actual_selfrag_components_execute_all_five_slots_with_provenance(self) -> None:
        doc_store = InMemoryDocStore()
        vector_store = InMemoryVectorStore(doc_store)
        model = DeterministicSelfRAGModel()
        rel_tokens = {"[Irrelevant]": 1, "[Relevant]": 2}
        grd_tokens = {
            "[Fully supported]": 3,
            "[Partially supported]": 4,
            "[No support / Contradictory]": 5,
        }
        ut_tokens = {f"[Utility:{index}]": 5 + index for index in range(1, 6)}

        chunking = SelfRAGChunking(doc_store=doc_store)
        query = SelfRAGQuery()
        retrieval = SelfRAGRetrieval(
            doc_store=doc_store,
            vector_store=vector_store,
            query_encoder=lambda text: np.asarray([len(text), 1.0], dtype=float),
        )
        reranking = SelfRAGReranking(
            model=model,
            rel_tokens=rel_tokens,
            grd_tokens=grd_tokens,
            ut_tokens=ut_tokens,
        )
        generation = SelfRAGGeneration(
            model=model,
            rel_tokens=rel_tokens,
            grd_tokens=grd_tokens,
            ut_tokens=ut_tokens,
        )

        documents = [
            Document("france", "Paris is the capital of France.", {"title": "France"}),
            Document("germany", "Berlin is the capital of Germany.", {"title": "Germany"}),
        ]
        fake_vllm = types.ModuleType("vllm")

        class SamplingParams:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        fake_vllm.SamplingParams = SamplingParams
        with patch.dict(sys.modules, {"vllm": fake_vllm}):
            state = asyncio.run(
                run_selfrag_five_slot(
                    documents=documents,
                    raw_query="What is the capital of France?",
                    chunking=chunking,
                    query=query,
                    retrieval=retrieval,
                    reranking=reranking,
                    generation=generation,
                )
            )

        chunks = state["chunks"]
        self.assertEqual(len(chunks), 2)
        self.assertEqual(set(doc_store.records), {chunk.chunk_id for chunk in chunks})
        self.assertEqual(
            state["component_trace"],
            [
                {
                    "stage": "chunking",
                    "component": "selfrag.adapters.SelfRAGChunking",
                },
                {"stage": "query", "component": "selfrag.adapters.SelfRAGQuery"},
                {
                    "stage": "retrieval",
                    "component": "selfrag.adapters.SelfRAGRetrieval",
                },
                {
                    "stage": "reranking",
                    "component": "selfrag.adapters.SelfRAGReranking",
                },
                {
                    "stage": "generation",
                    "component": "selfrag.adapters.SelfRAGGeneration",
                },
            ],
        )
        self.assertEqual(state["expanded_queries"], ["What is the capital of France?"])
        self.assertEqual(len(vector_store.search_calls), 1)
        self.assertEqual(len(state["retrieval_results"]), 2)
        self.assertTrue(
            all(
                METADATA_SELFRAG_PRED in result.metadata
                for result in state["retrieval_results"]
            )
        )
        self.assertEqual(state["generation_result"].output, "Paris")
        self.assertTrue(state["generation_result"].metadata["from_reranking_cache"])
        self.assertEqual(len(model.calls), 1, "generation must reuse reranking output")
        self.assertEqual(
            [type(component).__module__ for component in (chunking, query, retrieval, reranking, generation)],
            ["selfrag.adapters"] * 5,
        )


if __name__ == "__main__":
    unittest.main()
