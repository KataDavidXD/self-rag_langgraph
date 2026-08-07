"""State schemas for original and modular Self-RAG LangGraph pipelines."""

from __future__ import annotations

from typing import Any, TypedDict

from ragspace.components import Chunk, GenerationResult, RetrievalResult


class IndexState(TypedDict, total=False):
    """State flowing through the original indexing pipeline."""

    doc_id: str
    title: str
    text: str
    chunks: list[dict[str, Any]]


class QueryState(TypedDict, total=False):
    """State flowing through the original short-form query pipeline."""

    question: str
    gold_answers: list[str]
    evidences: list[dict[str, Any]]

    mode: str
    threshold: float
    w_rel: float
    w_sup: float
    w_use: float
    use_seqscore: bool
    max_new_tokens: int
    closed: bool
    ndocs: int

    prompt: str
    do_retrieve: bool
    retrieval_decision_scores: dict[str, float]
    retrieved_passages: list[dict[str, Any]]
    no_retrieval_pred: str
    evidence_results: dict[str, dict[str, Any]]

    final_pred: str


class LongFormQueryState(TypedDict, total=False):
    """State flowing through the original long-form beam-search pipeline."""

    question: str
    task: str
    docs: list[dict[str, Any]]
    gold_answers: list[str]

    mode: str
    threshold: float
    w_rel: float
    w_sup: float
    w_use: float
    use_seqscore: bool
    max_new_tokens: int
    ndocs: int
    beam_width: int
    max_depth: int
    ignore_cont: bool

    prompt: str
    do_retrieve: bool
    prediction_tree: dict[int, dict[str, Any]]
    levels: dict[int, list[int]]
    current_depth: int
    node_id_counter: int
    terminated: bool
    no_retrieval_pred: str

    final_pred: str
    final_output: str
    output_docs: list[dict[str, Any]]
    intermediate: dict[str, Any]


class SelfRAGModularState(TypedDict, total=False):
    """State for the canonical four-stage modular Self-RAG pipeline."""

    query: str
    query_id: str
    chunks: list[Chunk]
    expanded_queries: list[str]
    retrieval_results: list[RetrievalResult]
    generation_result: GenerationResult
    component_trace: list[dict[str, str]]

    question: str
    evidences: list[dict[str, Any]]
    final_pred: str
    error: str | None
