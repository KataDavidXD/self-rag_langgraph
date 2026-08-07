"""Original Self-RAG retrieval node.

Fetch top-k passages from a VectorStore or reuse pre-retrieved evidence.  Heavy
Contriever dependencies are imported only when real query encoding executes,
so constructing the graph does not require the model environment.
"""


def build_retrieval_node(
    config,
    doc_store,
    vector_store,
    retriever_tokenizer=None,
    retriever_model=None,
):
    """Build the original Self-RAG retrieval node."""

    def _encode_query(text):
        import torch

        inputs = retriever_tokenizer(
            [text],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        device = next(retriever_model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            outputs = retriever_model(**inputs)
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        embedding = (outputs.last_hidden_state * mask).sum(1) / mask.sum(1)
        return embedding.cpu().numpy()[0]

    def retrieval_node(state):
        ndocs = state.get("ndocs", config.ndocs)
        pre_evidences = state.get("evidences")
        if pre_evidences:
            return {"retrieved_passages": pre_evidences[:ndocs]}

        if retriever_model is None or vector_store is None:
            return {"retrieved_passages": []}

        query_vector = _encode_query(state["question"])
        results = vector_store.search(query_vector, top_k=ndocs)
        passages = []
        for chunk_id, score in results:
            document = doc_store.get(chunk_id)
            if document:
                passages.append(
                    {
                        "title": document["title"],
                        "text": document["text"],
                        "retrieval_score": score,
                    }
                )
        return {"retrieved_passages": passages}

    return retrieval_node
