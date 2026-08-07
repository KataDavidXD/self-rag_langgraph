"""Original Self-RAG evidence and no-retrieval generation nodes.

The scoring formula is restored from the pre-modular implementation.  Heavy
NumPy/vLLM imports stay inside node execution, allowing graph construction in
the orchestration environment without pretending that model inference ran.
"""

from typing import Any


def build_evidence_generation_node(
    model,
    rel_tokens: dict[str, int],
    grd_tokens: dict[str, int] | None,
    ut_tokens: dict[str, int] | None,
    config,
):
    """Build evidence-conditioned generation with Self-RAG scoring."""

    def evidence_generation_node(state):
        import numpy as np
        from vllm import SamplingParams

        prompt = state["prompt"]
        passages = state.get("retrieved_passages") or state.get("evidences") or []
        if not passages:
            return {"evidence_results": {}, "do_retrieve": False}

        ndocs = state.get("ndocs", config.ndocs)
        passages = passages[:ndocs]
        augmented = [
            prompt + "[Retrieval]<paragraph>{0}\n{1}</paragraph>".format(
                passage.get("title", ""), passage.get("text", "")
            )
            for passage in passages
        ]
        sampling = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=state.get("max_new_tokens", config.max_new_tokens),
            logprobs=5000,
        )
        predictions = model.generate(augmented, sampling)

        w_rel = state.get("w_rel", config.w_rel)
        w_sup = state.get("w_sup", config.w_sup)
        w_use = state.get("w_use", config.w_use)
        use_seq = state.get("use_seqscore", config.use_seqscore)

        results: dict[str, dict[str, Any]] = {}
        for passage_index, prediction in enumerate(predictions):
            output = prediction.outputs[0]
            token_ids = output.token_ids
            logprobs = output.logprobs
            sequence_score = output.cumulative_logprob / max(len(token_ids), 1)

            relevance_probabilities = {
                token: float(np.exp(float(logprobs[0].get(token_id, -100))))
                for token, token_id in rel_tokens.items()
            }
            relevance_sum = float(np.sum(list(relevance_probabilities.values()))) or 1.0
            relevance_score = relevance_probabilities["[Relevant]"] / relevance_sum

            grounding_probabilities: dict[str, float] = {}
            if grd_tokens is not None:
                grounding_ids = set(grd_tokens.values())
                grounding_index = next(
                    (index for index, token_id in enumerate(token_ids) if token_id in grounding_ids),
                    None,
                )
                if grounding_index is not None:
                    grounding_probabilities = {
                        token: float(
                            np.exp(float(logprobs[grounding_index].get(token_id, -100)))
                        )
                        for token, token_id in grd_tokens.items()
                    }
            if len(grounding_probabilities) == 3:
                grounding_sum = float(np.sum(list(grounding_probabilities.values()))) or 1.0
                grounding_score = (
                    grounding_probabilities["[Fully supported]"] / grounding_sum
                    + 0.5
                    * grounding_probabilities["[Partially supported]"]
                    / grounding_sum
                )
            else:
                grounding_score = 0.0

            utility_probabilities: dict[str, float] = {}
            if ut_tokens is not None:
                utility_ids = set(ut_tokens.values())
                utility_index = next(
                    (index for index, token_id in enumerate(token_ids) if token_id in utility_ids),
                    None,
                )
                if utility_index is not None:
                    utility_probabilities = {
                        token: float(
                            np.exp(float(logprobs[utility_index].get(token_id, -100)))
                        )
                        for token, token_id in ut_tokens.items()
                    }
            if len(utility_probabilities) == 5:
                utility_sum = float(np.sum(list(utility_probabilities.values()))) or 1.0
                scales = [-1, -0.5, 0, 0.5, 1]
                utility_score = float(
                    np.sum(
                        [
                            scales[index]
                            * utility_probabilities[f"[Utility:{index + 1}]"]
                            / utility_sum
                            for index in range(5)
                        ]
                    )
                )
            else:
                utility_score = 0.0

            final_score = (
                (float(np.exp(sequence_score)) if use_seq else 0.0)
                + w_rel * relevance_score
                + w_sup * grounding_score
                + w_use * utility_score
            )
            results[f"retrieval_{passage_index}"] = {
                "pred": output.text,
                "score": float(final_score),
                "ctx": passages[passage_index],
            }
        return {"evidence_results": results}

    return evidence_generation_node


def build_no_retrieval_generation_node(model, config):
    """Build the original generation path without retrieved evidence."""

    def no_retrieval_generation_node(state):
        from vllm import SamplingParams

        sampling = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=state.get("max_new_tokens", config.max_new_tokens),
        )
        predictions = model.generate([state["prompt"] + "[No Retrieval]"], sampling)
        return {
            "no_retrieval_pred": predictions[0].outputs[0].text,
            "evidence_results": state.get("evidence_results", {}),
        }

    return no_retrieval_generation_node
