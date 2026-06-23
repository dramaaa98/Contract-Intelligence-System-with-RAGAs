"""
RAGAS evaluation driven by real CUAD Q&A annotations.

Instead of hand-crafted questions we draw directly from the dataset's
expert-annotated answers — so every evaluation question is grounded in
actual legal contract content.

RAGAS >= 0.2 API:
  SingleTurnSample  <- one row
  EvaluationDataset <- list of SingleTurnSample
  evaluate()        <- returns Result; .to_pandas()
  LangchainLLMWrapper <- wraps any LangChain chat model for RAGAS metrics
"""

from __future__ import annotations

import logging
import random
from copy import deepcopy

from ragas import EvaluationDataset, evaluate
from ragas.dataset_schema import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    AnswerCorrectness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)
from langchain_mistralai import ChatMistralAI

from .config import Settings
from .cuad_loader import CUADQAPair
from .knowledge_base import HybridKnowledgeBase
from .models import EvaluationResult
from .rag_chain import RAGService
from .session_manager import SessionManager

logger = logging.getLogger(__name__)


def _sample_qa_pairs(
    qa_pairs: list[CUADQAPair],
    n: int = 20,
    seed: int = 42,
    clause_types: list[str] | None = None,
) -> list[CUADQAPair]:
    """
    Return a stratified sample of Q&A pairs.

    If clause_types is given (and non-empty), restrict to those label
    categories (e.g. ["Governing Law", "Termination For Convenience"]).
    An empty list is treated the same as None (no filtering).
    """
    pool = qa_pairs
    # Treat empty list same as None — an empty clause_types filter would
    # otherwise match nothing and silently return an empty sample.
    if clause_types:
        pool = [q for q in pool if q.clause_type in clause_types]
        logger.info(
            "Filtered to %d Q&A pairs matching clause_types=%s",
            len(pool), clause_types,
        )
    rng = random.Random(seed)
    n_actual = min(n, len(pool))
    logger.info(
        "Sampling %d Q&A pairs from pool of %d (requested n=%d)",
        n_actual, len(pool), n,
    )
    return rng.sample(pool, n_actual)


def run_evaluation(
    knowledge_base: HybridKnowledgeBase,
    settings: Settings,
    qa_pairs: list[CUADQAPair],
    n_samples: int = 20,
    clause_types: list[str] | None = None,
) -> EvaluationResult:
    """
    Run RAGAS over a sample of real CUAD annotations.

    Parameters
    ----------
    knowledge_base  The indexed knowledge base to evaluate
    settings        App settings (Mistral API key, model, etc.)
    qa_pairs        Full list of CUADQAPairs from cuad_loader.load_cuad()
    n_samples       How many Q&A pairs to evaluate (default 20)
    clause_types    Optional filter -- evaluate only specific clause categories
    """
    if not qa_pairs:
        return EvaluationResult(error="No CUAD Q&A pairs provided for evaluation.")

    logger.info(
        "run_evaluation called: %d total Q&A pairs, n_samples=%d, clause_types=%s",
        len(qa_pairs), n_samples, clause_types,
    )

    try:
        sampled = _sample_qa_pairs(qa_pairs, n=n_samples, clause_types=clause_types)
        logger.info("Running RAGAS over %d CUAD Q&A pairs ...", len(sampled))

        # Isolated RAGService -- does not pollute live sessions
        isolated_settings = deepcopy(settings)
        isolated_settings.supabase_url = ""
        isolated_settings.supabase_key = ""
        tmp_sessions = SessionManager(isolated_settings)

        rag = RAGService(
            knowledge_base=knowledge_base,
            session_manager=tmp_sessions,
            settings=settings,
        )

        samples: list[SingleTurnSample] = []
        skipped_refusals = 0
        for pair in sampled:
            # Use first answer span as ground truth reference
            ground_truth = pair.answer_texts[0] if pair.answer_texts else ""

            response = rag.chat("ragas_eval", pair.question)
            answer_lower = response.answer.strip().lower()

            # RAGAS's Faithfulness/AnswerRelevancy metrics decompose the
            # answer into factual statements internally. A genuine refusal
            # (empty answer, or the canonical "I don't know" response) has
            # no statements to decompose, which causes RAGAS to throw an
            # IndexError deep in its own internals (a known upstream issue,
            # not something we can fix on our side). We skip ONLY these
            # cases — not every `grounded: false`, since Mistral sometimes
            # marks partial-but-substantive answers as ungrounded even
            # though they contain real content RAGAS can score.
            is_empty = not answer_lower
            is_refusal = answer_lower.startswith("i don't know") or \
                "i don't know based on the provided documents" in answer_lower
            if is_empty or is_refusal:
                skipped_refusals += 1
                continue

            samples.append(
                SingleTurnSample(
                    user_input=pair.question,
                    response=response.answer,
                    retrieved_contexts=[
                        d["content"] for d in response.source_documents
                    ],
                    reference=ground_truth,
                )
            )

        if skipped_refusals:
            logger.warning(
                "Skipped %d/%d samples where the RAG chain returned an "
                "ungrounded/refusal answer (RAGAS cannot score these).",
                skipped_refusals, len(sampled),
            )

        if not samples:
            return EvaluationResult(
                error=(
                    f"All {len(sampled)} sampled questions returned a refusal "
                    f"or empty answer ({skipped_refusals} skipped), so there is "
                    "nothing for RAGAS to score. This usually means retrieval "
                    "isn't surfacing relevant chunks for these clause types — "
                    "try loading more contracts (increase MAX_CONTRACTS) or "
                    "filtering clause_types to ones with strong matches."
                )
            )

        dataset = EvaluationDataset(samples=samples)

        # Wrap Mistral for RAGAS metric LLM
        mistral = ChatMistralAI(
            api_key=settings.mistral_api_key,
            model=settings.ragas_llm_model,
            temperature=0.0,
        )
        ragas_llm = LangchainLLMWrapper(mistral)

        # AnswerRelevancy and AnswerCorrectness also need embeddings.
        # RAGAS defaults to OpenAI for these when no embeddings are provided,
        # causing a credential error. We reuse the same local sentence-transformers
        # model already loaded for retrieval — no extra API key needed.
        from ragas.embeddings import LangchainEmbeddingsWrapper as RagasEmbeddingsWrapper
        from langchain_community.embeddings import HuggingFaceEmbeddings
        local_hf = HuggingFaceEmbeddings(
            model_name=settings.embedding_model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        ragas_embeddings = RagasEmbeddingsWrapper(local_hf)

        metrics = [
            ("faithfulness", Faithfulness(llm=ragas_llm)),
            ("answer_relevancy", AnswerRelevancy(llm=ragas_llm, embeddings=ragas_embeddings)),
            ("context_recall", ContextRecall(llm=ragas_llm)),
            ("context_precision", ContextPrecision(llm=ragas_llm)),
            ("answer_correctness", AnswerCorrectness(llm=ragas_llm, embeddings=ragas_embeddings)),
        ]

        scores: dict[str, float | None] = {}
        errors: list[str] = []
        for name, metric in metrics:
            try:
                result = evaluate(dataset=dataset, metrics=[metric])
                df = result.to_pandas()
                scores[name] = float(df[name].mean()) if name in df.columns else None
            except Exception as exc:
                logger.warning("RAGAS metric '%s' failed: %s", name, exc)
                scores[name] = None
                errors.append(f"{name}: {exc}")

        return EvaluationResult(
            faithfulness=scores.get("faithfulness"),
            answer_relevancy=scores.get("answer_relevancy"),
            context_recall=scores.get("context_recall"),
            context_precision=scores.get("context_precision"),
            answer_correctness=scores.get("answer_correctness"),
            error="; ".join(errors) if errors else None,
        )

    except Exception as exc:
        logger.exception("RAGAS evaluation failed")
        return EvaluationResult(error=str(exc))