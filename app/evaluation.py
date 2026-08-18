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
import threading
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
from ragas.run_config import RunConfig

from .config import Settings
from .cuad_loader import CUADQAPair
from .knowledge_base import HybridKnowledgeBase
from .models import EvaluationResult
from .rag_chain import RAGService, RateLimitedChatMistralAI
from .session_manager import SessionManager

logger = logging.getLogger(__name__)

# A dispatch-rate limiter (see rag_chain.py's MISTRAL_RATE_LIMITER) only
# controls how often NEW requests get started -- it says nothing about
# how many requests are simultaneously in flight awaiting a response.
# With max_workers=4 and individual Mistral responses sometimes taking
# 10-30+ seconds under load, multiple requests can genuinely overlap on
# the wire even while dispatch is correctly paced. Confirmed via a real
# run where the sequential sampling loop (one call at a time, wait for
# full completion) had almost no 429s, while this same evaluate() phase
# at max_workers=4 saw near-total failure across every metric -- pointing
# at the account's real limit being concurrency-based (max in-flight
# requests), not purely a steady-state dispatch rate. Dropped to 1 to
# fully serialize and remove any possibility of overlap; raise only after
# confirming a run completes cleanly at this setting first.
_RAGAS_RUN_CONFIG = RunConfig(
    max_workers=1,
    max_retries=6,
    max_wait=60,
    timeout=300,
    log_tenacity=True,
)

# Guards against overlapping run_evaluation() calls. A previous run kept
# executing (RAGAS's own async executor doesn't get cancelled just because
# the HTTP request handler returns) while a second /api/v1/evaluate
# request started a fresh run concurrently -- roughly doubling demand on
# an already rate-limited Mistral key and turning occasional 429s into
# near-total failure. This makes a second concurrent call fail fast with
# a clear error instead of silently competing for the same quota.
_evaluation_lock = threading.Lock()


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


def _run_evaluation_impl(
    knowledge_base: HybridKnowledgeBase,
    settings: Settings,
    qa_pairs: list[CUADQAPair],
    n_samples: int = 20,
    clause_types: list[str] | None = None,
    contract_full_text: dict[str, str] | None = None,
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
            contract_full_text=contract_full_text,
        )

        samples: list[SingleTurnSample] = []
        sample_clause_types: list[str] = []
        sample_answer_sources: list[str] = []
        skipped_refusals = 0
        for i, pair in enumerate(sampled):
            # Use first answer span as ground truth reference
            # Tested joining all answer_texts as the reference (hoping a
            # narrow answer_texts[0] was artificially capping recall).
            # That was backwards: RAGAS's recall metric decomposes the
            # reference into claims and checks how many are covered --
            # joining multiple spans grew the claim count faster than
            # retrieval (still top_k=4) could cover them, dropping recall
            # from 0.131 to 0.097. It did improve answer_correctness
            # (0.363 -> 0.414), since that metric scores similarity to a
            # richer reference rather than per-claim coverage. Reverted to
            # answer_texts[0] since recall is the metric under
            # investigation; revisit this tradeoff if correctness becomes
            # the priority instead.
            ground_truth = pair.answer_texts[0] if pair.answer_texts else ""

            # Each CUAD Q&A pair is an independent, standalone question --
            # not a turn in an ongoing conversation. Previously these all
            # shared session_id="ragas_eval", so from sample #2 onward
            # RAGService.chat() saw non-empty history and fired an extra,
            # unnecessary rewrite-chain call before the real answer call --
            # silently ~doubling Mistral request volume across the eval
            # loop and contributing directly to sustained 429s. A unique
            # per-sample session keeps history empty and skips that call.
            # CUAD questions are scoped to one specific contract
            # ("highlight parts of *this contract*..."), so retrieval
            # should be too -- otherwise this benchmark silently tests
            # cross-portfolio disambiguation across all 510 contracts
            # rather than actual retrieval quality within the right
            # document, which per-sample inspection showed was the real
            # cause of a stuck context_recall score across every prior
            # retrieval-side experiment.
            response = rag.chat(
                f"ragas_eval_{i}", pair.question, contract_title=pair.contract_title
            )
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
            is_refusal = (
                answer_lower.startswith("i don't know")
                or "i don't know based on the provided documents" in answer_lower
                or answer_lower in ("not_found", "not found", "n/a", "none found")
            )
            if is_empty or is_refusal:
                skipped_refusals += 1
                # Log enough to tell apart two very different situations:
                # (a) retrieval genuinely found nothing relevant in the
                # scoped contract (a real gap, expected for some questions)
                # vs (b) retrieval found plausible content but the answer
                # prompt refused anyway (an over-conservative prompt, fixable
                # independent of retrieval). Contract scoping increased the
                # refusal rate substantially (1-2/50 before, up to 18/50
                # after) -- this is the data needed to tell which of the
                # two is actually driving that increase.
                contexts_preview = [
                    d["content"][:150] for d in response.source_documents
                ]
                logger.warning(
                    "Refused/empty answer (skip #%d)\n"
                    "  clause_type: %s\n"
                    "  contract_title: %s\n"
                    "  question: %s\n"
                    "  answer: %r\n"
                    "  retrieved_contexts (truncated): %s",
                    skipped_refusals,
                    pair.clause_type,
                    pair.contract_title,
                    pair.question[:200],
                    response.answer[:200],
                    contexts_preview,
                )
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
            sample_clause_types.append(pair.clause_type)
            first_source_meta = (
                response.source_documents[0]["metadata"]
                if response.source_documents else {}
            )
            sample_answer_sources.append(
                "structured_extraction"
                if first_source_meta.get("source") == "structured_extraction"
                else "rag"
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
        mistral = RateLimitedChatMistralAI(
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
                result = evaluate(
                    dataset=dataset,
                    metrics=[metric],
                    run_config=_RAGAS_RUN_CONFIG,
                )
                df = result.to_pandas()
                scores[name] = float(df[name].mean()) if name in df.columns else None

                # Log the worst-scoring individual samples for context_recall
                # -- this is data RAGAS already computed per-sample before we
                # average it away. After several macro-level retrieval
                # changes (chunk size, breadth, tokenization, embedding
                # model) left the aggregate recall score essentially flat,
                # the aggregate alone isn't diagnostic anymore. Looking at
                # specific low-scoring questions/references/retrieved
                # contexts costs nothing extra and tells us whether this is
                # a genuine retrieval miss, a reference/formatting mismatch,
                # or judge-LLM inconsistency -- which no further parameter
                # sweep can distinguish.
                if name in df.columns:
                    if len(sample_clause_types) == len(df):
                        df = df.copy()
                        df["clause_type"] = sample_clause_types
                        df["answer_source"] = sample_answer_sources
                        breakdown = (
                            df.groupby("clause_type")[name]
                            .agg(["mean", "count"])
                            .sort_values("mean")
                        )
                        logger.warning(
                            "%s by clause_type (worst first):\n%s",
                            name,
                            breakdown.to_string(),
                        )
                        source_breakdown = (
                            df.groupby("answer_source")[name]
                            .agg(["mean", "count"])
                        )
                        logger.warning(
                            "%s by answer_source (structured_extraction vs "
                            "rag) -- tests whether terse structured answers "
                            "score differently than full-sentence RAG "
                            "answers:\n%s",
                            name,
                            source_breakdown.to_string(),
                        )
                    else:
                        logger.warning(
                            "Skipping %s clause-type breakdown: sample count "
                            "mismatch (%d clause_types vs %d scored rows) -- "
                            "check ordering assumptions if this happens.",
                            name, len(sample_clause_types), len(df),
                        )

                if name == "context_recall" and name in df.columns:
                    worst = df.nsmallest(3, name)
                    for _, row in worst.iterrows():
                        contexts_preview = [
                            c[:150] for c in row.get("retrieved_contexts", [])
                        ]
                        logger.warning(
                            "Low context_recall sample (score=%.3f)\n"
                            "  question: %s\n"
                            "  reference: %s\n"
                            "  retrieved_contexts (truncated): %s",
                            row[name],
                            row.get("user_input", "")[:200],
                            row.get("reference", "")[:200],
                            contexts_preview,
                        )
                if name == "faithfulness" and name in df.columns:
                    worst = df.nsmallest(3, name)
                    for _, row in worst.iterrows():
                        contexts_preview = [
                            c[:200] for c in row.get("retrieved_contexts", [])
                        ]
                        logger.warning(
                            "Low faithfulness sample (score=%.3f)\n"
                            "  question: %s\n"
                            "  answer: %s\n"
                            "  retrieved_contexts (truncated): %s",
                            row[name],
                            row.get("user_input", "")[:200],
                            row.get("response", "")[:200],
                            contexts_preview,
                        )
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


def run_evaluation(
    knowledge_base: HybridKnowledgeBase,
    settings: Settings,
    qa_pairs: list[CUADQAPair],
    n_samples: int = 20,
    clause_types: list[str] | None = None,
    contract_full_text: dict[str, str] | None = None,
) -> EvaluationResult:
    """
    Public entry point -- wraps _run_evaluation_impl with a non-blocking
    lock so a second /api/v1/evaluate call while one is already running
    fails fast with a clear message, instead of starting a second full
    RAGAS run that competes with the first for the same rate-limited
    Mistral quota (this previously turned occasional 429s into
    near-total failure across both runs).
    """
    if not _evaluation_lock.acquire(blocking=False):
        return EvaluationResult(
            error=(
                "An evaluation is already running. Wait for it to finish "
                "before starting another -- running two at once competes "
                "for the same Mistral rate limit and causes both to fail."
            )
        )
    try:
        return _run_evaluation_impl(
            knowledge_base=knowledge_base,
            settings=settings,
            qa_pairs=qa_pairs,
            n_samples=n_samples,
            clause_types=clause_types,
            contract_full_text=contract_full_text,
        )
    finally:
        _evaluation_lock.release()