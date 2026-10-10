from __future__ import annotations

from agentic_rag.retrieval.hybrid import (
    retrieve_hybrid,
)
from agentic_rag.schemas.session import (
    SessionState,
)
from agentic_rag.stages import (
    HYBRID_RETRIEVAL,
    RERANKING,
)


def retrieve_session_candidates(
    session: SessionState,
) -> SessionState:
    """
    Uruchamia pełny hybrid retrieval dla QueryPlan
    znajdującego się w SessionState.

    Zapisuje:
    - wynik retrieval do SessionState,
    - statystyki do metadata,
    - pełną strukturę kandydatów do JSONL,
    - czytelną listę pozycji RRF do logu tekstowego.
    """

    # =========================================================================
    # VALIDATION
    # =========================================================================

    if session.query_plan is None:
        raise RuntimeError(
            "Brak QueryPlan w SessionState."
        )

    # =========================================================================
    # START
    # =========================================================================

    session.current_stage = (
        HYBRID_RETRIEVAL
    )

    session.log(
        "Uruchamiam hybrid retrieval."
    )

    # =========================================================================
    # HYBRID RETRIEVAL
    # =========================================================================

    result = retrieve_hybrid(
        session.query_plan
    )

    session.retrieval_candidates = (
        result.candidates
    )

    stats = result.stats

    # =========================================================================
    # METADATA
    # =========================================================================

    session.metadata[
        "retrieval_stats"
    ] = stats.model_dump()

    # =========================================================================
    # STRUCTURED LOG
    # =========================================================================

    session.log_event(
        "hybrid_retrieval",
        {
            "stats": stats,
            "candidates": (
                result.candidates
            ),
        },
    )

    # =========================================================================
    # SUMMARY LOG
    # =========================================================================

    session.log(
        "Hybrid retrieval zakończony: "
        f"dense={stats.dense_documents_after_aggregation}, "
        f"bm25={stats.bm25_documents_after_aggregation}, "
        f"overlap={stats.overlap_documents}, "
        f"union={stats.union_documents}, "
        f"final={stats.final_candidate_count}."
    )

    # =========================================================================
    # FULL RRF RANKING LOG
    # =========================================================================

    for candidate in result.candidates:
        session.log(
            "RRF "
            f"#{candidate.rrf_rank}: "
            f"document={candidate.source_document_id}, "
            f"information_id={candidate.source_information_id}, "
            f"score={candidate.rrf_score:.8f}, "
            f"dense_rank={candidate.dense_rank}, "
            f"dense_score={candidate.dense_score}, "
            f"bm25_rank={candidate.bm25_rank}, "
            f"bm25_score={candidate.bm25_score}, "
            f"sources={candidate.retrieval_sources}"
        )

    # =========================================================================
    # NEXT STAGE
    # =========================================================================

    session.current_stage = (
        RERANKING
    )

    return session