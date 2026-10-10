from __future__ import annotations

from agentic_rag.config import (
    POST_RRF_LIMIT,
)
from agentic_rag.schemas.retrieval import (
    RerankedDocument,
)
from agentic_rag.schemas.session import (
    SessionState,
)
from agentic_rag.stages import (
    EVIDENCE_VERIFICATION,
    RERANKING,
)


def rerank_session_candidates(
    session: SessionState,
) -> SessionState:
    """
    Etap kompatybilności pomiędzy RRF a verifierem.

    Nie uruchamia żadnego lokalnego rerankera.

    Zachowuje kolejność RRF i przekazuje top N
    dokumentów do evidence verification.
    """

    session.current_stage = RERANKING

    candidates = session.retrieval_candidates

    if not candidates:
        session.reranked_documents = []

        session.metadata[
            "post_rrf_input_count"
        ] = 0

        session.metadata[
            "post_rrf_output_count"
        ] = 0

        session.log(
            "Brak kandydatów po RRF."
        )

        session.current_stage = (
            EVIDENCE_VERIFICATION
        )

        return session

    selected_candidates = candidates[
        :POST_RRF_LIMIT
    ]

    selected: list[
        RerankedDocument
    ] = []

    for rank, candidate in enumerate(
        selected_candidates,
        start=1,
    ):
        selected.append(
            RerankedDocument(
                **candidate.model_dump(),

                # Pola pozostają chwilowo dla zgodności
                # z verifierem i synthesis.
                #
                # Nie pochodzą już z modelu rerankingowego.
                reranker_rank=rank,
                reranker_score=float(
                    candidate.rrf_score
                ),
            )
        )

    session.reranked_documents = selected

    session.metadata[
        "post_rrf_input_count"
    ] = len(candidates)

    session.metadata[
        "post_rrf_output_count"
    ] = len(selected)

    session.log_event(
        "post_rrf_results",
        {
            "input_count": len(candidates),
            "output_count": len(selected),
            "documents": selected,
        },
    )

    session.log(
        "Selekcja po RRF zakończona: "
        f"{len(selected)} dokumentów "
        "przekazanych do verifiera."
    )

    for document in selected:
        session.log(
            "POST-RRF "
            f"#{document.reranker_rank}: "
            f"document={document.source_document_id}, "
            f"information_id={document.source_information_id}, "
            f"rrf_rank={document.rrf_rank}, "
            f"rrf_score={document.rrf_score:.8f}, "
            f"dense_rank={document.dense_rank}, "
            f"bm25_rank={document.bm25_rank}, "
            f"sources={document.retrieval_sources}"
        )

    session.current_stage = (
        EVIDENCE_VERIFICATION
    )

    return session
