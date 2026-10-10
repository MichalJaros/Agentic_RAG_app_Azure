from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

from time import perf_counter

from agentic_rag.config import (
    VERIFIER_CANDIDATE_LIMIT,
    VERIFIER_MAX_WORKERS,
)
from agentic_rag.engine.mongo import (
    fetch_source_documents,
)
from agentic_rag.retrieval.verifier import (
    verify_document,
)
from agentic_rag.schemas.retrieval import (
    VerificationResult,
)
from agentic_rag.schemas.session import (
    SessionState,
)
from agentic_rag.stages import (
    EVIDENCE_VERIFICATION,
    SYNTHESIS,
)


def verify_session_documents(
    session: SessionState,
) -> SessionState:
    """
    Produkcyjny etap evidence verification.

    Pipeline:

        RerankedDocument[]
                ↓
        fetch_source_documents()
                ↓
        pełne SourceDocument[]
                ↓
        top VERIFIER_CANDIDATE_LIMIT
                ↓
        verify_document()
                ↓
        EvidenceCheck[]
                ↓
        VerificationResult[]
                ↓
        SYNTHESIS

    Logowanie:

    - pełne dokumenty pobrane z MongoDB -> JSONL,
    - lista dokumentów wejściowych do verifiera -> .log,
    - pełny EvidenceCheck każdego dokumentu -> JSONL,
    - wynik accepted/rejected -> .log,
    - czas każdego wywołania verifiera -> metadata/log,
    - podsumowanie całego etapu.
    """

    # =========================================================================
    # START
    # =========================================================================

    session.current_stage = (
        EVIDENCE_VERIFICATION
    )

    stage_started = perf_counter()

    reranked = (
        session.reranked_documents
    )

    # =========================================================================
    # NO DOCUMENTS
    # =========================================================================

    if not reranked:
        session.source_documents = []
        session.evidence_checks = []
        session.verification_results = []

        session.metadata[
            "full_documents_requested"
        ] = 0

        session.metadata[
            "full_documents_found"
        ] = 0

        session.metadata[
            "verifier_input_count"
        ] = 0

        session.metadata[
            "verifier_completed_count"
        ] = 0

        session.metadata[
            "verifier_accepted_count"
        ] = 0

        session.metadata[
            "verifier_rejected_count"
        ] = 0

        session.log(
            "Brak dokumentów do weryfikacji."
        )

        session.log_event(
            "verification_skipped",
            {
                "reason": (
                    "Brak dokumentów po rerankerze."
                ),
                "reranked_documents": [],
            },
        )

        session.current_stage = (
            SYNTHESIS
        )

        return session

    # =========================================================================
    # FETCH FULL DOCUMENTS
    # =========================================================================

    source_ids = [
        candidate.source_document_id
        for candidate in reranked
    ]

    session.log(
        "Pobieram pełne dokumenty dla "
        f"{len(source_ids)} wyników rerankera."
    )

    fetch_started = perf_counter()

    source_documents = (
        fetch_source_documents(
            source_ids
        )
    )

    fetch_elapsed = (
        perf_counter()
        - fetch_started
    )

    session.source_documents = (
        source_documents
    )

    documents_by_id = {
        document.source_document_id: document
        for document in source_documents
    }

    # =========================================================================
    # FETCH METADATA
    # =========================================================================

    session.metadata[
        "full_documents_requested"
    ] = len(
        source_ids
    )

    session.metadata[
        "full_documents_found"
    ] = len(
        source_documents
    )

    session.metadata[
        "full_documents_fetch_seconds"
    ] = round(
        fetch_elapsed,
        4,
    )

    # =========================================================================
    # FULL SOURCE DOCUMENT LOG
    # =========================================================================

    # Ten event zawiera pełne SourceDocument,
    # w tym pełne pole Uzasadnienie.
    #
    # Dokumenty zapisujemy raz.
    # Nie powielamy później pełnego Uzasadnienia
    # w każdym evencie verifiera.

    session.log_event(
        "source_documents_fetched",
        {
            "requested_ids": source_ids,
            "requested_count": len(
                source_ids
            ),
            "found_count": len(
                source_documents
            ),
            "fetch_seconds": (
                fetch_elapsed
            ),
            "documents": (
                source_documents
            ),
        },
    )

    session.log(
        "Pobrano pełne dokumenty: "
        f"requested={len(source_ids)}, "
        f"found={len(source_documents)}, "
        f"time={fetch_elapsed:.3f}s."
    )

    # =========================================================================
    # MISSING DOCUMENTS
    # =========================================================================

    missing_source_ids = [
        source_id
        for source_id in source_ids
        if source_id not in documents_by_id
    ]

    if missing_source_ids:
        session.metadata[
            "full_documents_missing"
        ] = missing_source_ids

        session.log_event(
            "source_documents_missing",
            {
                "count": len(
                    missing_source_ids
                ),
                "source_document_ids": (
                    missing_source_ids
                ),
            },
        )

        for source_id in (
            missing_source_ids
        ):
            session.log(
                "BRAK DOKUMENTU MONGODB: "
                f"document={source_id}"
            )

    # =========================================================================
    # VERIFIER INPUT
    # =========================================================================

    verifier_candidates = reranked[
        :VERIFIER_CANDIDATE_LIMIT
    ]

    session.metadata[
        "verifier_input_count"
    ] = len(
        verifier_candidates
    )

    session.log(
        "Do verifiera przekazuję "
        f"{len(verifier_candidates)} dokumentów "
        f"z {len(reranked)} wyników rerankera."
    )

    # -------------------------------------------------------------------------
    # Strukturalny log kolejności wejścia do verifiera.
    # -------------------------------------------------------------------------

    session.log_event(
        "verifier_input",
        {
            "candidate_limit": (
                VERIFIER_CANDIDATE_LIMIT
            ),
            "input_count": len(
                verifier_candidates
            ),
            "candidates": (
                verifier_candidates
            ),
        },
    )

    # -------------------------------------------------------------------------
    # Czytelna lista pozycji wejściowych.
    # -------------------------------------------------------------------------

    for candidate in verifier_candidates:
        document = documents_by_id.get(
            candidate.source_document_id
        )

        sygnatura = (
            document.sygnatura
            if document is not None
            else None
        )

        session.log(
            "VERIFY INPUT "
            f"#{candidate.reranker_rank}: "
            f"document={candidate.source_document_id}, "
            f"sygnatura={sygnatura}, "
            f"information_id={candidate.source_information_id}, "
            f"reranker_score={candidate.reranker_score:.6f}, "
            f"rrf_rank={candidate.rrf_rank}"
        )

    # =========================================================================
    # PARALLEL VERIFICATION
    # =========================================================================

    evidence_checks = []

    verification_results = []

    verification_times: list[
        dict[str, object]
    ] = []

    # -------------------------------------------------------------------------
    # Przygotowanie zadań.
    #
    # Wątki NIE modyfikują SessionState.
    # Każdy worker wyłącznie:
    # - wywołuje verify_document(),
    # - mierzy czas,
    # - zwraca wynik do głównego wątku.
    # -------------------------------------------------------------------------

    work_items = []

    for candidate in verifier_candidates:

        document = documents_by_id.get(
            candidate.source_document_id
        )

        # ---------------------------------------------------------------------
        # DOCUMENT MISSING
        # ---------------------------------------------------------------------

        if document is None:

            session.log(
                "VERIFIER POMINIĘTY: "
                f"reranker_rank={candidate.reranker_rank}, "
                f"document={candidate.source_document_id}, "
                "powód=brak dokumentu w MongoDB."
            )

            session.log_event(
                "verifier_document_skipped",
                {
                    "reranker_rank": (
                        candidate.reranker_rank
                    ),
                    "source_document_id": (
                        candidate.source_document_id
                    ),
                    "reason": (
                        "document_not_found"
                    ),
                },
            )

            continue

        session.log(
            "Verifier START: "
            f"reranker_rank={candidate.reranker_rank}, "
            f"sygnatura={document.sygnatura}, "
            f"document={candidate.source_document_id}, "
            f"uzasadnienie_chars="
            f"{len(document.uzasadnienie)}"
        )

        work_items.append(
            (
                candidate,
                document,
            )
        )

    worker_count = (
        min(
            VERIFIER_MAX_WORKERS,
            len(work_items),
        )
        if work_items
        else 0
    )

    session.metadata[
        "verifier_worker_count"
    ] = worker_count

    session.log(
        "Verifier równoległy: "
        f"tasks={len(work_items)}, "
        f"workers={worker_count}."
    )

    # -------------------------------------------------------------------------
    # Funkcja wykonywana w workerze.
    # -------------------------------------------------------------------------

    def _verify_one(
        candidate,
        document,
    ):
        started = perf_counter()

        check = verify_document(
            user_query=session.user_query,
            document=document,
            allowed_provisions=(
                candidate.provisions
            ),
        )

        elapsed = (
            perf_counter()
            - started
        )

        return (
            check,
            elapsed,
        )

    # -------------------------------------------------------------------------
    # Wyniki zapisujemy chwilowo według reranker_rank.
    #
    # Future kończą się w dowolnej kolejności, ale dalszy pipeline
    # otrzyma dokładnie kolejność wejściową rerankera.
    # -------------------------------------------------------------------------

    completed_by_rank = {}

    if work_items:

        with ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix=(
                "evidence-verifier"
            ),
        ) as executor:

            future_to_item = {
                executor.submit(
                    _verify_one,
                    candidate,
                    document,
                ): (
                    candidate,
                    document,
                )
                for candidate, document
                in work_items
            }

            try:

                for future in as_completed(
                    future_to_item
                ):

                    candidate, document = (
                        future_to_item[
                            future
                        ]
                    )

                    try:
                        check, verifier_elapsed = (
                            future.result()
                        )

                    except Exception as exc:

                        for pending in (
                            future_to_item
                        ):
                            pending.cancel()

                        session.log(
                            "VERIFIER ERROR: "
                            f"reranker_rank="
                            f"{candidate.reranker_rank}, "
                            f"document="
                            f"{candidate.source_document_id}, "
                            f"error="
                            f"{type(exc).__name__}: {exc}"
                        )

                        raise

                    completed_by_rank[
                        candidate.reranker_rank
                    ] = (
                        document,
                        check,
                        verifier_elapsed,
                    )

            except Exception:
                raise

    # -------------------------------------------------------------------------
    # Deterministyczne składanie wyników w kolejności reranker_rank.
    # -------------------------------------------------------------------------

    for candidate in verifier_candidates:

        completed = completed_by_rank.get(
            candidate.reranker_rank
        )

        if completed is None:
            continue

        (
            document,
            check,
            verifier_elapsed,
        ) = completed

        # ---------------------------------------------------------------------
        # RESULT OBJECTS
        # ---------------------------------------------------------------------

        evidence_checks.append(
            check
        )

        verification_result = (
            VerificationResult(
                candidate=candidate,
                document=document,
                evidence=check,
            )
        )

        verification_results.append(
            verification_result
        )

        # ---------------------------------------------------------------------
        # TIMING
        # ---------------------------------------------------------------------

        verification_times.append(
            {
                "reranker_rank": (
                    candidate.reranker_rank
                ),
                "source_document_id": (
                    candidate.source_document_id
                ),
                "sygnatura": (
                    document.sygnatura
                ),
                "seconds": round(
                    verifier_elapsed,
                    4,
                ),
            }
        )

        # =====================================================================
        # STRUCTURED VERIFIER LOG
        # =====================================================================

        session.log_event(
            "verifier_result",
            {
                "reranker_rank": (
                    candidate.reranker_rank
                ),
                "rrf_rank": (
                    candidate.rrf_rank
                ),
                "source_document_id": (
                    candidate.source_document_id
                ),
                "source_information_id": (
                    document.source_information_id
                ),
                "sygnatura": (
                    document.sygnatura
                ),
                "verifier_seconds": (
                    verifier_elapsed
                ),
                "evidence": check,
            },
        )

        # =====================================================================
        # HUMAN-READABLE VERIFIER LOG
        # =====================================================================

        status = (
            "ACCEPTED"
            if check.accepted
            else "REJECTED"
        )

        session.log(
            "VERIFY "
            f"#{candidate.reranker_rank} "
            f"{status}: "
            f"sygnatura={document.sygnatura}, "
            f"document={candidate.source_document_id}, "
            f"score={check.relevance_score:.3f}, "
            f"subject_match={check.subject_match}, "
            f"legal_issue_match="
            f"{check.legal_issue_match}, "
            f"strength={check.evidence_strength}, "
            f"direct="
            f"{check.direct_answer_supported}, "
            f"answer_type={check.answer_type}, "
            f"time={verifier_elapsed:.3f}s"
        )

        session.log(
            "VERIFY DETAIL "
            f"#{candidate.reranker_rank}: "
            f"subject_reason="
            f"{check.subject_match_reason}; "
            f"relevance_reason="
            f"{check.relevance_reason}; "
            f"direct_finding="
            f"{check.direct_finding}"
        )

        if check.evidence_excerpt:
            session.log(
                "VERIFY EVIDENCE "
                f"#{candidate.reranker_rank}: "
                f"{check.evidence_excerpt}"
            )

        if check.relevant_provisions:
            session.log(
                "VERIFY PROVISIONS "
                f"#{candidate.reranker_rank}: "
                f"{check.relevant_provisions}"
            )

        if check.conditions_or_scope:
            session.log(
                "VERIFY CONDITIONS "
                f"#{candidate.reranker_rank}: "
                f"{check.conditions_or_scope}"
            )

        if check.unsupported_inferences:
            session.log(
                "VERIFY UNSUPPORTED "
                f"#{candidate.reranker_rank}: "
                f"{check.unsupported_inferences}"
            )

    # =========================================================================
    # SESSION RESULTS
    # =========================================================================

    session.evidence_checks = (
        evidence_checks
    )

    session.verification_results = (
        verification_results
    )

    # =========================================================================
    # COUNTS
    # =========================================================================

    accepted_count = sum(
        1
        for check in evidence_checks
        if check.accepted
    )

    rejected_count = (
        len(evidence_checks)
        - accepted_count
    )

    session.metadata[
        "verifier_completed_count"
    ] = len(
        evidence_checks
    )

    session.metadata[
        "verifier_accepted_count"
    ] = accepted_count

    session.metadata[
        "verifier_rejected_count"
    ] = rejected_count

    session.metadata[
        "verifier_document_times"
    ] = verification_times

    # =========================================================================
    # ACCEPTED / REJECTED POSITIONS
    # =========================================================================

    accepted_documents = [
        {
            "reranker_rank": (
                result.candidate.reranker_rank
            ),
            "source_document_id": (
                result.document.source_document_id
            ),
            "sygnatura": (
                result.document.sygnatura
            ),
            "relevance_score": (
                result.evidence.relevance_score
            ),
            "answer_type": (
                result.evidence.answer_type
            ),
        }
        for result in verification_results
        if result.evidence.accepted
    ]

    rejected_documents = [
        {
            "reranker_rank": (
                result.candidate.reranker_rank
            ),
            "source_document_id": (
                result.document.source_document_id
            ),
            "sygnatura": (
                result.document.sygnatura
            ),
            "relevance_score": (
                result.evidence.relevance_score
            ),
            "evidence_strength": (
                result.evidence.evidence_strength
            ),
            "answer_type": (
                result.evidence.answer_type
            ),
        }
        for result in verification_results
        if not result.evidence.accepted
    ]

    # =========================================================================
    # TOTAL TIME
    # =========================================================================

    stage_elapsed = (
        perf_counter()
        - stage_started
    )

    session.metadata[
        "verification_stage_seconds"
    ] = round(
        stage_elapsed,
        4,
    )

    # =========================================================================
    # STRUCTURED SUMMARY
    # =========================================================================

    session.log_event(
        "verification_summary",
        {
            "reranked_count": len(
                reranked
            ),
            "input_count": len(
                verifier_candidates
            ),
            "completed_count": len(
                evidence_checks
            ),
            "accepted_count": (
                accepted_count
            ),
            "rejected_count": (
                rejected_count
            ),
            "accepted_documents": (
                accepted_documents
            ),
            "rejected_documents": (
                rejected_documents
            ),
            "document_times": (
                verification_times
            ),
            "stage_seconds": (
                stage_elapsed
            ),
        },
    )

    # =========================================================================
    # HUMAN-READABLE SUMMARY
    # =========================================================================

    session.log(
        "Verifier zakończony: "
        f"input={len(verifier_candidates)}, "
        f"checked={len(evidence_checks)}, "
        f"accepted={accepted_count}, "
        f"rejected={rejected_count}, "
        f"time={stage_elapsed:.3f}s."
    )

    # -------------------------------------------------------------------------
    # Finalna lista zaakceptowanych dokumentów
    # -------------------------------------------------------------------------

    for result in verification_results:
        if not result.evidence.accepted:
            continue

        session.log(
            "VERIFIER FINAL ACCEPTED "
            f"reranker_rank={result.candidate.reranker_rank}, "
            f"sygnatura={result.document.sygnatura}, "
            f"score={result.evidence.relevance_score:.3f}, "
            f"answer_type={result.evidence.answer_type}"
        )

    # =========================================================================
    # NEXT STAGE
    # =========================================================================

    session.current_stage = (
        SYNTHESIS
    )

    return session