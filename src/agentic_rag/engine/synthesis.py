from __future__ import annotations

import re

from agentic_rag.engine.llm import (
    call_llm,
)
from agentic_rag.prompts.synthesis import (
    build_synthesis_messages,
)
from agentic_rag.schemas.agent_types import (
    DocumentMatch,
    RAGAnswer,
)
from agentic_rag.schemas.retrieval import (
    VerificationResult,
)
from agentic_rag.schemas.session import (
    SessionState,
)
from agentic_rag.stages import (
    FINISHED,
    SYNTHESIS,
)


# =============================================================================
# PUBLIC STAGE
# =============================================================================


def synthesize_session_answer(
    session: SessionState,
) -> SessionState:
    """
    Finalny etap pipeline.

    1. Bierze wyłącznie VerificationResult
       z evidence.accepted=True.

    2. Buduje DocumentMatch[].

    3. Jeśli nie ma żadnego zaakceptowanego dokumentu:
       zwraca kontrolowaną odpowiedź bez wywołania LLM.

    4. W przeciwnym razie generuje RAGAnswer.

    5. Waliduje wynik syntezy.

    6. Kończy sesję.
    """

    session.current_stage = SYNTHESIS

    # =========================================================================
    # ACCEPTED VERIFICATION RESULTS
    # =========================================================================

    accepted_results = [
        result
        for result
        in session.verification_results
        if result.evidence.accepted
    ]

    session.metadata[
        "synthesis_accepted_documents"
    ] = len(
        accepted_results
    )

    # =========================================================================
    # BUILD DOCUMENT MATCHES
    # =========================================================================

    matched_documents = [
        build_document_match(
            result
        )
        for result
        in accepted_results
    ]

    session.matched_documents = (
        matched_documents
    )

    # =========================================================================
    # FAIL CLOSED
    # =========================================================================

    if not matched_documents:

        answer = (
            build_no_evidence_answer()
        )

        session.final_answer = answer

        session.log(
            "Synteza zakończona bez wywołania LLM: "
            "brak zaakceptowanych dokumentów."
        )

        session.log_event(
            "final_answer_no_evidence",
            {
                "answer": answer,
                "verification_results": (
                    session.verification_results
                ),
            },
        )

        _finish_session(
            session
        )

        return session

    # =========================================================================
    # SYNTHESIS LLM
    # =========================================================================

    session.log(
        "Syntetyzuję odpowiedź z "
        f"{len(matched_documents)} "
        "zaakceptowanych dokumentów."
    )

    has_direct_evidence = any(
        (
            document.evidence_strength == "direct"
            and document.direct_answer_supported
        )
        for document in matched_documents
    )

    evidence_mode = (
        "exact_direct"
        if has_direct_evidence
        else "partial_only"
    )

    session.metadata[
        "synthesis_evidence_mode"
    ] = evidence_mode

    session.log(
        "Tryb dowodowy syntezy: "
        f"{evidence_mode}."
    )

    # =========================================================================
    # PARTIAL-ONLY FAIL CLOSED
    # =========================================================================
    #
    # Jeżeli żaden zaakceptowany dokument nie wspiera
    # bezpośrednio pełnego pytania, nie prosimy LLM
    # o stworzenie wspólnego wniosku.
    #
    # Zapobiega to składaniu brakujących przesłanek
    # z różnych dokumentów albo rozszerzaniu ustalenia
    # z innego stanu faktycznego.
    # =========================================================================

    if evidence_mode == "partial_only":

        answer = build_partial_evidence_answer(
            matched_documents
        )

        session.final_answer = answer

        session.metadata[
            "final_confidence"
        ] = answer.confidence

        session.metadata[
            "final_document_count"
        ] = len(
            matched_documents
        )

        session.log_event(
            "final_answer_partial_only",
            {
                "answer": answer,
                "matched_documents": (
                    matched_documents
                ),
            },
        )

        session.log(
            "Synteza zakończona deterministycznie: "
            "evidence_mode=partial_only, "
            f"documents={len(matched_documents)}, "
            f"legal_basis={len(answer.legal_basis)}."
        )

        _finish_session(
            session
        )

        return session

    messages = build_synthesis_messages(
        user_query=session.user_query,
        matched_documents=matched_documents,
        evidence_mode=evidence_mode,
    )

    answer = call_llm(
        messages,
        RAGAnswer,
    )

    # =========================================================================
    # DETERMINISTIC POST-VALIDATION
    # =========================================================================

    answer = validate_synthesis_answer(
        answer,
        matched_documents=matched_documents,
    )

    # Partial evidence nie może skutkować HIGH confidence
    # dla pełnego pytania użytkownika.
    if (
        evidence_mode == "partial_only"
        and answer.confidence == "high"
    ):
        answer.confidence = "medium"

    # =========================================================================
    # SESSION RESULT
    # =========================================================================

    session.final_answer = answer

    session.metadata[
        "final_confidence"
    ] = answer.confidence

    session.metadata[
        "final_document_count"
    ] = len(
        matched_documents
    )

    session.log_event(
        "final_answer",
        {
            "answer": answer,
            "matched_documents": (
                matched_documents
            ),
        },
    )

    session.log(
        "Synteza zakończona: "
        f"confidence={answer.confidence}, "
        f"documents={len(matched_documents)}, "
        f"legal_basis={len(answer.legal_basis)}."
    )

    _finish_session(
        session
    )

    return session


# =============================================================================
# DOCUMENT MATCH
# =============================================================================


def build_document_match(
    result: VerificationResult,
) -> DocumentMatch:
    """
    Tworzy finalny DocumentMatch z:

    - RerankedDocument,
    - SourceDocument,
    - EvidenceCheck.

    Funkcja może być wywołana wyłącznie
    dla zaakceptowanego VerificationResult.

    keywords są kopiowane bezpośrednio z:
        SourceDocument.keywords_flat

    Nie wykonujemy już:
    - dopasowania synthetic keywords,
    - dopasowania source keywords,
    - generowania dodatkowych keywords przez LLM.
    """

    evidence = result.evidence
    candidate = result.candidate
    document = result.document

    if not evidence.accepted:
        raise ValueError(
            "Nie można zbudować DocumentMatch "
            "dla odrzuconego dokumentu."
        )

    return DocumentMatch(
        doc_id=(
            document.source_document_id
        ),
        id_informacji=(
            document.source_information_id
        ),
        sygnatura=(
            document.sygnatura
        ),
        data_wydania=(
            document.issue_date
        ),
        ustawa=(
            document.ustawa
        ),

        # =====================================================================
        # RETRIEVAL METADATA
        # =====================================================================

        reranker_rank=(
            candidate.reranker_rank
        ),
        reranker_score=(
            candidate.reranker_score
        ),
        rrf_rank=(
            candidate.rrf_rank
        ),

        # Źródłowe słowa kluczowe dokumentu.
        # Nie są generowane przez LLM.
        keywords=_unique_strings(
            document.keywords_flat
        ),

        provisions=_unique_strings(
            evidence.relevant_provisions
        ),

        # =====================================================================
        # VERIFIER
        # =====================================================================

        relevance_score=(
            evidence.relevance_score
        ),
        relevance_reason=(
            evidence.relevance_reason
        ),
        evidence_strength=(
            evidence.evidence_strength
        ),
        answer_type=(
            evidence.answer_type
        ),
        direct_answer_supported=(
            evidence.direct_answer_supported
        ),
        direct_finding=(
            evidence.direct_finding
        ),
        evidence_excerpt=(
            evidence.evidence_excerpt
        ),
        conditions_or_scope=list(
            evidence.conditions_or_scope
        ),
        unsupported_inferences=list(
            evidence.unsupported_inferences
        ),
    )


# =============================================================================
# PARTIAL EVIDENCE
# =============================================================================


def build_partial_evidence_answer(
    matched_documents: list[DocumentMatch],
) -> RAGAnswer:
    """
    Deterministyczna odpowiedź dla sytuacji,
    w której mamy wyłącznie częściowe dowody.

    Nie tworzymy wspólnej konkluzji prawnej.
    Każdy dokument pozostaje w swoim własnym
    zakresie faktycznym i prawnym.
    """

    direct_answer = (
        "Z zaakceptowanych interpretacji nie wynika "
        "bezpośrednie rozstrzygnięcie dokładnie takiego "
        "wariantu, jaki opisano w pytaniu. "
        "Znalezione dokumenty dostarczają jedynie "
        "częściowego wsparcia i nie powinny być łączone "
        "w celu stworzenia brakującego rozstrzygnięcia. "
        "Poniżej przedstawiono wyłącznie ustalenia "
        "wynikające z poszczególnych interpretacji "
        "w granicach ich własnych stanów faktycznych."
    )

    key_points: list[str] = []

    caveats: list[str] = [
        (
            "Brak dokumentu bezpośrednio wspierającego "
            "pełną kombinację faktów oznacza, że system "
            "nie przesądza odpowiedzi twierdzącej ani "
            "przeczącej dla dokładnego wariantu użytkownika."
        ),
        (
            "Nie należy przenosić skutków podatkowych "
            "między różnymi stanami faktycznymi przez analogię."
        ),
    ]

    provisions: list[str] = []

    seen_provisions: set[str] = set()

    for index, document in enumerate(
        matched_documents,
        start=1,
    ):

        finding = (
            document.direct_finding.strip()
            if document.direct_finding
            else (
                "Dokument dostarcza częściowego "
                "wsparcia, ale nie zawiera pełnego "
                "rozstrzygnięcia pytania."
            )
        )

        point = (
            f"[Dok. {index}] {finding}"
        )

        if document.conditions_or_scope:

            scope = "; ".join(
                value.strip()
                for value
                in document.conditions_or_scope
                if isinstance(value, str)
                and value.strip()
            )

            if scope:
                point += (
                    " Zakres i warunki: "
                    + scope
                )

        key_points.append(
            point
        )

        for inference in (
            document.unsupported_inferences
        ):
            if (
                isinstance(inference, str)
                and inference.strip()
            ):
                caveats.append(
                    f"[Dok. {index}] "
                    f"{inference.strip()}"
                )

        for provision in document.provisions:

            if not isinstance(
                provision,
                str,
            ):
                continue

            normalized = provision.strip()

            if (
                not normalized
                or normalized
                in seen_provisions
            ):
                continue

            seen_provisions.add(
                normalized
            )

            provisions.append(
                normalized
            )

    if not key_points:
        key_points = [
            (
                "Brak wystarczającego bezpośredniego "
                "wsparcia dla pełnego wariantu pytania."
            )
        ]

    return RAGAnswer(
        direct_answer=direct_answer,
        key_points=key_points[:8],
        legal_basis=provisions,
        confidence="low",
        caveats=caveats,
        contradictions=[],
    )


# =============================================================================
# NO EVIDENCE
# =============================================================================


def build_no_evidence_answer() -> RAGAnswer:
    """
    Deterministyczny wynik w przypadku, gdy verifier
    nie zaakceptował żadnej interpretacji.

    Brak dokumentów NIE jest traktowany jako
    odpowiedź przecząca na pytanie prawne.
    """

    return RAGAnswer(
        direct_answer=(
            "Na podstawie znalezionych i zweryfikowanych "
            "interpretacji nie można wystarczająco pewnie "
            "odpowiedzieć na to pytanie."
        ),
        key_points=[
            (
                "Żaden z dokumentów ocenionych przez verifier "
                "nie zapewnił wystarczającego wsparcia "
                "dla odpowiedzi."
            ),
        ],
        legal_basis=[],
        confidence="low",
        caveats=[
            (
                "Brak zaakceptowanego dokumentu oznacza brak "
                "wystarczającego wsparcia w aktualnym wyniku "
                "wyszukiwania, a nie przesądzenie odpowiedzi "
                "prawnej w sposób twierdzący lub przeczący."
            ),
        ],
        contradictions=[],
    )


# =============================================================================
# OUTPUT VALIDATION
# =============================================================================


def validate_synthesis_answer(
    answer: RAGAnswer,
    *,
    matched_documents: list[DocumentMatch],
) -> RAGAnswer:
    """
    Deterministyczna walidacja wyniku syntezy.

    LLM nie może:

    - odwoływać się do nieistniejących [Dok. N],
    - dodawać podstaw prawnych niewystępujących
      w zaakceptowanych dokumentach.
    """

    document_count = len(
        matched_documents
    )

    # =========================================================================
    # DOCUMENT REFERENCES
    # =========================================================================

    _validate_document_references(
        answer,
        document_count=document_count,
    )

    # =========================================================================
    # ALLOWED LEGAL BASIS
    # =========================================================================

    allowed_by_key: dict[str, str] = {}

    for document in matched_documents:
        for provision in document.provisions:

            if not isinstance(
                provision,
                str,
            ):
                continue

            original = provision.strip()

            if not original:
                continue

            key = _normalize_legal_basis(
                original
            )

            allowed_by_key.setdefault(
                key,
                original,
            )

    # =========================================================================
    # PROVISIONS ACTUALLY USED IN FINAL ANSWER
    # =========================================================================

    answer_text = "\n".join(
        [
            answer.direct_answer,
            *answer.key_points,
            *answer.caveats,
            *answer.contradictions,
        ]
    )

    used_keys = set(
        _extract_legal_basis_keys(
            answer_text
        )
    )

    # -------------------------------------------------------------------------
    # legal_basis nie jest już zależne od tego,
    # jak LLM sformatował osobną listę.
    #
    # Podstawa prawna musi jednocześnie:
    # - pochodzić z verifier-approved provisions,
    # - być jawnie użyta w finalnej odpowiedzi.
    # -------------------------------------------------------------------------

    answer.legal_basis = [
        original
        for key, original
        in allowed_by_key.items()
        if key in used_keys
    ]

    return answer


def _validate_document_references(
    answer: RAGAnswer,
    *,
    document_count: int,
) -> None:
    """
    Sprawdza, czy LLM nie odwołał się np.
    do [Dok. 7], gdy przekazaliśmy tylko 3 dokumenty.
    """

    texts = [
        answer.direct_answer,
        *answer.key_points,
        *answer.caveats,
        *answer.contradictions,
    ]

    for text in texts:

        if not isinstance(
            text,
            str,
        ):
            continue

        references = re.findall(
            r"\[Dok\.\s*(\d+)\]",
            text,
        )

        for reference in references:

            number = int(
                reference
            )

            if (
                number < 1
                or number > document_count
            ):
                raise RuntimeError(
                    "Synteza odwołała się do "
                    "nieistniejącego dokumentu: "
                    f"[Dok. {number}]."
                )


# =============================================================================
# LEGAL BASIS HELPERS
# =============================================================================


_LEGAL_BASIS_RE = re.compile(
    r"\bart\.\s*\d+[a-z]?"
    r"(?:\s*[-–]\s*\d+[a-z]?)?"
    r"(?:\s+§\s*\d+[a-z]?)?"
    r"(?:\s+ust\.\s*\d+[a-z]?)?"
    r"(?:\s+pkt\s*\d+[a-z]?)?"
    r"(?:\s+lit\.\s*[a-z])?",
    re.IGNORECASE,
)


def _normalize_legal_basis(
    value: str,
) -> str:
    value = value.strip().casefold()

    value = re.sub(
        r"\s+",
        " ",
        value,
    )

    value = re.sub(
        r"\s*([–-])\s*",
        r"\1",
        value,
    )

    return value


def _extract_legal_basis_keys(
    text: str,
) -> list[str]:
    result: list[str] = []

    seen: set[str] = set()

    for match in _LEGAL_BASIS_RE.finditer(
        text
    ):
        key = _normalize_legal_basis(
            match.group(0)
        )

        if key in seen:
            continue

        seen.add(
            key
        )

        result.append(
            key
        )

    return result


# =============================================================================
# KEYWORD HELPERS
# =============================================================================


def _unique_strings(
    values: list[str],
) -> list[str]:
    """
    Normalizuje i deduplikuje listę stringów,
    zachowując kolejność pierwszego wystąpienia.

    Funkcja nie generuje ani nie interpretuje keywords.
    Jedynie porządkuje wartości pochodzące ze źródła.
    """

    result: list[str] = []

    seen: set[str] = set()

    for value in values:

        if not isinstance(
            value,
            str,
        ):
            continue

        normalized = (
            value.strip()
        )

        if not normalized:
            continue

        if normalized in seen:
            continue

        seen.add(
            normalized
        )

        result.append(
            normalized
        )

    return result


# =============================================================================
# FINISH
# =============================================================================


def _finish_session(
    session: SessionState,
) -> None:
    """
    Oznacza sesję jako zakończoną.
    """

    session.finished = True

    session.awaiting_clarification = False

    session.current_stage = FINISHED