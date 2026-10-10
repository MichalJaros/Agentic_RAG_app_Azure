from __future__ import annotations

from agentic_rag.config import (
    EVIDENCE_EXCERPT_MAX_CHARS,
    PARTIAL_RELEVANCE_SCORE_THRESHOLD,
    RELEVANCE_SCORE_THRESHOLD,
    UZASADNIENIE_CHAR_LIMIT,
)
from agentic_rag.engine.llm import (
    call_llm,
)
from agentic_rag.prompts.verifier import (
    build_verifier_messages,
)
from agentic_rag.schemas.retrieval import (
    EvidenceAssessment,
    EvidenceCheck,
    SourceDocument,
)


def verify_document(
    *,
    user_query: str,
    document: SourceDocument,
    allowed_provisions: list[str],
) -> EvidenceCheck:
    """
    Weryfikuje jeden pełny dokument.

    source_document_id i accepted są ustalane
    przez kod, a nie przez LLM.
    """

    uzasadnienie = (
        document.uzasadnienie
        or ""
    ).strip()

    if not uzasadnienie:
        return EvidenceCheck(
            source_document_id=(
                document.source_document_id
            ),
            source_information_id=(
                document.source_information_id
            ),
            subject_match=False,
            subject_match_reason=(
                "Dokument nie zawiera Uzasadnienia."
            ),
            legal_issue_match=False,
            answer_type="not_answered",
            is_relevant=False,
            relevance_score=0.0,
            relevance_reason=(
                "Brak treści do weryfikacji."
            ),
            evidence_strength="none",
            direct_answer_supported=False,
            direct_finding="",
            conditions_or_scope=[],
            unsupported_inferences=[],
            relevant_provisions=[],
            accepted=False,
        )

    verifier_text = _prepare_uzasadnienie(
        uzasadnienie
    )

    messages = build_verifier_messages(
        user_query=user_query,
        uzasadnienie=verifier_text,
        allowed_provisions=allowed_provisions,
    )

    assessment = call_llm(
        messages,
        EvidenceAssessment,
    )

    assessment_data = (
        assessment.model_dump()
    )

    # Semantyczna spójność pól.
    #
    # direct_answer_supported=True ma sens wyłącznie
    # dla evidence_strength="direct".
    if (
        assessment_data.get(
            "evidence_strength"
        )
        != "direct"
    ):
        assessment_data[
            "direct_answer_supported"
        ] = False

    assessment_data[
        "relevant_provisions"
    ] = _validate_relevant_provisions(
        assessment.relevant_provisions,
        allowed_provisions,
        evidence_texts=[
            assessment.direct_finding,
            *assessment.conditions_or_scope,
        ],
    )

    assessment_data[
        "evidence_excerpt"
    ] = _validate_evidence_excerpt(
        assessment.evidence_excerpt,
        verifier_text,
    )

    check = EvidenceCheck(
        source_document_id=(
            document.source_document_id
        ),
        source_information_id=(
            document.source_information_id
        ),
        **assessment_data,
        accepted=False,
    )

    check.accepted = (
        is_evidence_accepted(
            check
        )
    )

    return check


def is_evidence_accepted(
    check: EvidenceCheck,
) -> bool:
    """
    Dokument może wejść do syntezy jako:

    1. direct:
       bezpośrednio rozstrzyga pytanie;

    2. partial:
       nie rozstrzyga całego pytania wprost,
       ale bezpośrednio wspiera istotną część odpowiedzi.

    weak i none zawsze odrzucamy.
    """

    # =========================================================================
    # COMMON GATE
    # =========================================================================

    if not (
        check.subject_match
        and check.legal_issue_match
        and check.is_relevant
    ):
        return False

    if check.answer_type == "not_answered":
        return False

    # =========================================================================
    # DIRECT EVIDENCE
    # =========================================================================

    if check.evidence_strength == "direct":
        return (
            check.relevance_score
            >= RELEVANCE_SCORE_THRESHOLD
            and check.direct_answer_supported
        )

    # =========================================================================
    # PARTIAL EVIDENCE
    # =========================================================================

    if check.evidence_strength == "partial":
        return (
            check.relevance_score
            >= PARTIAL_RELEVANCE_SCORE_THRESHOLD
        )

    # =========================================================================
    # WEAK / NONE
    # =========================================================================

    return False

def _validate_relevant_provisions(
    selected: list[str],
    allowed: list[str],
    *,
    evidence_texts: list[str],
) -> list[str]:
    """
    Fail closed.

    Przepis:
    1. musi pochodzić z metadata retrieval,
    2. musi zostać wybrany przez verifier,
    3. musi być jawnie użyty w direct_finding
       albo conditions_or_scope.

    Dzięki temu przypadkowy przepis obecny gdzieś
    w długim Uzasadnieniu nie przechodzi do syntezy.
    """

    allowed_by_key: dict[str, str] = {}

    for value in allowed:
        if not isinstance(
            value,
            str,
        ):
            continue

        original = value.strip()

        if not original:
            continue

        key = _normalize_provision_text(
            original
        )

        allowed_by_key[
            key
        ] = original

    evidence_text = _normalize_provision_text(
        " ".join(
            value
            for value in evidence_texts
            if isinstance(value, str)
        )
    )

    result: list[str] = []

    seen: set[str] = set()

    for value in selected:
        if not isinstance(
            value,
            str,
        ):
            continue

        key = _normalize_provision_text(
            value
        )

        original = allowed_by_key.get(
            key
        )

        if original is None:
            continue

        if key not in evidence_text:
            continue

        if original in seen:
            continue

        seen.add(
            original
        )

        result.append(
            original
        )

    return result


def _normalize_provision_text(
    value: str,
) -> str:
    """
    Minimalna normalizacja służąca wyłącznie
    do deterministycznego porównania przepisów.
    """

    return " ".join(
        value
        .casefold()
        .replace("–", "-")
        .split()
    )


def _prepare_uzasadnienie(
    uzasadnienie: str,
) -> str:
    """
    MongoDB przechowuje pełny dokument.

    Limit dotyczy wyłącznie pojedynczego wejścia
    do modelu verifiera.
    """

    if (
        len(uzasadnienie)
        <= UZASADNIENIE_CHAR_LIMIT
    ):
        return uzasadnienie

    return uzasadnienie[
        :UZASADNIENIE_CHAR_LIMIT
    ]

def _validate_evidence_excerpt(
    excerpt: str,
    source_text: str,
) -> str:
    """
    Cytat może trafić do użytkownika tylko wtedy,
    gdy rzeczywiście występuje dosłownie
    w Uzasadnieniu.

    LLM nie może wygenerować fikcyjnego cytatu.
    """

    excerpt = (
        excerpt
        or ""
    ).strip()

    if not excerpt:
        return ""

    if (
        len(excerpt)
        > EVIDENCE_EXCERPT_MAX_CHARS
    ):
        return ""

    if excerpt not in source_text:
        return ""

    return excerpt