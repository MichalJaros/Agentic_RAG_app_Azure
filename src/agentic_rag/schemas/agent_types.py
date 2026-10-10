from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# =============================================================================
# DOCUMENT MATCH
# =============================================================================


class DocumentMatch(BaseModel):
    """
    Dokument zaakceptowany przez verifier jako bezpośrednio
    wspierający odpowiedź użytkownika.

    Jest to kontrakt pomiędzy:
    - evidence verification,
    - synthesis,
    - UI.
    """

    doc_id: str = Field(
        ...,
        description="MongoDB _id dokumentu jako string.",
    )

    id_informacji: int | str | None = Field(
        default=None,
        description="Pole 'ID informacji'.",
    )

    data_wydania: str | None = Field(
        default=None,
        description="Pole 'Data wydania'.",
    )

    ustawa: list[str] = Field(
        default_factory=list,
    )

    sygnatura: str | None = Field(
    default=None,
    description="Sygnatura interpretacji.",
    )

    evidence_excerpt: str = Field(
    default="",
    description=(
        "Zweryfikowany dosłowny fragment Uzasadnienia "
        "wspierający odpowiedź."
    ),
    )

    # =========================================================================
    # RETRIEVAL METADATA
    # =========================================================================

    reranker_rank: int | None = None

    reranker_score: float | None = None

    rrf_rank: int | None = None

    # matched_synthetic_keywords: list[str] = Field(
    #     default_factory=list,
    # )

    keywords: list[str] = Field(default_factory=list)

    # matched_source_keywords: list[str] = Field(
    #     default_factory=list,
    # )

    provisions: list[str] = Field(
        default_factory=list,
        description=(
            "Przepisy zidentyfikowane w najlepszym "
            "fragmencie retrieval."
        ),
    )

    # =========================================================================
    # VERIFIER
    # =========================================================================

    relevance_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
    )

    relevance_reason: str

    evidence_strength: Literal[
        "direct",
        "partial",
        "weak",
        "none",
    ]

    answer_type: Literal[
        "yes",
        "no",
        "conditional",
        "not_answered",
    ]

    direct_answer_supported: bool

    direct_finding: str

    conditions_or_scope: list[str] = Field(
        default_factory=list,
    )

    unsupported_inferences: list[str] = Field(
        default_factory=list,
    )


# =============================================================================
# FINAL ANSWER
# =============================================================================


class RAGAnswer(BaseModel):
    """
    Końcowa odpowiedź Agentic RAG.

    Odpowiedź musi być oparta wyłącznie
    na zaakceptowanych DocumentMatch.
    """

    direct_answer: str = Field(
        ...,
        description=(
            "Bezpośrednia odpowiedź na pytanie użytkownika. "
            "Twierdzenia oparte na dokumentach powinny zawierać "
            "odniesienia [Dok. N]."
        ),
    )

    key_points: list[str] = Field(
        ...,
        min_length=1,
        max_length=8,
        description=(
            "Najważniejsze wnioski z odniesieniami [Dok. N]."
        ),
    )

    legal_basis: list[str] = Field(
        default_factory=list,
        description=(
            "Podstawy prawne występujące w dokumentach."
        ),
    )

    confidence: Literal[
        "high",
        "medium",
        "low",
    ]

    caveats: list[str] = Field(
        default_factory=list,
        description=(
            "Warunki, ograniczenia i zakres odpowiedzi."
        ),
    )

    contradictions: list[str] = Field(
        default_factory=list,
        description=(
            "Istotne sprzeczności pomiędzy dokumentami."
        ),
    )