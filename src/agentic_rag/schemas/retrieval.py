from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# =============================================================================
# QUERY PLAN
# =============================================================================


class SubQuestion(BaseModel):
    """
    Jedno atomowe pytanie wyszukiwawcze.
    """

    id: str = Field(
        ...,
        description="Stabilny identyfikator, np. q1, q2.",
    )

    text: str = Field(
        ...,
        min_length=3,
        description="Wierne pytanie atomowe używane przez BM25.",
    )

    retrieval_query: str = Field(
        default="",
        description=(
            "Wariant pytania używany do generowania embeddingu "
            "dla dense retrieval."
        ),
    )

    ustawa_filters: list[str] = Field(
        default_factory=list,
        description="Hard filter Ustawa.",
    )

    # synthetic_filters: list[str] = Field(
    #     default_factory=list,
    #     description="Hard filter synthetic_keywords.",
    # )

    # synthetic_hints: list[str] = Field(
    #     default_factory=list,
    #     description=(
    #         "Miękkie wskazówki tematyczne. "
    #         "Nie są hard filtrem."
    #     ),
    # )

    # source_keyword_hints: list[str] = Field(
    #     default_factory=list,
    #     description=(
    #         "Miękkie wskazówki source_keywords. "
    #         "Nie są hard filtrem."
    #     ),
    # )


class QueryPlan(BaseModel):
    """
    Pełny plan retrieval dla pytania użytkownika.
    """

    original_query: str

    ustawa_filters: list[str] = Field(
        default_factory=list,
    )

    # synthetic_filters: list[str] = Field(
    #     default_factory=list,
    # )

    # synthetic_hints: list[str] = Field(
    #     default_factory=list,
    # )

    # source_keyword_hints: list[str] = Field(
    #     default_factory=list,
    # )

    subquestions: list[SubQuestion] = Field(
        default_factory=list,
    )


# =============================================================================
# DENSE: QUESTION HIT
# =============================================================================


class DenseQuestionHit(BaseModel):
    """
    Pojedynczy question_vector zwrócony przez $vectorSearch.
    """

    question_vector_id: str

    source_document_id: str

    source_information_id: int | str | None = None

    question_index: int | None = None

    question_text: str

    vector_score: float

    filter_ustawa: list[str] = Field(
        default_factory=list,
    )

    # filter_synthetic_keywords: list[str] = Field(
    #     default_factory=list,
    # )

    # filter_source_keywords: list[str] = Field(
    #     default_factory=list,
    # )
    filter_keywords: list[str] = Field(
        default_factory=list,
    )

    subquestion_id: str


# =============================================================================
# DENSE: DOCUMENT HIT
# =============================================================================


class DenseDocumentHit(BaseModel):
    """
    Wynik dense po zgrupowaniu question_vectors
    do source_document_id.
    """

    source_document_id: str

    source_information_id: int | str | None = None

    dense_rank: int

    dense_score: float

    dense_question_rank: int

    dense_hit_count: int

    best_question_index: int | None = None

    best_question_text: str | None = None

    matched_questions: list[str] = Field(
        default_factory=list,
    )

    filter_ustawa: list[str] = Field(
        default_factory=list,
    )

    # filter_synthetic_keywords: list[str] = Field(
    #     default_factory=list,
    # )

    # filter_source_keywords: list[str] = Field(
    #     default_factory=list,
    # )
    filter_keywords: list[str] = Field(
        default_factory=list,
    )

    subquestion_ids: list[str] = Field(
        default_factory=list,
    )


# =============================================================================
# BM25: CHUNK HIT
# =============================================================================


class BM25ChunkHit(BaseModel):
    """
    Pojedynczy chunk Uzasadnienia zwrócony przez Atlas Search.
    """

    chunk_id: str

    source_document_id: str

    source_information_id: int | str | None = None

    chunk_index: int

    chunk_text: str

    bm25_score: float

    token_count: int | None = None

    provisions: list[str] = Field(
        default_factory=list,
    )

    filter_ustawa: list[str] = Field(
        default_factory=list,
    )

    # filter_synthetic_keywords: list[str] = Field(
    #     default_factory=list,
    # )

    # filter_source_keywords: list[str] = Field(
    #     default_factory=list,
    # )
    filter_keywords: list[str] = Field(
        default_factory=list,
    )

    subquestion_id: str


# =============================================================================
# BM25: DOCUMENT HIT
# =============================================================================


class BM25DocumentHit(BaseModel):
    """
    Wynik BM25 po zgrupowaniu chunków
    do source_document_id.
    """

    source_document_id: str

    source_information_id: int | str | None = None

    bm25_rank: int

    bm25_score: float

    bm25_chunk_rank: int

    bm25_hit_count: int

    best_chunk_index: int | None = None

    best_chunk_text: str | None = None

    best_chunk_token_count: int | None = None

    matched_chunk_indexes: list[int] = Field(
        default_factory=list,
    )

    provisions: list[str] = Field(
        default_factory=list,
    )

    filter_ustawa: list[str] = Field(
        default_factory=list,
    )

    # filter_synthetic_keywords: list[str] = Field(
    #     default_factory=list,
    # )

    # filter_source_keywords: list[str] = Field(
    #     default_factory=list,
    # )

    filter_keywords: list[str] = Field(
        default_factory=list,
    )


    subquestion_ids: list[str] = Field(
        default_factory=list,
    )


# =============================================================================
# RRF
# =============================================================================


class DocumentCandidate(BaseModel):
    """
    Dokument po połączeniu wyników dense + BM25.

    Ten model jest wejściem do rerankera.
    """

    source_document_id: str

    source_information_id: int | str | None = None

    retrieval_sources: list[
        Literal["dense", "bm25"]
    ] = Field(
        default_factory=list,
    )

    # -------------------------------------------------------------------------
    # RRF
    # -------------------------------------------------------------------------

    rrf_rank: int

    rrf_score: float

    # -------------------------------------------------------------------------
    # DENSE
    # -------------------------------------------------------------------------

    dense_rank: int | None = None

    dense_score: float | None = None

    dense_question_rank: int | None = None

    dense_hit_count: int = 0

    best_question_index: int | None = None

    best_question_text: str | None = None

    # -------------------------------------------------------------------------
    # BM25
    # -------------------------------------------------------------------------

    bm25_rank: int | None = None

    bm25_score: float | None = None

    bm25_chunk_rank: int | None = None

    bm25_hit_count: int = 0

    best_chunk_index: int | None = None

    best_chunk_text: str | None = None

    best_chunk_token_count: int | None = None

    provisions: list[str] = Field(
        default_factory=list,
    )

    # -------------------------------------------------------------------------
    # FILTER / METADATA
    # -------------------------------------------------------------------------

    filter_ustawa: list[str] = Field(
        default_factory=list,
    )

    # filter_synthetic_keywords: list[str] = Field(
    #     default_factory=list,
    # )

    # filter_source_keywords: list[str] = Field(
    #     default_factory=list,
    # )

    filter_keywords: list[str] = Field(
        default_factory=list,
    )
    subquestion_ids: list[str] = Field(
        default_factory=list,
    )


# =============================================================================
# RERANKER
# =============================================================================

class RerankedDocument(DocumentCandidate):
    """
    DocumentCandidate przekazywany z etapu
    post-RRF selection do evidence verification.

    Pola reranker_rank i reranker_score pozostają
    tymczasowo dla zgodności istniejącego pipeline.
    Lokalny reranker nie jest używany.
    """

    reranker_rank: int
    reranker_score: float

# =============================================================================
# SOURCE DOCUMENT
# =============================================================================


class SourceDocument(BaseModel):
    source_document_id: str

    source_information_id: int | str | None = None

    sygnatura: str | None = None

    issue_date: str | None = None

    ustawa: list[str] = Field(
        default_factory=list,
    )

    pytanie: str | None = None

    uzasadnienie: str

    ocena: str | None = None

    keywords_flat: list[str] = Field(
        default_factory=list,
    )
class EvidenceAssessment(BaseModel):
    """
    Czysta ocena semantyczna zwracana przez LLM.

    Celowo nie zawiera:
    - source_document_id,
    - source_information_id,
    - accepted.

    Te pola ustala deterministycznie aplikacja.
    """

    subject_match: bool

    subject_match_reason: str

    legal_issue_match: bool

    answer_type: Literal[
        "yes",
        "no",
        "conditional",
        "not_answered",
    ]

    is_relevant: bool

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

    direct_answer_supported: bool

    direct_finding: str

    conditions_or_scope: list[str] = Field(
        default_factory=list,
    )

    unsupported_inferences: list[str] = Field(
        default_factory=list,
    )

    relevant_provisions: list[str] = Field(
        default_factory=list,
        description=(
            "Wyłącznie przepisy z listy dozwolonej, które "
            "bezpośrednio wspierają direct_finding."
        ),
    )

    evidence_excerpt: str = Field(
        default="",
        description=(
            "Krótki dosłowny fragment Uzasadnienia "
            "bezpośrednio wspierający direct_finding."
        ),
    )


# =============================================================================
# EVIDENCE
# =============================================================================


class EvidenceCheck(BaseModel):
    """
    Końcowa, zwalidowana ocena jednego dokumentu.
    """

    source_document_id: str

    source_information_id: int | str | None = None

    subject_match: bool

    subject_match_reason: str

    legal_issue_match: bool

    answer_type: Literal[
        "yes",
        "no",
        "conditional",
        "not_answered",
    ]

    is_relevant: bool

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

    direct_answer_supported: bool

    direct_finding: str

    conditions_or_scope: list[str] = Field(
        default_factory=list,
    )

    unsupported_inferences: list[str] = Field(
        default_factory=list,
    )

    relevant_provisions: list[str] = Field(
        default_factory=list,
    )

    accepted: bool = False

    evidence_excerpt: str = ""


class VerificationResult(BaseModel):
    """
    Łączy:
    - ranking retrieval/rerankera,
    - pełny dokument,
    - ocenę verifiera.

    To będzie bezpośrednie wejście do kolejnego
    etapu przygotowującego syntezę.
    """

    candidate: RerankedDocument

    document: SourceDocument

    evidence: EvidenceCheck

# =============================================================================
# HYBRID RETRIEVAL RESULT
# =============================================================================


class HybridRetrievalStats(BaseModel):
    """
    Telemetria pełnego przebiegu hybrid retrieval.
    """

    subquestion_count: int

    dense_runs: int
    bm25_runs: int

    dense_documents_total: int
    bm25_documents_total: int

    dense_documents_after_aggregation: int
    bm25_documents_after_aggregation: int

    overlap_documents: int
    union_documents: int

    final_candidate_count: int


class HybridRetrievalResult(BaseModel):
    """
    Wynik pełnego hybrid retrieval.

    candidates:
        dokumenty po końcowym RRF dense + BM25.

    stats:
        statystyki przebiegu retrieval.
    """

    candidates: list[DocumentCandidate] = Field(
        default_factory=list,
    )

    stats: HybridRetrievalStats