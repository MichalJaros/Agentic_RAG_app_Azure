from __future__ import annotations

from collections import OrderedDict
from typing import Iterable

from agentic_rag.config import (
    BM25_DOCUMENT_LIMIT,
    DENSE_DOCUMENT_LIMIT,
    SUBQUESTION_RRF_K,
)
from agentic_rag.retrieval.bm25 import (
    retrieve_bm25_documents,
)
from agentic_rag.retrieval.dense import (
    retrieve_dense_documents,
)
from agentic_rag.retrieval.fusion import (
    fuse_rrf,
)
from agentic_rag.schemas.retrieval import (
    BM25DocumentHit,
    DenseDocumentHit,
    HybridRetrievalResult,
    HybridRetrievalStats,
    QueryPlan,
)


# =============================================================================
# PUBLIC API
# =============================================================================


def retrieve_hybrid(
    query_plan: QueryPlan,
) -> HybridRetrievalResult:
    """
    Uruchamia pełny hybrid retrieval dla QueryPlan.

    Pipeline:

        QueryPlan
            ↓
        SubQuestion[]
            ↓
        dla każdego SubQuestion:
            ├── dense retrieval
            └── BM25 retrieval
            ↓
        agregacja rankingów dense
        pomiędzy SubQuestion
            ↓
        agregacja rankingów BM25
        pomiędzy SubQuestion
            ↓
        RRF dense + BM25
            ↓
        DocumentCandidate[]

    filter_keywords są przenoszone jako metadata.
    Nie wpływają na ranking ani filtrowanie.
    """

    if not query_plan.subquestions:
        raise ValueError(
            "QueryPlan nie zawiera żadnych SubQuestion."
        )

    dense_rankings: list[
        list[DenseDocumentHit]
    ] = []

    bm25_rankings: list[
        list[BM25DocumentHit]
    ] = []

    # =========================================================================
    # RETRIEVAL PER SUBQUESTION
    # =========================================================================

    for subquestion in query_plan.subquestions:

        dense_documents = (
            retrieve_dense_documents(
                subquestion
            )
        )

        dense_rankings.append(
            dense_documents
        )

        bm25_documents = (
            retrieve_bm25_documents(
                subquestion
            )
        )

        bm25_rankings.append(
            bm25_documents
        )

    # =========================================================================
    # MULTI-SUBQUESTION AGGREGATION
    # =========================================================================

    dense_documents = (
        aggregate_dense_rankings(
            dense_rankings,
            rrf_k=SUBQUESTION_RRF_K,
            limit=DENSE_DOCUMENT_LIMIT,
        )
    )

    bm25_documents = (
        aggregate_bm25_rankings(
            bm25_rankings,
            rrf_k=SUBQUESTION_RRF_K,
            limit=BM25_DOCUMENT_LIMIT,
        )
    )

    # =========================================================================
    # FINAL DENSE + BM25 RRF
    # =========================================================================

    candidates = fuse_rrf(
        dense_documents,
        bm25_documents,
    )

    # =========================================================================
    # STATS
    # =========================================================================

    dense_ids = {
        item.source_document_id
        for item in dense_documents
    }

    bm25_ids = {
        item.source_document_id
        for item in bm25_documents
    }

    stats = HybridRetrievalStats(
        subquestion_count=len(
            query_plan.subquestions
        ),
        dense_runs=len(
            dense_rankings
        ),
        bm25_runs=len(
            bm25_rankings
        ),
        dense_documents_total=sum(
            len(ranking)
            for ranking in dense_rankings
        ),
        bm25_documents_total=sum(
            len(ranking)
            for ranking in bm25_rankings
        ),
        dense_documents_after_aggregation=len(
            dense_documents
        ),
        bm25_documents_after_aggregation=len(
            bm25_documents
        ),
        overlap_documents=len(
            dense_ids & bm25_ids
        ),
        union_documents=len(
            dense_ids | bm25_ids
        ),
        final_candidate_count=len(
            candidates
        ),
    )

    return HybridRetrievalResult(
        candidates=candidates,
        stats=stats,
    )


# =============================================================================
# DENSE MULTI-SUBQUESTION AGGREGATION
# =============================================================================


def aggregate_dense_rankings(
    rankings: list[
        list[DenseDocumentHit]
    ],
    *,
    rrf_k: int = SUBQUESTION_RRF_K,
    limit: int = DENSE_DOCUMENT_LIMIT,
) -> list[DenseDocumentHit]:
    """
    Łączy rankingi dense pochodzące
    z wielu SubQuestion przez RRF.

    Jeśli ten sam dokument pojawia się dla kilku
    subquestions, jego pozycje są agregowane przez RRF.

    Metadata:
    - filter_ustawa,
    - filter_keywords,
    - subquestion_ids

    są scalane bez duplikatów.
    """

    if rrf_k <= 0:
        raise ValueError(
            "SUBQUESTION_RRF_K musi być większe od zera."
        )

    groups: OrderedDict[
        str,
        dict,
    ] = OrderedDict()

    insertion_order = 0

    # =========================================================================
    # GROUP DOCUMENTS
    # =========================================================================

    for ranking in rankings:

        for hit in ranking:

            doc_id = (
                hit.source_document_id
            )

            if doc_id not in groups:
                groups[
                    doc_id
                ] = {
                    "order": insertion_order,
                    "rrf_score": 0.0,
                    "hits": [],
                }

                insertion_order += 1

            groups[
                doc_id
            ][
                "rrf_score"
            ] += (
                1.0
                / (
                    rrf_k
                    + hit.dense_rank
                )
            )

            groups[
                doc_id
            ][
                "hits"
            ].append(
                hit
            )

    # =========================================================================
    # SORT GROUPS
    # =========================================================================

    scored_groups = list(
        groups.values()
    )

    scored_groups.sort(
        key=lambda group: (
            -group["rrf_score"],
            min(
                hit.dense_rank
                for hit in group["hits"]
            ),
            group["order"],
        )
    )

    # =========================================================================
    # BUILD AGGREGATED DENSE RESULTS
    # =========================================================================

    results: list[
        DenseDocumentHit
    ] = []

    for global_rank, group in enumerate(
        scored_groups[:limit],
        start=1,
    ):

        hits: list[
            DenseDocumentHit
        ] = group[
            "hits"
        ]

        best = _select_best_dense_hit(
            hits
        )

        results.append(
            DenseDocumentHit(
                source_document_id=(
                    best.source_document_id
                ),
                source_information_id=(
                    _first_information_id(
                        hits
                    )
                ),
                dense_rank=(
                    global_rank
                ),
                dense_score=(
                    best.dense_score
                ),
                dense_question_rank=(
                    best.dense_question_rank
                ),
                dense_hit_count=sum(
                    hit.dense_hit_count
                    for hit in hits
                ),
                best_question_index=(
                    best.best_question_index
                ),
                best_question_text=(
                    best.best_question_text
                ),
                matched_questions=_merge_unique(
                    hit.matched_questions
                    for hit in hits
                ),
                filter_ustawa=_merge_unique(
                    hit.filter_ustawa
                    for hit in hits
                ),
                filter_keywords=_merge_unique(
                    hit.filter_keywords
                    for hit in hits
                ),
                subquestion_ids=_merge_unique(
                    hit.subquestion_ids
                    for hit in hits
                ),
            )
        )

    return results


# =============================================================================
# BM25 MULTI-SUBQUESTION AGGREGATION
# =============================================================================


def aggregate_bm25_rankings(
    rankings: list[
        list[BM25DocumentHit]
    ],
    *,
    rrf_k: int = SUBQUESTION_RRF_K,
    limit: int = BM25_DOCUMENT_LIMIT,
) -> list[BM25DocumentHit]:
    """
    Łączy rankingi BM25 pochodzące
    z wielu SubQuestion przez RRF.

    Jeśli ten sam dokument pojawia się dla kilku
    subquestions, jego pozycje są agregowane przez RRF.

    Metadata:
    - filter_ustawa,
    - filter_keywords,
    - provisions,
    - subquestion_ids

    są scalane bez duplikatów.
    """

    if rrf_k <= 0:
        raise ValueError(
            "SUBQUESTION_RRF_K musi być większe od zera."
        )

    groups: OrderedDict[
        str,
        dict,
    ] = OrderedDict()

    insertion_order = 0

    # =========================================================================
    # GROUP DOCUMENTS
    # =========================================================================

    for ranking in rankings:

        for hit in ranking:

            doc_id = (
                hit.source_document_id
            )

            if doc_id not in groups:
                groups[
                    doc_id
                ] = {
                    "order": insertion_order,
                    "rrf_score": 0.0,
                    "hits": [],
                }

                insertion_order += 1

            groups[
                doc_id
            ][
                "rrf_score"
            ] += (
                1.0
                / (
                    rrf_k
                    + hit.bm25_rank
                )
            )

            groups[
                doc_id
            ][
                "hits"
            ].append(
                hit
            )

    # =========================================================================
    # SORT GROUPS
    # =========================================================================

    scored_groups = list(
        groups.values()
    )

    scored_groups.sort(
        key=lambda group: (
            -group["rrf_score"],
            min(
                hit.bm25_rank
                for hit in group["hits"]
            ),
            group["order"],
        )
    )

    # =========================================================================
    # BUILD AGGREGATED BM25 RESULTS
    # =========================================================================

    results: list[
        BM25DocumentHit
    ] = []

    for global_rank, group in enumerate(
        scored_groups[:limit],
        start=1,
    ):

        hits: list[
            BM25DocumentHit
        ] = group[
            "hits"
        ]

        best = _select_best_bm25_hit(
            hits
        )

        results.append(
            BM25DocumentHit(
                source_document_id=(
                    best.source_document_id
                ),
                source_information_id=(
                    _first_information_id(
                        hits
                    )
                ),
                bm25_rank=(
                    global_rank
                ),
                bm25_score=(
                    best.bm25_score
                ),
                bm25_chunk_rank=(
                    best.bm25_chunk_rank
                ),
                bm25_hit_count=sum(
                    hit.bm25_hit_count
                    for hit in hits
                ),
                best_chunk_index=(
                    best.best_chunk_index
                ),
                best_chunk_text=(
                    best.best_chunk_text
                ),
                best_chunk_token_count=(
                    best.best_chunk_token_count
                ),
                matched_chunk_indexes=sorted(
                    set(
                        index
                        for hit in hits
                        for index
                        in hit.matched_chunk_indexes
                    )
                ),
                provisions=_merge_unique(
                    hit.provisions
                    for hit in hits
                ),
                filter_ustawa=_merge_unique(
                    hit.filter_ustawa
                    for hit in hits
                ),
                filter_keywords=_merge_unique(
                    hit.filter_keywords
                    for hit in hits
                ),
                subquestion_ids=_merge_unique(
                    hit.subquestion_ids
                    for hit in hits
                ),
            )
        )

    return results


# =============================================================================
# BEST LOCAL HIT
# =============================================================================


def _select_best_dense_hit(
    hits: list[DenseDocumentHit],
) -> DenseDocumentHit:
    """
    Wybiera najlepszy lokalny dense hit.

    Priorytet:
    1. niższy dense_rank,
    2. wyższy dense_score.
    """

    if not hits:
        raise ValueError(
            "Brak dense hits."
        )

    return min(
        hits,
        key=lambda hit: (
            hit.dense_rank,
            -hit.dense_score,
        ),
    )


def _select_best_bm25_hit(
    hits: list[BM25DocumentHit],
) -> BM25DocumentHit:
    """
    Wybiera najlepszy lokalny BM25 hit.

    Priorytet:
    1. niższy bm25_rank,
    2. wyższy bm25_score.
    """

    if not hits:
        raise ValueError(
            "Brak BM25 hits."
        )

    return min(
        hits,
        key=lambda hit: (
            hit.bm25_rank,
            -hit.bm25_score,
        ),
    )


# =============================================================================
# HELPERS
# =============================================================================


def _first_information_id(
    hits,
):
    """
    Zwraca pierwszy dostępny source_information_id
    z grupy trafień.
    """

    for hit in hits:

        if (
            hit.source_information_id
            is not None
        ):
            return (
                hit.source_information_id
            )

    return None


def _merge_unique(
    groups: Iterable[
        Iterable
    ],
) -> list:
    """
    Łączy wiele iterable w jedną listę,
    usuwając duplikaty i zachowując kolejność
    pierwszego wystąpienia.
    """

    result = []

    seen = set()

    for values in groups:

        for value in values:

            if value in seen:
                continue

            seen.add(
                value
            )

            result.append(
                value
            )

    return result