from __future__ import annotations

from collections import OrderedDict

from agentic_rag.config import (
    RRF_CANDIDATE_LIMIT,
    RRF_K,
)
from agentic_rag.schemas.retrieval import (
    BM25DocumentHit,
    DenseDocumentHit,
    DocumentCandidate,
)


def fuse_rrf(
    dense_documents: list[DenseDocumentHit],
    bm25_documents: list[BM25DocumentHit],
    *,
    rrf_k: int = RRF_K,
    limit: int = RRF_CANDIDATE_LIMIT,
) -> list[DocumentCandidate]:
    """
    Reciprocal Rank Fusion dla dwóch list dokumentów:

        dense
        +
        BM25
        ->
        wspólny ranking dokumentów.

    Score:

        1 / (k + dense_rank)
        +
        1 / (k + bm25_rank)

    jeżeli dokument występuje w obu listach.

    Metadata:
    - filter_ustawa,
    - filter_keywords,
    - subquestion_ids

    są scalane z dense i BM25 bez duplikatów.
    """

    # =========================================================================
    # VALIDATION
    # =========================================================================

    if rrf_k <= 0:
        raise ValueError(
            "RRF_K musi być większe od zera."
        )

    if limit <= 0:
        return []

    # =========================================================================
    # INDEX INPUT LISTS BY DOCUMENT ID
    # =========================================================================

    dense_by_id = {
        item.source_document_id: item
        for item in dense_documents
    }

    bm25_by_id = {
        item.source_document_id: item
        for item in bm25_documents
    }

    # =========================================================================
    # STABLE UNION
    # =========================================================================

    # Stabilna kolejność unii:
    #
    # 1. najpierw dokumenty dense,
    # 2. później dokumenty BM25,
    #    których jeszcze nie było.
    #
    # Ma to znaczenie przy dokładnie równych RRF scores,
    # ponieważ insertion_order działa jako deterministyczny
    # tie-break.

    document_ids: OrderedDict[
        str,
        None,
    ] = OrderedDict()

    for item in dense_documents:
        document_ids[
            item.source_document_id
        ] = None

    for item in bm25_documents:
        document_ids[
            item.source_document_id
        ] = None

    # =========================================================================
    # SCORE DOCUMENTS
    # =========================================================================

    scored: list[
        tuple[
            int,
            float,
            DocumentCandidate,
        ]
    ] = []

    for insertion_order, doc_id in enumerate(
        document_ids.keys()
    ):
        dense = dense_by_id.get(
            doc_id
        )

        bm25 = bm25_by_id.get(
            doc_id
        )

        # ---------------------------------------------------------------------
        # RRF SCORE
        # ---------------------------------------------------------------------

        rrf_score = 0.0

        retrieval_sources: list[str] = []

        if dense is not None:
            rrf_score += (
                1.0
                / (
                    rrf_k
                    + dense.dense_rank
                )
            )

            retrieval_sources.append(
                "dense"
            )

        if bm25 is not None:
            rrf_score += (
                1.0
                / (
                    rrf_k
                    + bm25.bm25_rank
                )
            )

            retrieval_sources.append(
                "bm25"
            )

        # ---------------------------------------------------------------------
        # SOURCE INFORMATION ID
        # ---------------------------------------------------------------------

        source_information_id = (
            dense.source_information_id
            if dense is not None
            else (
                bm25.source_information_id
                if bm25 is not None
                else None
            )
        )

        # ---------------------------------------------------------------------
        # METADATA
        # ---------------------------------------------------------------------

        filter_ustawa = _merge_lists(
            dense.filter_ustawa
            if dense is not None
            else [],
            bm25.filter_ustawa
            if bm25 is not None
            else [],
        )

        filter_keywords = _merge_lists(
            dense.filter_keywords
            if dense is not None
            else [],
            bm25.filter_keywords
            if bm25 is not None
            else [],
        )

        subquestion_ids = _merge_lists(
            dense.subquestion_ids
            if dense is not None
            else [],
            bm25.subquestion_ids
            if bm25 is not None
            else [],
        )

        # ---------------------------------------------------------------------
        # DOCUMENT CANDIDATE
        # ---------------------------------------------------------------------

        candidate = DocumentCandidate(
            source_document_id=doc_id,
            source_information_id=(
                source_information_id
            ),
            retrieval_sources=(
                retrieval_sources
            ),
            rrf_rank=0,
            rrf_score=rrf_score,

            # =================================================================
            # DENSE
            # =================================================================

            dense_rank=(
                dense.dense_rank
                if dense is not None
                else None
            ),
            dense_score=(
                dense.dense_score
                if dense is not None
                else None
            ),
            dense_question_rank=(
                dense.dense_question_rank
                if dense is not None
                else None
            ),
            dense_hit_count=(
                dense.dense_hit_count
                if dense is not None
                else 0
            ),
            best_question_index=(
                dense.best_question_index
                if dense is not None
                else None
            ),
            best_question_text=(
                dense.best_question_text
                if dense is not None
                else None
            ),

            # =================================================================
            # BM25
            # =================================================================

            bm25_rank=(
                bm25.bm25_rank
                if bm25 is not None
                else None
            ),
            bm25_score=(
                bm25.bm25_score
                if bm25 is not None
                else None
            ),
            bm25_chunk_rank=(
                bm25.bm25_chunk_rank
                if bm25 is not None
                else None
            ),
            bm25_hit_count=(
                bm25.bm25_hit_count
                if bm25 is not None
                else 0
            ),
            best_chunk_index=(
                bm25.best_chunk_index
                if bm25 is not None
                else None
            ),
            best_chunk_text=(
                bm25.best_chunk_text
                if bm25 is not None
                else None
            ),
            best_chunk_token_count=(
                bm25.best_chunk_token_count
                if bm25 is not None
                else None
            ),
            provisions=(
                bm25.provisions
                if bm25 is not None
                else []
            ),

            # =================================================================
            # METADATA
            # =================================================================

            filter_ustawa=(
                filter_ustawa
            ),
            filter_keywords=(
                filter_keywords
            ),
            subquestion_ids=(
                subquestion_ids
            ),
        )

        scored.append(
            (
                insertion_order,
                rrf_score,
                candidate,
            )
        )

    # =========================================================================
    # SORT
    # =========================================================================

    # Malejący RRF.
    #
    # insertion_order zapewnia deterministyczny tie-break:
    # dense-lista ma pierwszeństwo przy identycznym RRF.

    scored.sort(
        key=lambda item: (
            -item[1],
            item[0],
        )
    )

    # =========================================================================
    # FINAL RANK
    # =========================================================================

    results: list[
        DocumentCandidate
    ] = []

    for rank, (
        _,
        _,
        candidate,
    ) in enumerate(
        scored[:limit],
        start=1,
    ):
        candidate.rrf_rank = (
            rank
        )

        results.append(
            candidate
        )

    return results


def _merge_lists(
    *lists: list[str],
) -> list[str]:
    """
    Łączy listy stringów bez duplikatów,
    zachowując kolejność pierwszego wystąpienia.
    """

    values: list[str] = []

    for items in lists:
        values.extend(
            items
        )

    return list(
        dict.fromkeys(
            values
        )
    )