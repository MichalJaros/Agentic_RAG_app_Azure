from __future__ import annotations

from collections import OrderedDict

from agentic_rag.config import (
    DENSE_DOCUMENT_LIMIT,
    DENSE_QUESTION_LIMIT,
    QUESTION_VECTOR_INDEX,
    VECTOR_NUM_CANDIDATES,
)
from agentic_rag.embedding.openai import (
    embed_text,
)
from agentic_rag.engine.mongo import (
    get_question_vector_collection,
)
from agentic_rag.schemas.retrieval import (
    DenseDocumentHit,
    DenseQuestionHit,
    SubQuestion,
)


# =============================================================================
# QUERY EMBEDDING
# =============================================================================


def embed_query(
    query: str,
) -> list[float]:
    """
    Tworzy embedding zapytania dla dense retrieval.

    Implementacja embeddingu jest delegowana do
    warstwy agentic_rag.embedding.
    """

    text = query.strip()

    if not text:
        raise ValueError(
            "Zapytanie do dense retrieval nie może być puste."
        )

    return embed_text(
        text
    )


# =============================================================================
# VECTOR FILTER
# =============================================================================


def build_vector_filter(
    *,
    ustawa_filters: list[str],
) -> dict:
    """
    Buduje hard pre-filter dla $vectorSearch.

    Obecnie jedynym hard filtrem metadata
    jest Ustawa.

    keywords_flat / filter_keywords nie są tutaj
    używane jako hard filter, aby nie ograniczać
    recall dense retrieval.
    """

    vector_filter: dict = {}

    if ustawa_filters:
        vector_filter[
            "filter_ustawa"
        ] = {
            "$in": ustawa_filters,
        }

    return vector_filter


# =============================================================================
# QUESTION SEARCH
# =============================================================================


def dense_question_search(
    subquestion: SubQuestion,
    *,
    question_limit: int = DENSE_QUESTION_LIMIT,
    num_candidates: int = VECTOR_NUM_CANDIDATES,
) -> list[DenseQuestionHit]:
    """
    Wyszukuje historyczne pytania podobne semantycznie
    do jednego SubQuestion.

    Dense retrieval wykorzystuje:
    - embedding zapytania,
    - MongoDB Atlas Vector Search,
    - opcjonalny hard filter Ustawa.

    filter_keywords są pobierane wyłącznie jako
    metadata dokumentu i nie wpływają na pre-filter.
    """

    collection = (
        get_question_vector_collection()
    )

    # =========================================================================
    # QUERY EMBEDDING
    # =========================================================================

    dense_query = (
        subquestion.retrieval_query.strip()
        or subquestion.text.strip()
    )

    query_vector = embed_query(
        dense_query
    )

    # =========================================================================
    # VECTOR SEARCH
    # =========================================================================

    vector_search: dict = {
        "index": QUESTION_VECTOR_INDEX,
        "path": "question_embedding",
        "queryVector": query_vector,
        "numCandidates": num_candidates,
        "limit": question_limit,
    }

    vector_filter = build_vector_filter(
        ustawa_filters=(
            subquestion.ustawa_filters
        ),
    )

    if vector_filter:
        vector_search[
            "filter"
        ] = vector_filter

    # =========================================================================
    # PIPELINE
    # =========================================================================

    pipeline = [
        {
            "$vectorSearch": (
                vector_search
            ),
        },
        {
            "$set": {
                "_vector_score": {
                    "$meta": (
                        "vectorSearchScore"
                    ),
                },
            },
        },
        {
            "$project": {
                "_id": 1,
                "source_document_id": 1,
                "source_information_id": 1,
                "question_index": 1,

                "_question_text": {
                    "$ifNull": [
                        "$question_text",
                        {
                            "$ifNull": [
                                "$question",
                                "$text",
                            ],
                        },
                    ],
                },

                "filter_ustawa": 1,
                "filter_keywords": 1,

                "_vector_score": 1,
            },
        },
    ]

    # =========================================================================
    # EXECUTE
    # =========================================================================

    raw_hits = list(
        collection.aggregate(
            pipeline
        )
    )

    # =========================================================================
    # NORMALIZE RESULTS
    # =========================================================================

    results: list[
        DenseQuestionHit
    ] = []

    for raw in raw_hits:

        source_document_id = raw.get(
            "source_document_id"
        )

        question_text = raw.get(
            "_question_text"
        )

        if (
            source_document_id is None
            or not isinstance(
                question_text,
                str,
            )
            or not question_text.strip()
        ):
            continue

        results.append(
            DenseQuestionHit(
                question_vector_id=str(
                    raw["_id"]
                ),
                source_document_id=str(
                    source_document_id
                ),
                source_information_id=(
                    raw.get(
                        "source_information_id"
                    )
                ),
                question_index=raw.get(
                    "question_index"
                ),
                question_text=(
                    question_text.strip()
                ),
                vector_score=float(
                    raw["_vector_score"]
                ),
                filter_ustawa=_string_list(
                    raw.get(
                        "filter_ustawa"
                    )
                ),
                filter_keywords=_string_list(
                    raw.get(
                        "filter_keywords"
                    )
                ),
                subquestion_id=(
                    subquestion.id
                ),
            )
        )

    return results


# =============================================================================
# COLLAPSE QUESTIONS -> DOCUMENTS
# =============================================================================


def collapse_dense_to_documents(
    question_hits: list[
        DenseQuestionHit
    ],
    *,
    document_limit: int = DENSE_DOCUMENT_LIMIT,
) -> list[DenseDocumentHit]:
    """
    Grupuje wiele question_vectors tego samego dokumentu
    do jednego wyniku dokumentowego.

    Najwyżej ocenione pytanie staje się
    best_question_text.

    Metadata filter_keywords ze wszystkich trafień
    danego dokumentu są łączone i deduplikowane.
    """

    grouped: OrderedDict[
        str,
        dict,
    ] = OrderedDict()

    # =========================================================================
    # GROUP QUESTION HITS BY DOCUMENT
    # =========================================================================

    for question_rank, hit in enumerate(
        question_hits,
        start=1,
    ):

        doc_id = (
            hit.source_document_id
        )

        if doc_id not in grouped:
            grouped[
                doc_id
            ] = {
                "best_hit": hit,
                "best_question_rank": (
                    question_rank
                ),
                "hits": [],
            }

        grouped[
            doc_id
        ][
            "hits"
        ].append(
            hit
        )

    # =========================================================================
    # BUILD DOCUMENT HITS
    # =========================================================================

    document_hits: list[
        DenseDocumentHit
    ] = []

    for dense_rank, group in enumerate(
        grouped.values(),
        start=1,
    ):

        if (
            dense_rank
            > document_limit
        ):
            break

        best: DenseQuestionHit = (
            group[
                "best_hit"
            ]
        )

        hits: list[
            DenseQuestionHit
        ] = group[
            "hits"
        ]

        document_hits.append(
            DenseDocumentHit(
                source_document_id=(
                    best.source_document_id
                ),
                source_information_id=(
                    best.source_information_id
                ),
                dense_rank=(
                    dense_rank
                ),
                dense_score=(
                    best.vector_score
                ),
                dense_question_rank=(
                    group[
                        "best_question_rank"
                    ]
                ),
                dense_hit_count=(
                    len(hits)
                ),
                best_question_index=(
                    best.question_index
                ),
                best_question_text=(
                    best.question_text
                ),
                matched_questions=_unique(
                    hit.question_text
                    for hit in hits
                ),
                filter_ustawa=_unique(
                    value
                    for hit in hits
                    for value
                    in hit.filter_ustawa
                ),
                filter_keywords=_unique(
                    value
                    for hit in hits
                    for value
                    in hit.filter_keywords
                ),
                subquestion_ids=_unique(
                    hit.subquestion_id
                    for hit in hits
                ),
            )
        )

    return document_hits


# =============================================================================
# PUBLIC ENTRYPOINT
# =============================================================================


def retrieve_dense_documents(
    subquestion: SubQuestion,
) -> list[DenseDocumentHit]:
    """
    Publiczny entrypoint dense retrieval dla jednego
    SubQuestion.
    """

    question_hits = (
        dense_question_search(
            subquestion
        )
    )

    return (
        collapse_dense_to_documents(
            question_hits
        )
    )


# =============================================================================
# HELPERS
# =============================================================================


def _string_list(
    value,
) -> list[str]:
    """
    Normalizuje wartość MongoDB do list[str].

    Obsługuje:
    - pojedynczy string,
    - listę stringów,
    - brak / inny typ.
    """

    if isinstance(
        value,
        str,
    ):
        stripped = (
            value.strip()
        )

        return (
            [stripped]
            if stripped
            else []
        )

    if isinstance(
        value,
        list,
    ):
        return _unique(
            item.strip()
            for item in value
            if (
                isinstance(
                    item,
                    str,
                )
                and item.strip()
            )
        )

    return []


def _unique(
    values,
) -> list:
    """
    Deduplikacja z zachowaniem kolejności.
    """

    return list(
        dict.fromkeys(
            values
        )
    )