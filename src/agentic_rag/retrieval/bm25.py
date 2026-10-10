from __future__ import annotations

import re

from collections import OrderedDict

from agentic_rag.config import (
    BM25_CHUNK_LIMIT,
    BM25_DOCUMENT_LIMIT,
    BM25_MIN_CHUNK_TOKENS,
    JUSTIFICATION_BM25_INDEX,
)
from agentic_rag.engine.mongo import (
    get_justification_chunk_collection,
)
from agentic_rag.schemas.retrieval import (
    BM25ChunkHit,
    BM25DocumentHit,
    SubQuestion,
)


# =============================================================================
# SEARCH FILTER
# =============================================================================


PROVISION_RE = re.compile(
    r"\bart\.\s*\d+[a-z]?"
    r"(?:\s*[-–]\s*\d+[a-z]?)?"
    r"(?:\s+§\s*\d+[a-z]?)?"
    r"(?:\s+ust\.\s*\d+[a-z]?)?"
    r"(?:\s+pkt\s*\d+[a-z]?)?"
    r"(?:\s+lit\.\s*[a-z])?",
    re.IGNORECASE,
)


def _normalize_provision(
    value: str,
) -> str:
    """
    Normalizuje przepis do formatu zgodnego
    z polem justification_chunks.provisions.
    """

    value = value.strip().lower()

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


def _extract_query_provisions(
    *texts: str,
) -> list[str]:
    """
    Wyciąga wyłącznie przepisy jawnie występujące
    w pytaniu. Nie generuje nowych przepisów.
    """

    result: list[str] = []
    seen: set[str] = set()

    for text in texts:
        if not text:
            continue

        for match in PROVISION_RE.finditer(
            text
        ):
            value = _normalize_provision(
                match.group(0)
            )

            if (
                value
                and value not in seen
            ):
                seen.add(
                    value
                )

                result.append(
                    value
                )

    return result


def build_bm25_compound(
    *,
    query: str,
    retrieval_query: str,
    ustawa_filters: list[str],
    min_chunk_tokens: int,
) -> dict:
    """
    Buduje compound query Atlas Search.

    Ranking:

    MUST:
    - wierne pytanie atomowe -> chunk_text.

    SHOULD:
    - retrieval_query -> chunk_text,
    - query -> filter_keywords,
    - retrieval_query -> filter_keywords,
    - jawnie wskazane przepisy -> provisions.

    Hard filters:
    - Ustawa,
    - minimalna długość chunku.

    filter_keywords i provisions są wyłącznie
    soft signals i nie ograniczają recall.
    """

    filters: list[dict] = [
        {
            "range": {
                "path": "token_count",
                "gte": min_chunk_tokens,
            },
        },
    ]

    if ustawa_filters:
        filters.append(
            {
                "in": {
                    "path": "filter_ustawa",
                    "value": ustawa_filters,
                },
            }
        )

    compound: dict = {
        "must": [
            {
                "text": {
                    "query": query,
                    "path": "chunk_text",
                },
            },
        ],
        "filter": filters,
    }

    should: list[dict] = []

    normalized_retrieval_query = (
        retrieval_query.strip()
    )

    # ---------------------------------------------------------
    # Corpus-style rewrite -> chunk_text
    # ---------------------------------------------------------

    if (
        normalized_retrieval_query
        and normalized_retrieval_query.casefold()
        != query.casefold()
    ):
        should.append(
            {
                "text": {
                    "query": (
                        normalized_retrieval_query
                    ),
                    "path": "chunk_text",
                    "score": {
                        "boost": {
                            "value": 0.50,
                        },
                    },
                },
            }
        )

    # ---------------------------------------------------------
    # Existing source keywords -> soft relevance signal
    # ---------------------------------------------------------

    should.append(
        {
            "text": {
                "query": query,
                "path": "filter_keywords",
                "score": {
                    "boost": {
                        "value": 0.30,
                    },
                },
            },
        }
    )

    if (
        normalized_retrieval_query
        and normalized_retrieval_query.casefold()
        != query.casefold()
    ):
        should.append(
            {
                "text": {
                    "query": (
                        normalized_retrieval_query
                    ),
                    "path": "filter_keywords",
                    "score": {
                        "boost": {
                            "value": 0.20,
                        },
                    },
                },
            }
        )

    # ---------------------------------------------------------
    # Explicit legal provisions
    # ---------------------------------------------------------

    provisions = _extract_query_provisions(
        query,
        normalized_retrieval_query,
    )

    if provisions:
        should.append(
            {
                "in": {
                    "path": "provisions",
                    "value": provisions,
                    "score": {
                        "boost": {
                            "value": 1.50,
                        },
                    },
                },
            }
        )

    if should:
        compound[
            "should"
        ] = should

    return compound


# =============================================================================
# CHUNK SEARCH
# =============================================================================


def bm25_chunk_search(
    subquestion: SubQuestion,
    *,
    chunk_limit: int = BM25_CHUNK_LIMIT,
    min_chunk_tokens: int = BM25_MIN_CHUNK_TOKENS,
) -> list[BM25ChunkHit]:
    """
    Wyszukuje chunki Uzasadnienia dla jednego SubQuestion.

    BM25 wykorzystuje:
    - tekst subquestion,
    - opcjonalny hard filter Ustawa,
    - minimalną długość chunku.

    filter_keywords są pobierane wyłącznie jako metadata
    i nie wpływają jeszcze na ranking ani filtrowanie.
    """

    query = subquestion.text.strip()

    retrieval_query = (
        subquestion.retrieval_query.strip()
    )

    if not query:
        raise ValueError(
            "Zapytanie BM25 nie może być puste."
        )

    collection = (
        get_justification_chunk_collection()
    )

    # =========================================================================
    # SEARCH COMPOUND
    # =========================================================================

    compound = build_bm25_compound(
        query=query,
        retrieval_query=retrieval_query,
        ustawa_filters=(
            subquestion.ustawa_filters
        ),
        min_chunk_tokens=(
            min_chunk_tokens
        ),
    )

    # =========================================================================
    # PIPELINE
    # =========================================================================

    pipeline = [
        {
            "$search": {
                "index": (
                    JUSTIFICATION_BM25_INDEX
                ),
                "compound": compound,
            },
        },
        {
            "$set": {
                "_bm25_score": {
                    "$meta": "searchScore",
                },
            },
        },
        {
            "$limit": chunk_limit,
        },
        {
            "$project": {
                "_id": 1,
                "source_document_id": 1,
                "source_information_id": 1,
                "chunk_index": 1,
                "chunk_text": 1,
                "token_count": 1,
                "provisions": 1,

                # -------------------------------------------------------------
                # RETRIEVAL METADATA
                # -------------------------------------------------------------

                "filter_ustawa": 1,
                "filter_keywords": 1,

                "_bm25_score": 1,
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
        BM25ChunkHit
    ] = []

    for raw in raw_hits:

        source_document_id = raw.get(
            "source_document_id"
        )

        chunk_text = raw.get(
            "chunk_text"
        )

        chunk_index = raw.get(
            "chunk_index"
        )

        if (
            source_document_id is None
            or not isinstance(
                chunk_text,
                str,
            )
            or not chunk_text.strip()
            or chunk_index is None
        ):
            continue

        results.append(
            BM25ChunkHit(
                chunk_id=str(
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
                chunk_index=int(
                    chunk_index
                ),
                chunk_text=(
                    chunk_text.strip()
                ),
                bm25_score=float(
                    raw["_bm25_score"]
                ),
                token_count=(
                    int(
                        raw["token_count"]
                    )
                    if raw.get(
                        "token_count"
                    ) is not None
                    else None
                ),
                provisions=_string_list(
                    raw.get(
                        "provisions"
                    )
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
# COLLAPSE CHUNKS -> DOCUMENTS
# =============================================================================


def _bm25_document_support_score(
    hits: list[BM25ChunkHit],
) -> float:
    """
    Oblicza wewnętrzny score dokumentu na podstawie
    maksymalnie trzech najlepszych chunków.

    Najlepszy chunk pozostaje głównym sygnałem.
    Kolejne trafienia dają ograniczony bonus,
    aby dokument z kilkoma istotnymi fragmentami
    mógł wyprzedzić dokument z jednym przypadkowym
    trafieniem.

    Score służy wyłącznie do ustalenia bm25_rank.
    Pole BM25DocumentHit.bm25_score nadal przechowuje
    oryginalny Atlas Search score najlepszego chunku.
    """

    if not hits:
        return 0.0

    scores = sorted(
        (
            hit.bm25_score
            for hit in hits
        ),
        reverse=True,
    )

    weights = (
        1.0,
        0.25,
        0.10,
    )

    return sum(
        score * weight
        for score, weight
        in zip(
            scores,
            weights,
        )
    )


def collapse_bm25_to_documents(
    chunk_hits: list[
        BM25ChunkHit
    ],
    *,
    document_limit: int = BM25_DOCUMENT_LIMIT,
) -> list[BM25DocumentHit]:
    """
    Grupuje trafione chunki do source_document_id.

    Ranking dokumentowy uwzględnia:
    - najlepszy chunk jako główny sygnał,
    - ograniczony bonus za drugi i trzeci
      wysoko oceniony chunk.

    Dzięki temu kilka trafnych fragmentów
    może podnieść pozycję dokumentu,
    bez nadmiernego premiowania dokumentów
    posiadających dużą liczbę chunków.
    """

    grouped: OrderedDict[
        str,
        dict,
    ] = OrderedDict()

    # =========================================================================
    # GROUP CHUNKS BY DOCUMENT
    # =========================================================================

    for chunk_rank, hit in enumerate(
        chunk_hits,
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
                "best_chunk_rank": (
                    chunk_rank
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
    # DOCUMENT-LEVEL SCORE
    # =========================================================================

    scored_groups = list(
        grouped.values()
    )

    for group in scored_groups:
        group[
            "document_score"
        ] = (
            _bm25_document_support_score(
                group["hits"]
            )
        )

    scored_groups.sort(
        key=lambda group: (
            -group[
                "document_score"
            ],
            group[
                "best_chunk_rank"
            ],
        )
    )

    # =========================================================================
    # BUILD DOCUMENT HITS
    # =========================================================================

    document_hits: list[
        BM25DocumentHit
    ] = []

    for bm25_rank, group in enumerate(
        scored_groups[
            :document_limit
        ],
        start=1,
    ):
        best: BM25ChunkHit = (
            group[
                "best_hit"
            ]
        )

        hits: list[
            BM25ChunkHit
        ] = (
            group[
                "hits"
            ]
        )

        document_hits.append(
            BM25DocumentHit(
                source_document_id=(
                    best.source_document_id
                ),
                source_information_id=(
                    best.source_information_id
                ),
                bm25_rank=(
                    bm25_rank
                ),
                bm25_score=(
                    best.bm25_score
                ),
                bm25_chunk_rank=(
                    group[
                        "best_chunk_rank"
                    ]
                ),
                bm25_hit_count=(
                    len(hits)
                ),
                best_chunk_index=(
                    best.chunk_index
                ),
                best_chunk_text=(
                    best.chunk_text
                ),
                best_chunk_token_count=(
                    best.token_count
                ),
                matched_chunk_indexes=_unique(
                    hit.chunk_index
                    for hit in hits
                ),
                provisions=_unique(
                    best.provisions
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


def retrieve_bm25_documents(
    subquestion: SubQuestion,
) -> list[BM25DocumentHit]:
    """
    Publiczny entrypoint BM25 dla jednego SubQuestion.
    """

    chunk_hits = (
        bm25_chunk_search(
            subquestion
        )
    )

    return (
        collapse_bm25_to_documents(
            chunk_hits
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