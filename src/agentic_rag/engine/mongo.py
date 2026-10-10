from __future__ import annotations

from functools import lru_cache

from bson import ObjectId

from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database

from agentic_rag.config import (
    DOCUMENT_COLLECTION,
    JUSTIFICATION_CHUNK_COLLECTION,
    MONGODB_DB,
    MONGODB_URI,
    QUESTION_VECTOR_COLLECTION,
)

from agentic_rag.schemas.retrieval import (
    SourceDocument,
)

@lru_cache(maxsize=1)
def get_mongo_client() -> MongoClient:
    """
    Zwraca jeden współdzielony klient MongoDB.

    directConnection=True jest wymuszone jawnie,
    ponieważ MongoDB Atlas Local działa w Dockerze
    i replica set może reklamować wewnętrzny hostname
    kontenera.
    """

    if not MONGODB_URI:
        raise RuntimeError(
            "Brak MONGODB_URI w konfiguracji."
        )

    return MongoClient(
        MONGODB_URI,
        directConnection=True,
        serverSelectionTimeoutMS=5000,
    )


def get_database() -> Database:
    """
    Zwraca bazę aplikacji.
    """

    if not MONGODB_DB:
        raise RuntimeError(
            "Brak MONGODB_DB w konfiguracji."
        )

    return get_mongo_client()[
        MONGODB_DB
    ]


def get_document_collection() -> Collection:
    """
    Kolekcja pełnych interpretacji.
    """

    return get_database()[
        DOCUMENT_COLLECTION
    ]


def get_question_vector_collection() -> Collection:
    """
    Kolekcja question_vectors używana
    przez dense retrieval.
    """

    return get_database()[
        QUESTION_VECTOR_COLLECTION
    ]


def get_justification_chunk_collection() -> Collection:
    """
    Kolekcja justification_chunks używana
    przez BM25.
    """

    return get_database()[
        JUSTIFICATION_CHUNK_COLLECTION
    ]



@lru_cache(maxsize=64)
def fetch_example_questions_for_ustawa(
    ustawa: str,
    limit: int = 3,
) -> tuple[str, ...]:
    """
    Pobiera kilka rzeczywistych pytań z question_vectors
    dla jednej wartości filter_ustawa.

    Wynik służy wyłącznie jako wzorzec stylu dla LLM.
    Cache eliminuje powtarzane odczyty dla CIT/VAT itd.
    """

    normalized_ustawa = ustawa.strip()

    if (
        not normalized_ustawa
        or limit <= 0
    ):
        return ()

    collection = get_question_vector_collection()

    sample_size = min(
        max(limit * 3, limit),
        24,
    )

    pipeline = [
        {
            "$match": {
                "filter_ustawa": normalized_ustawa,
                "question_text": {
                    "$type": "string",
                    "$ne": "",
                },
            },
        },
        {
            "$sample": {
                "size": sample_size,
            },
        },
        {
            "$project": {
                "_id": 0,
                "question_text": 1,
            },
        },
    ]

    raw_examples = collection.aggregate(
        pipeline
    )

    result: list[str] = []
    seen: set[str] = set()

    for raw in raw_examples:
        value = raw.get(
            "question_text"
        )

        if not isinstance(
            value,
            str,
        ):
            continue

        value = " ".join(
            value.split()
        ).strip()

        if not value:
            continue

        key = value.casefold()

        if key in seen:
            continue

        seen.add(key)
        result.append(value)

        if len(result) >= limit:
            break

    return tuple(result)


def fetch_distinct_ustawa_values() -> list[str]:
    """
    Pobiera wszystkie wartości pola Ustawa
    rzeczywiście występujące w kolekcji dokumentów.
    """

    collection = get_document_collection()

    values = collection.distinct(
        "Ustawa"
    )

    result: set[str] = set()

    for value in values:
        if isinstance(value, str):
            normalized = value.strip()

            if normalized:
                result.add(normalized)

        elif isinstance(value, list):
            for item in value:
                if (
                    isinstance(item, str)
                    and item.strip()
                ):
                    result.add(
                        item.strip()
                    )

    return sorted(result)


# def fetch_available_synthetic_keywords(
#     ustawa_filters: list[str] | None = None,
# ) -> list[str]:
#     """
#     Pobiera synthetic_keywords dostępne bezpośrednio
#     w kolekcji question_vectors.

#     Korzystamy z pól retrievalowych:
#     - filter_ustawa
#     - filter_synthetic_keywords

#     Dzięki temu analizujemy dokładnie te wartości,
#     które później mogą zostać użyte w $vectorSearch.
#     """

#     collection = get_question_vector_collection()

#     query: dict = {}

#     if ustawa_filters:
#         query["filter_ustawa"] = {
#             "$in": ustawa_filters,
#         }

#     values = collection.distinct(
#         "filter_synthetic_keywords",
#         query,
#     )

#     result: set[str] = set()

#     for value in values:
#         if isinstance(value, str):
#             normalized = value.strip()

#             if normalized:
#                 result.add(normalized)

#         elif isinstance(value, list):
#             for item in value:
#                 if (
#                     isinstance(item, str)
#                     and item.strip()
#                 ):
#                     result.add(
#                         item.strip()
#                     )

#     return sorted(result)


def fetch_source_documents(
    source_document_ids: list[str],
) -> list[SourceDocument]:
    """
    Pobiera pełne dokumenty z kolekcji `dokumenty`.

    Wynik zachowuje kolejność wejściowych
    source_document_ids, czyli kolejność rerankera.
    """

    if not source_document_ids:
        return []

    collection = get_document_collection()

    # =========================================================================
    # CONVERT IDS
    # =========================================================================

    mongo_ids = []

    for value in source_document_ids:
        try:
            mongo_ids.append(
                ObjectId(value)
            )
        except Exception:
            # Pozostawiamy możliwość użycia
            # identyfikatora innego niż ObjectId.
            mongo_ids.append(
                value
            )

    # =========================================================================
    # PROJECTION
    # =========================================================================

    projection = {
        "_id": 1,
        "ID informacji": 1,
        "Sygnatura": 1,
        "Data wydania": 1,
        "Ustawa": 1,
        "Pytanie": 1,
        "Uzasadnienie": 1,
        "Ocena": 1,
        "keywords_flat": 1,
    }

    # =========================================================================
    # FETCH
    # =========================================================================

    raw_documents = list(
        collection.find(
            {
                "_id": {
                    "$in": mongo_ids,
                },
            },
            projection,
        )
    )

    # MongoDB nie gwarantuje kolejności dokumentów
    # zgodnej z listą $in, dlatego tworzymy mapę.
    by_id = {
        str(document["_id"]): document
        for document in raw_documents
    }

    # =========================================================================
    # RESTORE RERANKER ORDER
    # =========================================================================

    results: list[SourceDocument] = []

    for source_document_id in source_document_ids:

        raw = by_id.get(
            source_document_id
        )

        if raw is None:
            continue

        uzasadnienie = raw.get(
            "Uzasadnienie"
        )

        if not isinstance(
            uzasadnienie,
            str,
        ):
            uzasadnienie = ""

        # UWAGA:
        # append MUSI znajdować się wewnątrz pętli.
        results.append(
            SourceDocument(
                source_document_id=(
                    source_document_id
                ),
                source_information_id=(
                    raw.get(
                        "ID informacji"
                    )
                ),
                sygnatura=_optional_string(
                    raw.get(
                        "Sygnatura"
                    )
                ),
                issue_date=_date_to_string(
                    raw.get(
                        "Data wydania"
                    )
                ),
                ustawa=_string_list(
                    raw.get(
                        "Ustawa"
                    )
                ),
                pytanie=_optional_string(
                    raw.get(
                        "Pytanie"
                    )
                ),
                uzasadnienie=(
                    uzasadnienie.strip()
                ),
                ocena=_optional_string(
                    raw.get(
                        "Ocena"
                    )
                ),
                keywords_flat=_string_list(
                    raw.get(
                        "keywords_flat"
                    )
                ),
            )
        )

    return results

def _optional_string(
    value,
) -> str | None:
    if not isinstance(
        value,
        str,
    ):
        return None

    value = value.strip()

    return value or None


def _string_list(
    value,
) -> list[str]:
    if isinstance(
        value,
        str,
    ):
        value = value.strip()

        return (
            [value]
            if value
            else []
        )

    if isinstance(
        value,
        list,
    ):
        return list(
            dict.fromkeys(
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
        )

    return []


def _date_to_string(
    value,
) -> str | None:
    if value is None:
        return None

    if hasattr(
        value,
        "isoformat",
    ):
        return value.isoformat()

    return str(
        value
    )

def ping_mongodb() -> bool:
    """
    Sprawdza połączenie z MongoDB.

    Zwraca True przy poprawnym ping.
    Wyjątek PyMongo jest celowo propagowany,
    aby aplikacja nie ukrywała problemu.
    """

    result = get_mongo_client().admin.command(
        "ping"
    )

    return result.get("ok") == 1.0


def close_mongodb() -> None:
    """
    Zamyka współdzielone połączenie MongoDB.

    Przydatne przy zamykaniu aplikacji
    i w testach integracyjnych.
    """

    client = get_mongo_client()
    client.close()

    get_mongo_client.cache_clear()
