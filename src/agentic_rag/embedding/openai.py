from __future__ import annotations

from functools import lru_cache

from openai import OpenAI

from agentic_rag.config import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    OPENAI_API_KEY,
)


@lru_cache(maxsize=1)
def get_embedding_client() -> OpenAI:
    if not OPENAI_API_KEY:
        raise RuntimeError(
            "Brak OPENAI_API_KEY."
        )

    return OpenAI(
        api_key=OPENAI_API_KEY,
        timeout=120.0,
        max_retries=5,
    )


def embed_text(
    text: str,
) -> list[float]:
    text = text.strip()

    if not text:
        raise ValueError(
            "Tekst do embeddingu nie może być pusty."
        )

    response = get_embedding_client().embeddings.create(
        model=EMBEDDING_MODEL,
        input=text,
        dimensions=EMBEDDING_DIMENSION,
        encoding_format="float",
    )

    embedding = response.data[0].embedding

    if len(embedding) != EMBEDDING_DIMENSION:
        raise RuntimeError(
            f"Nieprawidłowy wymiar embeddingu: "
            f"{len(embedding)} != {EMBEDDING_DIMENSION}"
        )

    return embedding


def embed_texts(
    texts: list[str],
) -> list[list[float]]:
    cleaned = [
        text.strip()
        for text in texts
    ]

    if not cleaned:
        return []

    if any(not text for text in cleaned):
        raise ValueError(
            "Lista zawiera pusty tekst."
        )

    response = get_embedding_client().embeddings.create(
        model=EMBEDDING_MODEL,
        input=cleaned,
        dimensions=EMBEDDING_DIMENSION,
        encoding_format="float",
    )

    data = sorted(
        response.data,
        key=lambda item: item.index,
    )

    embeddings = [
        item.embedding
        for item in data
    ]

    if len(embeddings) != len(cleaned):
        raise RuntimeError(
            "Liczba embeddingów nie odpowiada "
            "liczbie tekstów wejściowych."
        )

    for embedding in embeddings:
        if len(embedding) != EMBEDDING_DIMENSION:
            raise RuntimeError(
                f"Nieprawidłowy wymiar embeddingu: "
                f"{len(embedding)} != {EMBEDDING_DIMENSION}"
            )

    return embeddings
