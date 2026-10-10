from __future__ import annotations

from functools import lru_cache
from typing import TypeVar

from openai import OpenAI
from pydantic import BaseModel

from agentic_rag.config import (
    LLM_MODEL,
    OPENAI_API_KEY,
)


T = TypeVar(
    "T",
    bound=BaseModel,
)


@lru_cache(maxsize=1)
def get_openai_client() -> OpenAI:
    """
    Zwraca jeden współdzielony klient OpenAI.

    Klient jest tworzony dopiero przy pierwszym użyciu,
    a nie podczas importowania modułu.
    """

    if not OPENAI_API_KEY:
        raise RuntimeError(
            "Brak OPENAI_API_KEY. "
            "Dodaj klucz do pliku .env."
        )

    return OpenAI(
        api_key=OPENAI_API_KEY,
    )


def call_llm(
    messages: list[dict[str, str]],
    response_model: type[T],
    *,
    model: str | None = None,
) -> T:
    """
    Wywołuje OpenAI Structured Outputs.

    Parametry:
    - messages:
        standardowa lista wiadomości system/user,
    - response_model:
        model Pydantic opisujący wymagany wynik,
    - model:
        opcjonalne nadpisanie domyślnego LLM_MODEL.

    Zwraca:
        obiekt Pydantic typu response_model.
    """

    client = get_openai_client()

    completion = (
        client.beta.chat.completions.parse(
            model=model or LLM_MODEL,
            messages=messages,
            response_format=response_model,
        )
    )

    parsed = completion.choices[0].message.parsed

    if parsed is None:
        raise RuntimeError(
            "LLM nie zwrócił poprawnego "
            "Structured Output."
        )

    return parsed