from __future__ import annotations

from agentic_rag.engine.llm import call_llm
from agentic_rag.engine.mongo import (
    fetch_distinct_ustawa_values,
)
from agentic_rag.prompts.query_analysis import (
    build_query_analysis_messages,
)
from agentic_rag.schemas.query import (
    QueryAnalysis,
)


def analyze_query(
    user_query: str,
) -> QueryAnalysis:
    """
    Analizuje pytanie użytkownika przed retrieval.

    Hard filter Ustawa może zostać ustawiony
    automatycznie wyłącznie przy confidence='high'.
    """

    query = user_query.strip()

    if not query:
        raise ValueError(
            "Zapytanie użytkownika nie może być puste."
        )

    available_ustawa_values = (
        fetch_distinct_ustawa_values()
    )

    if not available_ustawa_values:
        raise RuntimeError(
            "MongoDB nie zwróciło żadnych "
            "wartości pola Ustawa."
        )

    messages = build_query_analysis_messages(
        user_query=query,
        available_ustawa_values=(
            available_ustawa_values
        ),
    )

    result = call_llm(
        messages,
        QueryAnalysis,
    )

    allowed = set(
        available_ustawa_values
    )

    # ------------------------------------------------------------------
    # Nigdy nie ufamy bezpośrednio wartościom zwróconym przez LLM.
    # ------------------------------------------------------------------

    valid_candidates = _valid_values(
        result.ustawa_candidates,
        allowed,
    )

    valid_filters = _valid_values(
        result.ustawa_filters,
        allowed,
    )

    valid_options = _valid_values(
        result.clarification_options,
        allowed,
    )

    result.original_query = query

    # ------------------------------------------------------------------
    # HIGH CONFIDENCE
    # ------------------------------------------------------------------

    if (
        result.ustawa_confidence == "high"
        and valid_filters
    ):
        result.ustawa_filters = valid_filters

        result.ustawa_candidates = (
            valid_candidates
            or valid_filters
        )

        result.needs_clarification = False
        result.clarification_question = None
        result.clarification_options = []

        return result

    # ------------------------------------------------------------------
    # MEDIUM / LOW
    #
    # Najważniejsza reguła:
    # NIE MA hard filtra przed odpowiedzią użytkownika.
    # ------------------------------------------------------------------

    result.ustawa_filters = []
    result.needs_clarification = True

    candidates = _unique(
        valid_candidates
        + valid_filters
    )

    options = [
        value
        for value in valid_options
        if (
            not candidates
            or value in candidates
        )
    ]

    if options:
        # Konkretne opcje clarification są lepszym zestawem
        # kandydatów niż szersza lista wygenerowana przez LLM.
        candidates = options
    else:
        options = candidates

    result.ustawa_candidates = candidates
    result.clarification_options = options

    if not result.clarification_question:
        result.clarification_question = (
            "Której ustawy dotyczy pytanie?"
        )

    return result


def _valid_values(
    values: list[str],
    allowed: set[str],
) -> list[str]:
    """
    Odrzuca wartości niewystępujące w MongoDB.
    """

    return _unique(
        value
        for value in values
        if value in allowed
    )


def _unique(
    values,
) -> list[str]:
    """
    Deduplikacja z zachowaniem kolejności.
    """

    return list(
        dict.fromkeys(values)
    )