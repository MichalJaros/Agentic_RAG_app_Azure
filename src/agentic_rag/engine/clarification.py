from __future__ import annotations

from agentic_rag.config import (
    MAX_CLARIFICATION_ROUNDS,
)
from agentic_rag.engine.llm import call_llm
from agentic_rag.prompts.clarification import (
    build_ustawa_clarification_messages,
)
from agentic_rag.schemas.query import (
    UstawaClarificationResolution,
)
from agentic_rag.schemas.session import (
    SessionState,
)
from agentic_rag.stages import (
    QUERY_DECOMPOSITION,
    USTAWA_CLARIFICATION,
)


def resolve_ustawa_clarification(
    session: SessionState,
    user_response: str,
) -> SessionState:
    """
    Obsługuje odpowiedź użytkownika na clarification
    dotyczące ustawy.

    Nie uruchamia kolejnych etapów pipeline.
    Jedynie aktualizuje SessionState.
    """

    analysis = session.query_analysis

    if analysis is None:
        raise RuntimeError(
            "Brak QueryAnalysis w SessionState."
        )

    if not session.awaiting_clarification:
        raise RuntimeError(
            "Sesja nie oczekuje na clarification."
        )

    response = user_response.strip()

    if not response:
        raise ValueError(
            "Odpowiedź użytkownika nie może być pusta."
        )

    allowed_values = (
        analysis.clarification_options
        or analysis.ustawa_candidates
    )

    if not allowed_values:
        raise RuntimeError(
            "Brak wartości Ustawa dostępnych "
            "do doprecyzowania."
        )

    session.add_user_message(
        response,
        stage=USTAWA_CLARIFICATION,
    )

    messages = build_ustawa_clarification_messages(
        original_query=session.user_query,
        clarification_question=(
            analysis.clarification_question
            or "Której ustawy dotyczy pytanie?"
        ),
        user_response=response,
        allowed_values=allowed_values,
    )

    result = call_llm(
        messages,
        UstawaClarificationResolution,
    )

    allowed = set(
        allowed_values
    )

    selected = _filter_allowed(
        result.selected_ustawa_values,
        allowed,
    )

    remaining = _filter_allowed(
        result.clarification_options,
        allowed,
    )

    session.clarification_round += 1

    # =========================================================================
    # RESOLVED
    # =========================================================================

    if (
        selected
        and not result.still_ambiguous
    ):
        analysis.ustawa_candidates = selected
        analysis.ustawa_filters = selected
        analysis.ustawa_confidence = "high"

        analysis.needs_clarification = False
        analysis.clarification_question = None
        analysis.clarification_options = []

        analysis.analysis_summary = (
            result.resolution_summary
        )

        session.awaiting_clarification = False
        session.current_stage = QUERY_DECOMPOSITION

        session.log(
            "Ustawa została doprecyzowana: "
            f"{selected}"
        )

        return session

    # =========================================================================
    # MAX ROUNDS
    # =========================================================================

    if (
        session.clarification_round
        >= MAX_CLARIFICATION_ROUNDS
    ):
        analysis.ustawa_filters = []

        analysis.needs_clarification = False
        analysis.clarification_question = None
        analysis.clarification_options = []

        session.awaiting_clarification = False
        session.clarification_exhausted = True

        session.current_stage = QUERY_DECOMPOSITION

        session.log(
            "Nie udało się jednoznacznie ustalić Ustawa. "
            "Pipeline będzie kontynuowany bez hard filtra."
        )

        return session

    # =========================================================================
    # STILL AMBIGUOUS
    # =========================================================================

    candidates = (
        remaining
        or selected
        or allowed_values
    )

    analysis.ustawa_candidates = candidates
    analysis.ustawa_filters = []

    analysis.needs_clarification = True

    analysis.clarification_question = (
        result.clarification_question
        or "Czy możesz doprecyzować rodzaj podatnika lub ustawę?"
    )

    analysis.clarification_options = candidates

    analysis.analysis_summary = (
        result.resolution_summary
    )

    session.awaiting_clarification = True
    session.current_stage = USTAWA_CLARIFICATION

    session.add_assistant_message(
        analysis.clarification_question,
        stage=USTAWA_CLARIFICATION,
    )

    return session


def _filter_allowed(
    values: list[str],
    allowed: set[str],
) -> list[str]:
    """
    Zachowuje wyłącznie wartości dozwolone
    przez wcześniejszy QueryAnalysis.
    """

    result: list[str] = []
    seen: set[str] = set()

    for value in values:
        normalized = value.strip()

        if not normalized:
            continue

        if normalized not in allowed:
            continue

        if normalized in seen:
            continue

        seen.add(normalized)
        result.append(normalized)

    return result