from __future__ import annotations

from html import unescape
import json
from typing import Any

from agentic_rag.schemas.agent_types import (
    DocumentMatch,
    RAGAnswer,
)
from agentic_rag.schemas.session import (
    SessionState,
)
from agentic_rag.stages import (
    ERROR,
    FINISHED,
)


# =============================================================================
# FINAL ANSWER
# =============================================================================


def render_rag_answer(
    answer: RAGAnswer,
    matched_documents: list[DocumentMatch],
) -> str:
    """
    Renderuje końcowy RAGAnswer jako Markdown.

    Numeracja [Dok. N] musi być zgodna z kolejnością
    DocumentMatch używaną podczas syntezy.
    """

    sections: list[str] = []

    # -------------------------------------------------------------------------
    # DIRECT ANSWER
    # -------------------------------------------------------------------------

    sections.append(
        answer.direct_answer.strip()
    )

    # -------------------------------------------------------------------------
    # KEY POINTS
    # -------------------------------------------------------------------------

    if answer.key_points:
        sections.append(
            _render_bullet_section(
                "### Kluczowe wnioski",
                answer.key_points,
            )
        )

    # -------------------------------------------------------------------------
    # LEGAL BASIS
    # -------------------------------------------------------------------------

    if answer.legal_basis:
        sections.append(
            _render_bullet_section(
                "### Podstawy prawne",
                answer.legal_basis,
            )
        )

    # -------------------------------------------------------------------------
    # CAVEATS
    # -------------------------------------------------------------------------

    if answer.caveats:
        sections.append(
            _render_bullet_section(
                "### Warunki i zastrzeżenia",
                answer.caveats,
            )
        )

    # -------------------------------------------------------------------------
    # CONTRADICTIONS
    # -------------------------------------------------------------------------

    if answer.contradictions:
        sections.append(
            _render_bullet_section(
                "### Rozbieżności między interpretacjami",
                answer.contradictions,
            )
        )

    # -------------------------------------------------------------------------
    # CONFIDENCE
    # -------------------------------------------------------------------------

    sections.append(
        "### Pewność odpowiedzi\n"
        f"{_confidence_label(answer.confidence)}"
    )

    # -------------------------------------------------------------------------
    # SOURCES
    # -------------------------------------------------------------------------

    if matched_documents:
        sections.append(
            render_document_sources(
                matched_documents
            )
        )

    rendered = "\n\n".join(
        section
        for section in sections
        if section.strip()
    )

    return _clean_text(
        rendered
    )


# =============================================================================
# DOCUMENT SOURCES
# =============================================================================


def render_document_sources(
    documents: list[DocumentMatch],
) -> str:
    """
    Renderuje dokumenty zaakceptowane przez verifier.

    Nie pokazujemy użytkownikowi technicznych score'ów
    retrieval/rerankera jako części odpowiedzi prawnej.
    """

    blocks: list[str] = [
        "### Interpretacje wykorzystane w odpowiedzi"
    ]

    for index, document in enumerate(
        documents,
        start=1,
    ):
        lines = [
            f"**[Dok. {index}]**",
        ]

        if document.sygnatura:
            lines.append(
                f"- Sygnatura: `{_clean_text(document.sygnatura)}`"
            )

        if document.data_wydania:
            lines.append(
                f"- Data wydania: {document.data_wydania}"
            )

        if document.ustawa:
            lines.append(
                "- Ustawa: "
                + ", ".join(
                    document.ustawa
                )
            )

        if document.direct_finding:
            lines.append(
                "- Bezpośrednie ustalenie: "
                + document.direct_finding
            )

        if document.conditions_or_scope:
            lines.append(
                "- Istotne warunki:"
            )

            for condition in (
                document.conditions_or_scope
            ):
                lines.append(
                    f"  - {condition}"
                )
        if document.evidence_excerpt:
            lines.extend(
                [
                    "",
                    "**Fragment uzasadnienia:**",
                    "",
                    (
                        "> "
                        + _clean_text(
                            document.evidence_excerpt
                        ).replace(
                            "\n",
                            "\n> ",
                        )
                    ),
                ]
            )

        blocks.append(
            "\n".join(lines)
        )

    return "\n\n".join(
        blocks
    )


# =============================================================================
# CLARIFICATION
# =============================================================================


def render_clarification(
    session: SessionState,
) -> str:
    """
    Renderuje pytanie doprecyzowujące Ustawa.
    """

    analysis = session.query_analysis

    if analysis is None:
        return (
            "Potrzebuję dodatkowej informacji, "
            "aby kontynuować wyszukiwanie."
        )

    question = (
        analysis.clarification_question
        or (
            "Czy możesz doprecyzować, "
            "której ustawy dotyczy pytanie?"
        )
    )

    options = (
        analysis.clarification_options
    )

    if not options:
        return question

    formatted_options = "\n".join(
        f"- `{value}`"
        for value in options
    )

    return (
        f"{question}\n\n"
        f"Możliwe warianty:\n"
        f"{formatted_options}\n\n"
        "Możesz odpowiedzieć własnymi słowami."
    )


# =============================================================================
# SESSION RESPONSE
# =============================================================================


def render_session_response(
    session: SessionState,
) -> str:
    """
    Zwraca tekst, który UI powinno pokazać
    po aktualnym przebiegu agenta.
    """

    if session.current_stage == ERROR:
        return render_error()

    if session.awaiting_clarification:
        return render_clarification(
            session
        )

    if (
        session.current_stage == FINISHED
        or session.finished
    ):
        if session.final_answer is None:
            return (
                "Przetwarzanie zostało zakończone, "
                "ale nie utworzono odpowiedzi."
            )

        return render_rag_answer(
            session.final_answer,
            session.matched_documents,
        )

    return (
        "Przetwarzanie zapytania nie zostało jeszcze "
        "zakończone."
    )


# =============================================================================
# STATUS
# =============================================================================


def render_status(
    session: SessionState | None,
) -> str:
    """
    Krótki status techniczny do osobnego panelu UI.
    """

    if session is None:
        return "Gotowy."

    if session.current_stage == ERROR:
        return "Błąd przetwarzania."

    if session.awaiting_clarification:
        return "Oczekiwanie na doprecyzowanie."

    if session.finished:
        return "Gotowe."

    return (
        "Przetwarzanie: "
        f"`{session.current_stage}`"
    )


# =============================================================================
# DIAGNOSTICS
# =============================================================================


def render_diagnostics(
    session: SessionState | None,
) -> str:
    """
    Panel developerski.

    Nie jest częścią merytorycznej odpowiedzi RAG.
    """

    if session is None:
        return "Brak aktywnej sesji."

    metadata = _json_safe(
        session.metadata
    )

    parts = [
        "### Stan",
        f"- stage: `{session.current_stage}`",
        f"- finished: `{session.finished}`",
        (
            "- awaiting_clarification: "
            f"`{session.awaiting_clarification}`"
        ),
        (
            "- clarification_round: "
            f"`{session.clarification_round}`"
        ),
    ]

    if session.error:
        parts.extend(
            [
                "",
                "### Błąd",
                f"```text\n{session.error}\n```",
            ]
        )

    parts.extend(
        [
            "",
            "### Metadata",
            (
                "```json\n"
                + json.dumps(
                    metadata,
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n```"
            ),
        ]
    )

    if session.logs:
        parts.extend(
            [
                "",
                "### Log",
                (
                    "```text\n"
                    + "\n".join(
                        session.logs
                    )
                    + "\n```"
                ),
            ]
        )

    return "\n".join(
        parts
    )


# =============================================================================
# HELPERS
# =============================================================================


def render_error() -> str:
    """
    Publiczny komunikat błędu.

    Szczegóły techniczne są widoczne wyłącznie
    w panelu diagnostycznym.
    """

    return (
        "Nie udało się zakończyć przetwarzania zapytania. "
        "Szczegóły techniczne są dostępne w panelu "
        "diagnostycznym."
    )


def _render_bullet_section(
    title: str,
    values: list[str],
) -> str:
    body = "\n".join(
        f"- {value}"
        for value in values
    )

    return (
        f"{title}\n"
        f"{body}"
    )


def _confidence_label(
    confidence: str,
) -> str:
    labels = {
        "high": "Wysoka",
        "medium": "Średnia",
        "low": "Niska",
    }

    return labels.get(
        confidence,
        confidence,
    )


def _json_safe(
    value: Any,
) -> Any:
    """
    Zamienia wartości potencjalnie trudne do serializacji
    na format odpowiedni dla panelu diagnostycznego.
    """

    if isinstance(
        value,
        dict,
    ):
        return {
            str(key): _json_safe(item)
            for key, item
            in value.items()
        }

    if isinstance(
        value,
        (list, tuple),
    ):
        return [
            _json_safe(item)
            for item in value
        ]

    if isinstance(
        value,
        (
            str,
            int,
            float,
            bool,
        ),
    ) or value is None:
        return value

    return str(
        value
    )

def _clean_text(
    value: str,
) -> str:
    """
    Normalizuje encje HTML pojawiające się
    czasem w odpowiedzi/modelu/UI.

    Np.:
        &#x20; -> zwykła spacja
        &nbsp; -> zwykła spacja
    """

    value = unescape(
        value
    )

    value = value.replace(
        "\xa0",
        " ",
    )

    return value