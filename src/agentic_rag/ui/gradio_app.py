from __future__ import annotations

import gradio as gr

from agentic_rag.engine.agent import (
    respond,
    start,
)
from agentic_rag.schemas.session import (
    SessionState,
)
from agentic_rag.ui.render import (
    render_diagnostics,
    render_session_response,
    render_status,
)


# =============================================================================
# UI CALLBACKS
# =============================================================================


def handle_message(
    user_message: str,
    history: list[dict] | None,
    session: SessionState | None,
):
    """
    Obsługuje wiadomość użytkownika.

    Jeżeli sesja oczekuje na clarification:
        -> agent.respond(...)

    W pozostałych przypadkach:
        -> agent.start(...)

    Po zakończeniu sesji kolejne pytanie jest traktowane
    jako nowe niezależne zapytanie.
    """

    message = (
        user_message
        or ""
    ).strip()

    history = list(
        history or []
    )

    if not message:
        return (
            history,
            session,
            "",
            render_status(session),
            render_diagnostics(session),
        )

    # -------------------------------------------------------------------------
    # USER MESSAGE
    # -------------------------------------------------------------------------

    history.append(
        {
            "role": "user",
            "content": message,
        }
    )

    # -------------------------------------------------------------------------
    # AGENT
    # -------------------------------------------------------------------------

    if (
        session is not None
        and session.awaiting_clarification
        and not session.finished
    ):
        session = respond(
            session,
            message,
        )

    else:
        session = start(
            message
        )

    # -------------------------------------------------------------------------
    # ASSISTANT RESPONSE
    # -------------------------------------------------------------------------

    assistant_message = (
        render_session_response(
            session
        )
    )

    history.append(
        {
            "role": "assistant",
            "content": assistant_message,
        }
    )

    return (
        history,
        session,
        "",
        render_status(
            session
        ),
        render_diagnostics(
            session
        ),
    )


def reset_conversation():
    """
    Czyści historię UI i SessionState.
    """

    return (
        [],
        None,
        "",
        "Gotowy.",
        "Brak aktywnej sesji.",
    )


# =============================================================================
# APPLICATION
# =============================================================================


def create_app() -> gr.Blocks:
    """
    Buduje aplikację Gradio.
    """

    with gr.Blocks(
        title="Agentic RAG — Interpretacje podatkowe",
    ) as demo:

        gr.Markdown(
            """
# Agentic RAG — Interpretacje podatkowe

Autor: Michał Jaros

System wyszukuje podobne interpretacje podatkowe,
weryfikuje ich bezpośrednią przydatność i generuje
odpowiedź wyłącznie na podstawie zaakceptowanych źródeł.
"""
        )

        session_state = gr.State(
            value=None,
        )

        chatbot = gr.Chatbot(
            label="Rozmowa",
            height=600,
        )

        with gr.Row():

            user_input = gr.Textbox(
                label="Pytanie",
                placeholder=(
                    "Np. Czy odsetki od finansowania zakupu "
                    "środka trwałego mogą stanowić koszt "
                    "uzyskania przychodów?"
                ),
                lines=3,
                max_lines=8,
                scale=8,
            )

            submit_button = gr.Button(
                "Wyślij",
                variant="primary",
                scale=1,
            )

        with gr.Row():

            reset_button = gr.Button(
                "Nowa rozmowa",
            )

            status = gr.Markdown(
                "Gotowy."
            )

        with gr.Accordion(
            "Diagnostyka",
            open=False,
        ):
            diagnostics = gr.Markdown(
                "Brak aktywnej sesji."
            )

        # =====================================================================
        # EVENTS
        # =====================================================================

        submit_button.click(
            fn=handle_message,
            inputs=[
                user_input,
                chatbot,
                session_state,
            ],
            outputs=[
                chatbot,
                session_state,
                user_input,
                status,
                diagnostics,
            ],
        )

        user_input.submit(
            fn=handle_message,
            inputs=[
                user_input,
                chatbot,
                session_state,
            ],
            outputs=[
                chatbot,
                session_state,
                user_input,
                status,
                diagnostics,
            ],
        )

        reset_button.click(
            fn=reset_conversation,
            inputs=[],
            outputs=[
                chatbot,
                session_state,
                user_input,
                status,
                diagnostics,
            ],
        )

    return demo