from __future__ import annotations

from agentic_rag.engine.clarification import (
    resolve_ustawa_clarification,
)
from agentic_rag.engine.query_analysis import (
    analyze_query,
)
from agentic_rag.engine.query_decomposition import (
    build_query_plan,
)
from agentic_rag.engine.reranking import (
    rerank_session_candidates,
)
from agentic_rag.engine.retrieval import (
    retrieve_session_candidates,
)
#     analyze_synthetic_keywords,
# )
from agentic_rag.engine.synthesis import (
    synthesize_session_answer,
)
from agentic_rag.engine.verification import (
    verify_session_documents,
)
from agentic_rag.schemas.session import (
    SessionState,
)
from agentic_rag.stages import (
    ERROR,
    EVIDENCE_VERIFICATION,
    FINISHED,
    HYBRID_RETRIEVAL,
    QUERY_ANALYSIS,
    QUERY_DECOMPOSITION,
    RERANKING,
    SYNTHESIS,
    USTAWA_CLARIFICATION,
)


# =============================================================================
# SAFETY
# =============================================================================

# Pipeline ma obecnie znacznie mniej etapów.
# Limit chroni przed przypadkową nieskończoną pętlą
# spowodowaną błędnym przejściem stanu.
MAX_AUTOMATIC_STEPS = 32


# =============================================================================
# AGENT
# =============================================================================


class AgenticRAGAgent:
    """
    Główny orkiestrator całego systemu Agentic RAG.

    Publiczne API:

        start(user_query)
            Rozpoczyna nową sesję i wykonuje pipeline
            aż do:
            - clarification,
            - finalnej odpowiedzi,
            - błędu.

        respond(session, user_response)
            Wznawia sesję oczekującą na clarification.

        run(session)
            Kontynuuje automatyczne wykonanie aktualnej sesji.

    Agent nie implementuje logiki domenowej poszczególnych
    etapów. Jego odpowiedzialnością jest wyłącznie:
    - sterowanie stanami,
    - zatrzymywanie na clarification,
    - obsługa zakończenia,
    - kontrola błędów.
    """

    def __init__(
        self,
        *,
        raise_errors: bool = False,
    ) -> None:
        """
        raise_errors=False:
            błąd jest zapisywany w SessionState,
            a sesja przechodzi do ERROR.

        raise_errors=True:
            SessionState nadal zostaje oznaczony jako ERROR,
            ale wyjątek jest następnie ponownie zgłaszany.

        Drugi wariant jest przydatny podczas developmentu.
        """

        self.raise_errors = raise_errors

    # =========================================================================
    # START
    # =========================================================================

    def start(
        self,
        user_query: str,
    ) -> SessionState:
        """
        Rozpoczyna nową sesję użytkownika.

        Pipeline działa automatycznie aż do:
        - potrzeby clarification,
        - FINISHED,
        - ERROR.
        """

        query = user_query.strip()

        if not query:
            raise ValueError(
                "Zapytanie użytkownika nie może być puste."
            )

        session = SessionState(
            user_query=query,
            current_stage=QUERY_ANALYSIS,
        )

        session.add_user_message(
            query,
            stage=QUERY_ANALYSIS,
        )

        session.log(
            "Rozpoczynam nową sesję Agentic RAG."
        )

        return self.run(
            session
        )

    # =========================================================================
    # RESPOND TO CLARIFICATION
    # =========================================================================

    def respond(
        self,
        session: SessionState,
        user_response: str,
    ) -> SessionState:
        """
        Obsługuje odpowiedź użytkownika na clarification
        i automatycznie wznawia pipeline.

        Obecnie clarification dotyczy identyfikacji Ustawa.
        """

        if session.finished:
            raise RuntimeError(
                "Sesja jest już zakończona."
            )

        if session.current_stage == ERROR:
            raise RuntimeError(
                "Nie można wznowić sesji zakończonej błędem."
            )

        if not session.awaiting_clarification:
            raise RuntimeError(
                "Sesja nie oczekuje obecnie "
                "na odpowiedź użytkownika."
            )

        if (
            session.current_stage
            != USTAWA_CLARIFICATION
        ):
            raise RuntimeError(
                "Nieobsługiwany etap clarification: "
                f"{session.current_stage}"
            )

        response = user_response.strip()

        if not response:
            raise ValueError(
                "Odpowiedź użytkownika nie może być pusta."
            )

        try:
            session = (
                resolve_ustawa_clarification(
                    session,
                    response,
                )
            )

        except Exception as exc:
            return self._handle_exception(
                session,
                exc,
            )

        # ---------------------------------------------------------------------
        # Odpowiedź użytkownika nadal nie rozstrzyga.
        #
        # clarification.py ustawi:
        #     awaiting_clarification=True
        # i przygotuje kolejne pytanie.
        # ---------------------------------------------------------------------

        if session.awaiting_clarification:
            return session

        # ---------------------------------------------------------------------
        # Ustawa rozstrzygnięta albo wyczerpano maksymalną
        # liczbę clarification.
        #
        # Kontynuujemy pipeline.
        # ---------------------------------------------------------------------

        return self.run(
            session
        )

    # =========================================================================
    # AUTOMATIC PIPELINE
    # =========================================================================

    def run(
        self,
        session: SessionState,
    ) -> SessionState:
        """
        Wykonuje automatyczne etapy pipeline jeden po drugim.

        Zatrzymuje się tylko wtedy, gdy:
        - potrzebne jest clarification,
        - osiągnięto FINISHED,
        - wystąpił ERROR.
        """

        step_count = 0

        while True:

            # =================================================================
            # TERMINAL STATES
            # =================================================================

            if session.finished:
                return session

            if session.current_stage in {
                FINISHED,
                ERROR,
            }:
                return session

            # =================================================================
            # USER INPUT REQUIRED
            # =================================================================

            if session.awaiting_clarification:
                return session

            # =================================================================
            # LOOP PROTECTION
            # =================================================================

            step_count += 1

            if (
                step_count
                > MAX_AUTOMATIC_STEPS
            ):
                error = RuntimeError(
                    "Przekroczono maksymalną liczbę "
                    "automatycznych kroków pipeline. "
                    "Prawdopodobny błąd przejścia stanu."
                )

                return self._handle_exception(
                    session,
                    error,
                )

            previous_stage = (
                session.current_stage
            )

            try:
                self._execute_current_stage(
                    session
                )

            except Exception as exc:
                return self._handle_exception(
                    session,
                    exc,
                )

            # =================================================================
            # STATE TRANSITION GUARD
            # =================================================================

            # Każdy automatyczny etap powinien:
            #
            # - przejść do kolejnego stanu,
            # - albo ustawić awaiting_clarification,
            # - albo zakończyć sesję.
            #
            # Jeżeli nic z tego się nie wydarzyło,
            # mamy błąd implementacyjny.

            if (
                session.current_stage
                == previous_stage
                and not session.awaiting_clarification
                and not session.finished
            ):
                error = RuntimeError(
                    "Etap pipeline nie zmienił stanu: "
                    f"{previous_stage}"
                )

                return self._handle_exception(
                    session,
                    error,
                )

    # =========================================================================
    # STAGE ROUTER
    # =========================================================================

    def _execute_current_stage(
        self,
        session: SessionState,
    ) -> None:
        """
        Kieruje sesję do właściwego modułu.

        Jest to jedyne miejsce w runtime, w którym
        definiujemy kolejność etapów aplikacji.
        """

        stage = session.current_stage

        # =====================================================================
        # QUERY ANALYSIS
        # =====================================================================

        if stage == QUERY_ANALYSIS:
            self._execute_query_analysis(
                session
            )
            return

        # =====================================================================
        # CLARIFICATION
        # =====================================================================

        if stage == USTAWA_CLARIFICATION:

            # Ten etap nigdy nie powinien wykonywać się
            # automatycznie.
            #
            # Agent musi czekać na respond(...).

            session.awaiting_clarification = True

            return

        # =====================================================================
        # SYNTHETIC ANALYSIS
        # =====================================================================

        # if stage == SYNTHETIC_ANALYSIS:
        #     analyze_synthetic_keywords(
        #         session
        #     )
        #     return

        # =====================================================================
        # QUERY DECOMPOSITION
        # =====================================================================

        if stage == QUERY_DECOMPOSITION:
            build_query_plan(
                session
            )
            return

        # =====================================================================
        # HYBRID RETRIEVAL
        # =====================================================================

        if stage == HYBRID_RETRIEVAL:
            retrieve_session_candidates(
                session
            )
            return

        # =====================================================================
        # RERANKING
        # =====================================================================

        if stage == RERANKING:
            rerank_session_candidates(
                session
            )
            return

        # =====================================================================
        # EVIDENCE VERIFICATION
        # =====================================================================

        if stage == EVIDENCE_VERIFICATION:
            verify_session_documents(
                session
            )
            return

        # =====================================================================
        # SYNTHESIS
        # =====================================================================

        if stage == SYNTHESIS:
            synthesize_session_answer(
                session
            )

            self._record_final_answer(
                session
            )

            return

        # =====================================================================
        # UNKNOWN STATE
        # =====================================================================

        raise RuntimeError(
            "Nieznany etap pipeline: "
            f"{stage}"
        )

    # =========================================================================
    # QUERY ANALYSIS
    # =========================================================================

    def _execute_query_analysis(
        self,
        session: SessionState,
    ) -> None:
        """
        Pierwszy etap pipeline.

        Jeżeli ustawa jest jednoznaczna:
            -> QUERY_DECOMPOSITION

        Jeżeli wymaga doprecyzowania:
            -> USTAWA_CLARIFICATION
            -> zatrzymanie pipeline.
        """

        session.log(
            "Analizuję pytanie użytkownika."
        )

        analysis = analyze_query(
            session.user_query
        )

        session.query_analysis = (
            analysis
        )

        session.metadata[
            "ustawa_confidence"
        ] = (
            analysis.ustawa_confidence
        )

        session.metadata[
            "ustawa_candidates"
        ] = list(
            analysis.ustawa_candidates
        )

        session.metadata[
            "ustawa_filters"
        ] = list(
            analysis.ustawa_filters
        )

        # =====================================================================
        # CLARIFICATION REQUIRED
        # =====================================================================

        if analysis.needs_clarification:

            clarification_question = (
                analysis.clarification_question
                or (
                    "Czy możesz doprecyzować, "
                    "której ustawy dotyczy pytanie?"
                )
            )

            analysis.clarification_question = (
                clarification_question
            )

            session.current_stage = (
                USTAWA_CLARIFICATION
            )

            session.awaiting_clarification = (
                True
            )

            session.add_assistant_message(
                clarification_question,
                stage=USTAWA_CLARIFICATION,
            )

            session.log(
                "Wymagane doprecyzowanie Ustawa: "
                f"{analysis.clarification_options}"
            )

            return

        # =====================================================================
        # CONTINUE
        # =====================================================================

        session.awaiting_clarification = (
            False
        )

        session.current_stage = (
            QUERY_DECOMPOSITION
        )

        session.log(
            "Analiza Ustawa zakończona: "
            f"{analysis.ustawa_filters}"
        )

    # =========================================================================
    # FINAL RESPONSE HISTORY
    # =========================================================================

    def _record_final_answer(
        self,
        session: SessionState,
    ) -> None:
        """
        Zapisuje finalną odpowiedź do historii dialogu.

        W SessionState.final_answer pozostaje pełny,
        strukturalny RAGAnswer.

        Historia rozmowy przechowuje tekstową
        odpowiedź bezpośrednią.
        """

        answer = session.final_answer

        if answer is None:
            return

        session.add_assistant_message(
            answer.direct_answer,
            stage=FINISHED,
        )

    # =========================================================================
    # ERROR HANDLING
    # =========================================================================

    def _handle_exception(
        self,
        session: SessionState,
        exc: Exception,
    ) -> SessionState:
        """
        Centralna obsługa błędów runtime.
        """

        message = (
            f"{type(exc).__name__}: {exc}"
        )

        session.error = message

        session.awaiting_clarification = (
            False
        )

        session.finished = True

        session.current_stage = ERROR

        session.log(
            "Pipeline przerwany błędem: "
            f"{message}"
        )

        if self.raise_errors:
            raise exc

        return session


# =============================================================================
# DEFAULT AGENT
# =============================================================================


_default_agent = AgenticRAGAgent()


def start(
    user_query: str,
) -> SessionState:
    """
    Skrócony publiczny entrypoint aplikacji.

    Przykład:

        session = start("Czy ...?")
    """

    return _default_agent.start(
        user_query
    )


def respond(
    session: SessionState,
    user_response: str,
) -> SessionState:
    """
    Skrócony entrypoint do wznowienia sesji
    po clarification.
    """

    return _default_agent.respond(
        session,
        user_response,
    )


def run(
    session: SessionState,
) -> SessionState:
    """
    Skrócony entrypoint do ręcznego wznowienia
    istniejącej sesji.
    """

    return _default_agent.run(
        session
    )