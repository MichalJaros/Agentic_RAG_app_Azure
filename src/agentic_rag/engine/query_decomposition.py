from __future__ import annotations

from agentic_rag.config import (
    MAX_SUBQUESTIONS,
)
from agentic_rag.engine.llm import call_llm
from agentic_rag.engine.mongo import (
    fetch_example_questions_for_ustawa,
)
from agentic_rag.prompts.query_decomposition import (
    build_query_decomposition_messages,
)
from agentic_rag.schemas.query import (
    QueryDecomposition,
)
from agentic_rag.schemas.retrieval import (
    QueryPlan,
    SubQuestion,
)
from agentic_rag.schemas.session import (
    SessionState,
)
from agentic_rag.stages import (
    HYBRID_RETRIEVAL,
    QUERY_DECOMPOSITION,
)


def build_query_plan(
    session: SessionState,
) -> SessionState:
    """
    Buduje QueryPlan będący bezpośrednim wejściem
    do hybrid retrieval.

    Pipeline:
        user_query
        + zatwierdzone hard filters Ustawa
        -> LLM decomposition
        -> deterministic validation
        -> QueryPlan

    Synthetic keywords nie są używane.
    Jedynym hard filtrem metadata na tym etapie
    pozostaje Ustawa.
    """

    # =========================================================================
    # PRECONDITIONS
    # =========================================================================

    if session.query_analysis is None:
        raise RuntimeError(
            "Brak QueryAnalysis w SessionState."
        )

    session.current_stage = (
        QUERY_DECOMPOSITION
    )

    query = session.user_query.strip()

    if not query:
        raise ValueError(
            "Zapytanie użytkownika nie może być puste."
        )

    # =========================================================================
    # INPUT SIGNALS
    # =========================================================================

    ustawa_filters = _unique(
        session.query_analysis.ustawa_filters
    )

    session.log(
        "Buduję plan zapytania: "
        f"ustawa={ustawa_filters}"
    )

    # =========================================================================
    # CORPUS STYLE EXAMPLES
    # =========================================================================

    example_questions_by_ustawa: dict[
        str,
        list[str],
    ] = {}

    try:
        for ustawa in ustawa_filters:
            examples = (
                fetch_example_questions_for_ustawa(
                    ustawa,
                    3,
                )
            )

            if examples:
                example_questions_by_ustawa[
                    ustawa
                ] = list(examples)

    except Exception as exc:
        # Przykłady są pomocą dla query rewrite.
        # Ich brak nie może zatrzymać retrievalu.
        session.log(
            "Nie udało się pobrać przykładów "
            "dla query rewrite: "
            f"{type(exc).__name__}."
        )

        example_questions_by_ustawa = {}

    session.metadata[
        "query_style_example_counts"
    ] = {
        ustawa: len(examples)
        for ustawa, examples
        in example_questions_by_ustawa.items()
    }

    # =========================================================================
    # LLM DECOMPOSITION + DENSE QUERY REWRITE
    # =========================================================================

    messages = (
        build_query_decomposition_messages(
            user_query=query,
            ustawa_filters=ustawa_filters,
            example_questions_by_ustawa=(
                example_questions_by_ustawa
            ),
        )
    )

    decomposition = call_llm(
        messages,
        QueryDecomposition,
    )

    # =========================================================================
    # DETERMINISTIC VALIDATION
    # =========================================================================

    allowed_ustawa = set(
        ustawa_filters
    )

    subquestions: list[
        SubQuestion
    ] = []

    seen_texts: set[str] = set()

    for proposed in (
        decomposition.subquestions
    ):

        # ---------------------------------------------------------------------
        # NORMALIZE QUESTION
        # ---------------------------------------------------------------------

        text = _normalize_question(
            proposed.text
        )

        if not text:
            continue

        retrieval_query = (
            _normalize_question(
                proposed.retrieval_query
            )
        )

        if not retrieval_query:
            retrieval_query = text

        # ---------------------------------------------------------------------
        # DEDUPLICATION
        # ---------------------------------------------------------------------

        dedupe_key = (
            text.casefold()
        )

        if dedupe_key in seen_texts:
            continue

        seen_texts.add(
            dedupe_key
        )

        # ---------------------------------------------------------------------
        # VALIDATE USTAWA FILTER
        # ---------------------------------------------------------------------

        sub_ustawa = _filter_allowed(
            proposed.ustawa_filters,
            allowed_ustawa,
        )

        # ---------------------------------------------------------------------
        # INHERIT GLOBAL USTAWA FILTER
        # ---------------------------------------------------------------------

        # Jeżeli LLM nie przypisał ustawy do konkretnego
        # subquestion, dziedziczymy wcześniej zatwierdzony
        # globalny hard filter Ustawa.
        #
        # LLM nie może tutaj rozszerzyć zbioru filtrów.
        # Może jedynie użyć wartości zatwierdzonych
        # przez QueryAnalysis.

        if (
            not sub_ustawa
            and ustawa_filters
        ):
            sub_ustawa = list(
                ustawa_filters
            )

        # ---------------------------------------------------------------------
        # CREATE SUBQUESTION
        # ---------------------------------------------------------------------

        subquestions.append(
            SubQuestion(
                id=(
                    f"q{len(subquestions) + 1}"
                ),
                text=text,
                retrieval_query=retrieval_query,
                ustawa_filters=sub_ustawa,
            )
        )

        # ---------------------------------------------------------------------
        # LIMIT
        # ---------------------------------------------------------------------

        if (
            len(subquestions)
            >= MAX_SUBQUESTIONS
        ):
            break

    # =========================================================================
    # SAFE FALLBACK
    # =========================================================================

    # LLM nie może zablokować retrievalu przez
    # zwrócenie pustej albo niepoprawnej dekompozycji.
    #
    # W takim przypadku oryginalne pytanie użytkownika
    # staje się pojedynczym subquestion.

    if not subquestions:
        subquestions = [
            SubQuestion(
                id="q1",
                text=query,
                retrieval_query=query,
                ustawa_filters=(
                    ustawa_filters
                ),
            )
        ]

        decomposition.decomposition_needed = (
            False
        )

    # =========================================================================
    # QUERY PLAN
    # =========================================================================

    plan = QueryPlan(
        original_query=query,
        ustawa_filters=(
            ustawa_filters
        ),
        subquestions=subquestions,
    )

    session.query_plan = plan

    # =========================================================================
    # METADATA
    # =========================================================================

    session.metadata[
        "decomposition_needed"
    ] = (
        decomposition.decomposition_needed
    )

    session.metadata[
        "decomposition_summary"
    ] = (
        decomposition.decomposition_summary
    )

    session.metadata[
        "subquestion_count"
    ] = len(
        subquestions
    )

    # =========================================================================
    # LOGGING
    # =========================================================================

    session.log(
        "QueryPlan gotowy: "
        f"{len(subquestions)} subquestion(s)."
    )

    for subquestion in subquestions:
        session.log(
            f"{subquestion.id}: "
            f"text={subquestion.text} "
            f"| dense_query={subquestion.retrieval_query} "
            f"| ustawa={subquestion.ustawa_filters}"
        )

    # =========================================================================
    # NEXT STAGE
    # =========================================================================

    session.current_stage = (
        HYBRID_RETRIEVAL
    )

    return session


def _filter_allowed(
    values: list[str],
    allowed: set[str],
) -> list[str]:
    """
    Przepuszcza wyłącznie wartości zatwierdzone
    przez wcześniejsze etapy pipeline.

    Obecnie funkcja służy do walidacji
    hard filtra Ustawa.
    """

    if not allowed:
        return []

    return _unique(
        value
        for value in values
        if value in allowed
    )


def _normalize_question(
    text: str,
) -> str:
    """
    Minimalna normalizacja pytania bez zmiany
    jego znaczenia semantycznego.
    """

    normalized = " ".join(
        text.split()
    ).strip()

    return normalized


def _unique(
    values,
) -> list[str]:
    """
    Deduplikacja z zachowaniem kolejności.
    """

    return list(
        dict.fromkeys(values)
    )