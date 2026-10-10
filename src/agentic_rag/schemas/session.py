from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentic_rag.config import (
    FULL_LOGS_ENABLED,
    LOGS_DIR,
)
from agentic_rag.schemas.agent_types import (
    DocumentMatch,
    RAGAnswer,
)
from agentic_rag.schemas.query import (
    QueryAnalysis,
)
from agentic_rag.schemas.retrieval import (
    DocumentCandidate,
    EvidenceCheck,
    QueryPlan,
    RerankedDocument,
    SourceDocument,
    VerificationResult,
)


# =============================================================================
# CONVERSATION
# =============================================================================


class ConversationTurn(BaseModel):
    """
    Jedna wiadomość w dialogu użytkownik ↔ agent.
    """

    role: Literal[
        "user",
        "assistant",
    ]

    content: str

    stage: str

    timestamp: datetime = Field(
        default_factory=datetime.now,
    )


# =============================================================================
# SESSION STATE
# =============================================================================


class SessionState(BaseModel):
    """
    Pełna pamięć robocza jednej sesji Agentic RAG.

    Ten model jest kontraktem między:
    - analizą pytania,
    - clarification,
    - retrieval,
    - rerankerem,
    - verifierem,
    - syntezą.
    """

    # =========================================================================
    # INPUT
    # =========================================================================

    user_query: str

    # =========================================================================
    # SESSION / TIME
    # =========================================================================

    session_id: str = Field(
        default_factory=lambda: datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        ),
    )

    started_at: datetime = Field(
        default_factory=datetime.now,
    )

    # =========================================================================
    # AGENT STATE
    # =========================================================================

    current_stage: str = "query_analysis"

    finished: bool = False

    error: str | None = None

    # =========================================================================
    # CONVERSATION / CLARIFICATION
    # =========================================================================

    awaiting_clarification: bool = False

    clarification_round: int = 0

    clarification_exhausted: bool = False

    conversation_history: list[ConversationTurn] = Field(
        default_factory=list,
    )

    # =========================================================================
    # QUERY ANALYSIS
    # =========================================================================

    query_analysis: QueryAnalysis | None = None


    # =========================================================================
    # QUERY PLANNING
    # =========================================================================

    query_plan: QueryPlan | None = None

    # =========================================================================
    # RETRIEVAL
    # =========================================================================

    retrieval_candidates: list[DocumentCandidate] = Field(
        default_factory=list,
    )

    # =========================================================================
    # RERANKING
    # =========================================================================

    reranked_documents: list[RerankedDocument] = Field(
        default_factory=list,
    )

    # =========================================================================
    # FULL DOCUMENTS
    # =========================================================================

    source_documents: list[SourceDocument] = Field(
        default_factory=list,
    )

    # =========================================================================
    # VERIFICATION
    # =========================================================================

    evidence_checks: list[EvidenceCheck] = Field(
        default_factory=list,
    )

    verification_results: list[VerificationResult] = Field(
        default_factory=list,
    )

    matched_documents: list[DocumentMatch] = Field(
        default_factory=list,
    )

    # =========================================================================
    # FINAL ANSWER
    # =========================================================================

    final_answer: RAGAnswer | None = None

    # =========================================================================
    # DEBUG / OBSERVABILITY
    # =========================================================================

    metadata: dict[str, Any] = Field(
        default_factory=dict,
    )

    logs: list[str] = Field(
        default_factory=list,
    )

    # =========================================================================
    # LOGGING
    # =========================================================================

    def log(
        self,
        message: str,
    ) -> None:
        """
        Zapisuje czytelny log tekstowy:

        - w pamięci sesji,
        - opcjonalnie do pliku .log.
        """

        timestamp = datetime.now()

        line = (
            f"[{timestamp:%Y-%m-%d %H:%M:%S.%f}] "
            f"[{self.current_stage}] "
            f"{message}"
        )

        self.logs.append(
            line
        )

        if not FULL_LOGS_ENABLED:
            return

        LOGS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        path = (
            LOGS_DIR
            / f"session_{self.session_id}.log"
        )

        with path.open(
            "a",
            encoding="utf-8",
        ) as file:
            file.write(
                line + "\n"
            )

    def log_event(
        self,
        event: str,
        data: Any,
    ) -> None:
        """
        Zapisuje pełną telemetrię strukturalną
        do pliku JSONL.

        Każda linia pliku jest osobnym
        poprawnym obiektem JSON.
        """

        if not FULL_LOGS_ENABLED:
            return

        LOGS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        path = (
            LOGS_DIR
            / f"session_{self.session_id}.jsonl"
        )

        record = {
            "timestamp": (
                datetime.now().isoformat()
            ),
            "session_id": (
                self.session_id
            ),
            "stage": (
                self.current_stage
            ),
            "event": event,
            "data": _json_safe_log_value(
                data
            ),
        }

        with path.open(
            "a",
            encoding="utf-8",
        ) as file:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )

    # =========================================================================
    # CONVERSATION HELPERS
    # =========================================================================

    def add_user_message(
        self,
        content: str,
        *,
        stage: str | None = None,
    ) -> None:
        self.conversation_history.append(
            ConversationTurn(
                role="user",
                content=content,
                stage=(
                    stage
                    or self.current_stage
                ),
            )
        )

    def add_assistant_message(
        self,
        content: str,
        *,
        stage: str | None = None,
    ) -> None:
        self.conversation_history.append(
            ConversationTurn(
                role="assistant",
                content=content,
                stage=(
                    stage
                    or self.current_stage
                ),
            )
        )


# =============================================================================
# LOG SERIALIZATION
# =============================================================================


def _json_safe_log_value(
    value: Any,
) -> Any:
    """
    Konwertuje obiekty runtime na wartości,
    które można bezpiecznie zapisać jako JSON.
    """

    if isinstance(
        value,
        BaseModel,
    ):
        return _json_safe_log_value(
            value.model_dump()
        )

    if isinstance(
        value,
        dict,
    ):
        return {
            str(key): _json_safe_log_value(
                item
            )
            for key, item
            in value.items()
        }

    if isinstance(
        value,
        (list, tuple),
    ):
        return [
            _json_safe_log_value(
                item
            )
            for item in value
        ]

    if isinstance(
        value,
        datetime,
    ):
        return value.isoformat()

    if isinstance(
        value,
        Path,
    ):
        return str(
            value
        )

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