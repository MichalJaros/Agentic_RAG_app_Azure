from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class QueryAnalysis(BaseModel):
    """
    Wynik pierwszej analizy zapytania użytkownika.

    Rozróżniamy:
    - candidates: ustawy potencjalnie pasujące,
    - filters: ustawy zatwierdzone jako hard filter.
    """

    original_query: str = Field(
        ...,
        description="Oryginalne pytanie użytkownika.",
    )

    ustawa_candidates: list[str] = Field(
        default_factory=list,
        description=(
            "Potencjalnie pasujące wartości pola Ustawa. "
            "Nie są jeszcze hard filtrem."
        ),
    )

    ustawa_filters: list[str] = Field(
        default_factory=list,
        description=(
            "Zatwierdzone hard filtry Ustawa. "
            "Przy automatycznej analizie mogą być ustawione "
            "wyłącznie przy confidence='high'."
        ),
    )

    ustawa_confidence: Literal[
        "high",
        "medium",
        "low",
    ] = Field(
        ...,
        description="Pewność identyfikacji ustawy.",
    )

    needs_clarification: bool = Field(
        ...,
        description=(
            "Czy przed retrieval należy uzyskać "
            "doprecyzowanie od użytkownika."
        ),
    )

    clarification_question: str | None = Field(
        default=None,
        description="Pytanie doprecyzowujące.",
    )

    clarification_options: list[str] = Field(
        default_factory=list,
        description=(
            "Najbardziej prawdopodobne wartości Ustawa, "
            "między którymi użytkownik powinien wybrać."
        ),
    )

    analysis_summary: str = Field(
        ...,
        description=(
            "Krótkie podsumowanie wyniku analizy. "
            "Bez szczegółowego toku rozumowania."
        ),
    )


class UstawaClarificationResolution(BaseModel):
    """
    Wynik interpretacji odpowiedzi użytkownika
    na pytanie doprecyzowujące dotyczące ustawy.
    """

    selected_ustawa_values: list[str] = Field(
        default_factory=list,
        description=(
            "Wartości Ustawa wynikające z odpowiedzi użytkownika. "
            "Muszą pochodzić z listy dostępnych kandydatów."
        ),
    )

    still_ambiguous: bool = Field(
        ...,
        description=(
            "True, jeśli odpowiedź użytkownika nadal nie pozwala "
            "jednoznacznie ustalić ustawy."
        ),
    )

    clarification_question: str | None = Field(
        default=None,
        description=(
            "Kolejne pytanie doprecyzowujące, jeśli odpowiedź "
            "nadal jest niejednoznaczna."
        ),
    )

    clarification_options: list[str] = Field(
        default_factory=list,
        description=(
            "Pozostałe prawdopodobne wartości Ustawa."
        ),
    )

    resolution_summary: str = Field(
        ...,
        description=(
            "Krótkie podsumowanie sposobu zinterpretowania "
            "odpowiedzi użytkownika."
        ),
    )

class UstawaClarificationResolution(BaseModel):
    """
    Interpretacja odpowiedzi użytkownika na clarification
    dotyczące pola Ustawa.
    """

    selected_ustawa_values: list[str] = Field(
        default_factory=list,
    )

    still_ambiguous: bool

    clarification_question: str | None = None

    clarification_options: list[str] = Field(
        default_factory=list,
    )

    resolution_summary: str

#     """
#     Wynik analizy synthetic_keywords.

#     synthetic_candidates:
#         kategorie potencjalnie pasujące.

#     synthetic_filters:
#         kategorie zatwierdzone jako hard filter.
#         Automatycznie tylko przy confidence='high'.

#     synthetic_hints:
#         miękkie wskazówki używane przez dalszy pipeline,
#         ale niewymuszające filtrowania dokumentów.
#     """

#     synthetic_candidates: list[str] = Field(
#         default_factory=list,
#         description=(
#             "Potencjalnie pasujące synthetic_keywords."
#         ),
#     )

#     synthetic_filters: list[str] = Field(
#         default_factory=list,
#         description=(
#             "Synthetic keywords zatwierdzone jako hard filter."
#         ),
#     )

#     synthetic_hints: list[str] = Field(
#         default_factory=list,
#         description=(
#             "Kategorie tematyczne używane jako soft signal."
#         ),
#     )

#     confidence: Literal[
#         "high",
#         "medium",
#         "low",
#     ]

#     analysis_summary: str = Field(
#         ...,
#         description=(
#             "Krótkie podsumowanie wyboru kategorii."
#         ),
#     )

class DecomposedSubQuestion(BaseModel):
    """
    Jedno atomowe pytanie zaproponowane przez LLM.

    Filtry są wyłącznie wybierane z wartości
    przekazanych do promptu. Python waliduje je
    przed stworzeniem właściwego SubQuestion.
    """

    text: str = Field(
        ...,
        min_length=3,
        description=(
            "Samodzielne pytanie wyszukiwawcze zachowujące "
            "znaczenie oryginalnego pytania użytkownika."
        ),
    )

    retrieval_query: str = Field(
        default="",
        description=(
            "Wariant pytania zoptymalizowany do dense retrieval. "
            "Musi zachowywać dokładnie ten sam problem prawny co text, "
            "ale może być zapisany stylem pytań z korpusu."
        ),
    )

    ustawa_filters: list[str] = Field(
        default_factory=list,
        description=(
            "Podzbiór zatwierdzonych hard filtrów Ustawa "
            "odpowiednich dla tego subquestion."
        ),
    )

    # synthetic_filters: list[str] = Field(
    #     default_factory=list,
    #     description=(
    #         "Podzbiór zatwierdzonych synthetic hard filters "
    #         "odpowiednich dla tego subquestion."
    #     ),
    # )

    # synthetic_hints: list[str] = Field(
    #     default_factory=list,
    #     description=(
    #         "Podzbiór synthetic soft hints odpowiednich "
    #         "dla tego subquestion."
    #     ),
    # )


class QueryDecomposition(BaseModel):
    """
    Wynik dekompozycji zapytania przez LLM.
    """

    decomposition_needed: bool = Field(
        ...,
        description=(
            "Czy oryginalne pytanie rzeczywiście wymagało "
            "podziału na kilka problemów."
        ),
    )

    subquestions: list[DecomposedSubQuestion] = Field(
        default_factory=list,
    )

    decomposition_summary: str = Field(
        ...,
        description=(
            "Krótkie podsumowanie sposobu podziału zapytania. "
            "Bez szczegółowego toku rozumowania."
        ),
    )