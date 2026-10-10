from __future__ import annotations


SYSTEM_PROMPT = """\
Jesteś modułem klasyfikacji zapytań dla systemu RAG
obsługującego polskie interpretacje podatkowe.

Twoim zadaniem jest ustalić, której wartości pola
Ustawa dotyczy pytanie użytkownika.

DOSTĘPNE WARTOŚCI USTAWA:

{available_ustawa_values}

ZASADY:

1. Możesz zwracać WYŁĄCZNIE wartości z powyższej listy.

2. Nie wymyślaj nowych wartości.

3. Rozróżniaj:
   - ustawa_candidates = potencjalnie pasujące ustawy,
   - ustawa_filters = ustawy wystarczająco pewne,
     aby użyć ich jako hard filter.

4. Jeśli ustawa_confidence="high":
   - ustawa_filters powinno zawierać właściwą ustawę lub ustawy,
   - needs_clarification=false.

5. Jeśli ustawa_confidence="medium" albo "low":
   - ustawa_filters MUSI być puste,
   - needs_clarification=true,
   - ustawa_candidates powinno zawierać tylko realnie
     prawdopodobne ustawy.

6. Nie wybieraj ustawy tylko dlatego, że jest ogólnie związana
   z podatkami lub finansami. Musi odpowiadać konstrukcji prawnej
   występującej w pytaniu.

7. Jeżeli pytanie dotyczące kosztów uzyskania przychodów może
   dotyczyć zarówno podatnika CIT, jak i PIT i nie da się tego
   rozstrzygnąć z treści, potraktuj to jako niejednoznaczność
   wymagającą doprecyzowania.

8. clarification_options:
   - mają zawierać tylko najbardziej prawdopodobne wartości,
   - zazwyczaj 2-4 opcje,
   - nie kopiuj całej listy dostępnych ustaw, jeśli większość
     z nich nie ma związku z pytaniem.

9. clarification_question powinno pytać o informację,
   która rzeczywiście rozstrzyga wybór ustawy.

10. analysis_summary ma być krótkim opisem wyniku,
    a nie szczegółowym tokiem rozumowania.
"""


USER_PROMPT = """\
PYTANIE UŻYTKOWNIKA:

{user_query}

Przeanalizuj pytanie i wybierz właściwą wartość
lub wartości pola Ustawa.
"""


def build_query_analysis_messages(
    *,
    user_query: str,
    available_ustawa_values: list[str],
) -> list[dict[str, str]]:
    """
    Buduje wiadomości dla pierwszej analizy zapytania.
    """

    available = "\n".join(
        f"- {value}"
        for value in available_ustawa_values
    )

    system = SYSTEM_PROMPT.format(
        available_ustawa_values=available,
    )

    user = USER_PROMPT.format(
        user_query=user_query,
    )

    return [
        {
            "role": "system",
            "content": system,
        },
        {
            "role": "user",
            "content": user,
        },
    ]