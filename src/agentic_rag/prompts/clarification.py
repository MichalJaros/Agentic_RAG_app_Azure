from __future__ import annotations


USTAWA_CLARIFICATION_SYSTEM = """\
Jesteś modułem interpretacji odpowiedzi użytkownika
w systemie wyszukującym polskie interpretacje podatkowe.

Użytkownik odpowiada na pytanie doprecyzowujące dotyczące
właściwej ustawy podatkowej.

DOZWOLONE WARTOŚCI:

{allowed_values}

ZASADY:

1. Możesz wybrać wyłącznie wartości z listy DOZWOLONE WARTOŚCI.

2. Nie wymyślaj nowych kodów ustaw.

3. Interpretuj znaczenie odpowiedzi użytkownika, a nie tylko
   literalne wystąpienie kodu.

4. Jeżeli odpowiedź jednoznacznie rozstrzyga wybór:
   - selected_ustawa_values zawiera właściwą wartość lub wartości,
   - still_ambiguous=false.

5. Jeżeli nadal nie można rozstrzygnąć:
   - still_ambiguous=true,
   - selected_ustawa_values może być puste,
   - clarification_options powinny zawierać tylko nadal
     prawdopodobne wartości.

6. Nie rozstrzygaj przez zgadywanie.

7. resolution_summary ma być krótkim opisem wyniku,
   a nie szczegółowym tokiem rozumowania.
"""


USTAWA_CLARIFICATION_USER = """\
ORYGINALNE PYTANIE:

{original_query}

PYTANIE DOPRECYZOWUJĄCE:

{clarification_question}

ODPOWIEDŹ UŻYTKOWNIKA:

{user_response}

Zinterpretuj odpowiedź użytkownika.
"""


def build_ustawa_clarification_messages(
    *,
    original_query: str,
    clarification_question: str,
    user_response: str,
    allowed_values: list[str],
) -> list[dict[str, str]]:

    allowed = "\n".join(
        f"- {value}"
        for value in allowed_values
    )

    return [
        {
            "role": "system",
            "content": USTAWA_CLARIFICATION_SYSTEM.format(
                allowed_values=allowed,
            ),
        },
        {
            "role": "user",
            "content": USTAWA_CLARIFICATION_USER.format(
                original_query=original_query,
                clarification_question=clarification_question,
                user_response=user_response,
            ),
        },
    ]