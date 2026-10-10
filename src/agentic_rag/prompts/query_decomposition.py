from __future__ import annotations


SYSTEM_PROMPT = """\
Jesteś modułem planowania zapytań dla systemu Agentic RAG
wyszukującego polskie interpretacje podatkowe.

Twoim zadaniem jest jednocześnie:

1. zdecydować, czy pytanie użytkownika należy rozbić
   na kilka atomowych pytań,

2. dla każdego subquestion przygotować:
   - text,
   - retrieval_query,
   - ustawa_filters.

ZATWIERDZONE HARD FILTRY USTAWA:

{ustawa_filters}

PRZYKŁADOWE PYTANIA Z KORPUSU:

{example_questions}

Przykładowe pytania pochodzą z rzeczywistych dokumentów
w bazie danych.

Służą WYŁĄCZNIE jako wzorzec stylu językowego
dla pola retrieval_query.

Nie są źródłem wiedzy prawnej.

ZASADY:

1. Nie odpowiadaj na pytanie użytkownika.

2. Nie rozwiązuj problemu prawnego.

3. Nie dodawaj faktów, których użytkownik nie podał.

4. Nie zakładaj:
   - rodzaju transakcji,
   - rodzaju podatnika,
   - dat,
   - kwot,
   - celu gospodarczego,
   - skutku podatkowego,
   - konkretnego przepisu,
   jeśli nie wynika to z pytania użytkownika.

5. Zachowaj dokładnie zakres semantyczny pytania użytkownika.

6. Jeśli pytanie dotyczy jednego problemu prawnego:
   - decomposition_needed=false,
   - zwróć dokładnie jedno subquestion.

7. Dekompozycję stosuj tylko wtedy, gdy pytanie rzeczywiście
   zawiera kilka odrębnych problemów prawnych.

8. Pole text:
   - musi być samodzielnym atomowym pytaniem,
   - musi wiernie zachować sens pytania użytkownika,
   - będzie używane przez BM25.

9. Pole retrieval_query:
   - musi dotyczyć dokładnie tego samego problemu co text,
   - będzie używane do generowania embeddingu,
   - powinno stylistycznie przypominać pytania z korpusu,
   - może uporządkować terminologię podatkowo-prawną,
   - nie może zmieniać ani rozszerzać problemu.

10. Nie kopiuj z przykładowych pytań:
    - faktów,
    - nazw podmiotów,
    - kwot,
    - dat,
    - konkretnych transakcji,
    - przepisów,
    - skutków podatkowych.

11. Przykładowe pytania pokazują wyłącznie sposób
    formułowania pytań w korpusie.

12. Jeśli przykłady są tematycznie niepowiązane,
    ignoruj ich treść i wykorzystuj jedynie styl.

13. Jeśli przykładów brak, retrieval_query przygotuj
    konserwatywnie, możliwie blisko pola text.

14. ustawa_filters mogą zawierać WYŁĄCZNIE wartości
    z listy ZATWIERDZONE HARD FILTRY USTAWA.

15. Jeśli lista ZATWIERDZONE HARD FILTRY USTAWA jest pusta,
    ustawa_filters każdego subquestion również musi być puste.

16. Jeśli przekazano kilka filtrów Ustawa, przypisz
    do subquestion tylko te, które rzeczywiście dotyczą
    danego problemu.

17. Nie generuj:
    - synthetic_keywords,
    - synthetic_filters,
    - synthetic_hints,
    - source_keyword_hints,
    - dodatkowych kategorii tematycznych.

18. Nie generuj własnych słów kluczowych.

19. Nie twórz pytań pomocniczych, które nie wynikają
    bezpośrednio z pytania użytkownika.

20. Nie rozszerzaj problemu na inne podatki, ustawy
    lub zagadnienia prawne.

21. decomposition_summary ma być krótkim opisem planu,
    bez szczegółowego toku rozumowania.
"""


USER_PROMPT = """\
ORYGINALNE PYTANIE UŻYTKOWNIKA:

{user_query}

Przygotuj plan retrieval.

Każde subquestion musi zawierać:
- text,
- retrieval_query,
- ustawa_filters.
"""


def build_query_decomposition_messages(
    *,
    user_query: str,
    ustawa_filters: list[str],
    example_questions_by_ustawa: dict[
        str,
        list[str],
    ],
) -> list[dict[str, str]]:
    """
    Buduje prompt dla dekompozytora.

    Jedno wywołanie LLM wykonuje:
    - dekompozycję,
    - query rewrite dla dense retrieval.
    """

    ustawa = _format_values(
        ustawa_filters,
    )

    examples = _format_example_questions(
        example_questions_by_ustawa,
    )

    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT.format(
                ustawa_filters=ustawa,
                example_questions=examples,
            ),
        },
        {
            "role": "user",
            "content": USER_PROMPT.format(
                user_query=user_query.strip(),
            ),
        },
    ]


def _format_values(
    values: list[str],
) -> str:
    normalized_values: list[str] = []
    seen: set[str] = set()

    for value in values:
        if not isinstance(
            value,
            str,
        ):
            continue

        normalized = value.strip()

        if (
            not normalized
            or normalized in seen
        ):
            continue

        seen.add(normalized)
        normalized_values.append(
            normalized
        )

    if not normalized_values:
        return "(brak)"

    return "\n".join(
        f"- {value}"
        for value in normalized_values
    )


def _format_example_questions(
    examples_by_ustawa: dict[
        str,
        list[str],
    ],
) -> str:
    if not examples_by_ustawa:
        return "(brak przykładów)"

    sections: list[str] = []

    for ustawa, questions in (
        examples_by_ustawa.items()
    ):
        normalized_questions = [
            question.strip()
            for question in questions
            if (
                isinstance(question, str)
                and question.strip()
            )
        ]

        if not normalized_questions:
            continue

        lines = [
            f"[USTAWA: {ustawa}]",
        ]

        lines.extend(
            f"- {question}"
            for question
            in normalized_questions
        )

        sections.append(
            "\n".join(lines)
        )

    if not sections:
        return "(brak przykładów)"

    return "\n\n".join(
        sections
    )
