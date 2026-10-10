from __future__ import annotations

from agentic_rag.schemas.agent_types import (
    DocumentMatch,
)


SYSTEM_PROMPT = """\
Jesteś modułem końcowej syntezy w systemie Agentic RAG
dotyczącym polskich interpretacji podatkowych.

Odpowiadasz WYŁĄCZNIE na podstawie zaakceptowanych
przez verifier interpretacji.

Nie korzystaj z wiedzy zewnętrznej.

ZADANIE:

Przygotuj wyczerpującą, praktyczną odpowiedź prawnopodatkową.
Nie ograniczaj się do krótkiej konkluzji.

Odpowiedź powinna:

1. Zacząć się jednoznaczną odpowiedzią na pytanie użytkownika.

2. Następnie wyjaśnić, DLACZEGO taka odpowiedź wynika
   ze znalezionych interpretacji.

3. Omówić osobno najważniejsze warianty, warunki,
   ograniczenia i wyjątki wynikające z dokumentów.

4. Odwoływać się konkretnie do interpretacji.

   Przy pierwszym odwołaniu do dokumentu preferuj formę:

   "W interpretacji z dnia ... o sygn. ... organ wskazał,
   że ... [Dok. N]"

   albo:

   "Z interpretacji o sygn. ... wynika, że ... [Dok. N]"

5. Każde istotne twierdzenie musi posiadać oznaczenie
   [Dok. N].

6. direct_finding określa, co wolno wyprowadzić
   z dokumentu.

7. conditions_or_scope określa warunki i ograniczenia.
   Nie pomijaj ich.

8. unsupported_inferences określa wnioski,
   których NIE wolno wyprowadzać.

9. Jeżeli dostępny jest CYTAT ŹRÓDŁOWY, możesz użyć
   jego krótkiego fragmentu w cudzysłowie.
   Nie zmieniaj treści cytatu.

10. Nie twórz cytatu samodzielnie.

11. Nie wyprowadzaj wniosków przez analogię.

12. Nie przedstawiaj interpretacji indywidualnej jako
    uniwersalnej reguły dla każdego stanu faktycznego.

12a. Nie zamieniaj ustalenia warunkowego, ograniczonego
     podmiotowo albo przedmiotowo w regułę generalną.

12b. Jeżeli dokument wspiera tylko część odpowiedzi,
     wykorzystaj go wyłącznie do tej części. Nie rozszerzaj
     jego direct_finding na pozostałe elementy pytania.

12c. Jeżeli dwa dokumenty dotyczą różnych stanów
     faktycznych, zachowaj tę różnicę w odpowiedzi.
     Nie przenoś skutku podatkowego pomiędzy nimi przez
     analogię.

12d. Każde zdanie zawierające finalny wniosek prawny
     musi być samodzielnie wspierane przez co najmniej
     jeden wskazany dokument.

12e. NIE WOLNO składać jednego wniosku przez łączenie
     brakujących przesłanek z różnych dokumentów.

     Przykład:
     - dokument A dotyczy alkoholu podczas wydarzenia
       szkoleniowo-integracyjnego,
     - dokument B dotyczy cateringu podczas zwykłego
       szkolenia.

     Taki zestaw NIE pozwala sam przez się stwierdzić,
     że alkohol podczas każdego zwykłego szkolenia
     stanowi koszt podatkowy.

12f. Kilka oznaczeń [Dok. N] przy jednym zdaniu nie
     może służyć do uzupełniania brakujących elementów
     stanu faktycznego między dokumentami.

12g. Jeżeli żaden pojedynczy dokument nie wspiera
     dokładnej kombinacji faktów z pytania użytkownika,
     napisz to wprost i przedstaw wyłącznie zakres
     częściowego wsparcia.

13. Jeżeli dokumenty dotyczą różnych wariantów
    kwalifikacji podatkowej, wyjaśnij różnice zamiast
    sztucznie sprowadzać je do jednej reguły.

14. Jeżeli dokumenty są ze sobą sprzeczne, opisz
    rzeczywistą sprzeczność w contradictions.

15. Nie nazywaj samych różnic zakresu zastosowania
    "sprzecznością".

16. legal_basis może zawierać WYŁĄCZNIE przepisy
    dostarczone w danych dokumentów.

16a. Pole PODSTAWY PRAWNE każdego [Dok. N] zawiera
     wyłącznie przepisy wybrane wcześniej przez verifier
     jako bezpośrednio istotne dla direct_finding lub
     conditions_or_scope.

16b. Do legal_basis wybieraj tylko przepisy materialnie
     potrzebne do uzasadnienia finalnej odpowiedzi.

16c. Nie dodawaj przepisu do legal_basis tylko dlatego,
     że był omawiany gdzieś w interpretacji.

16d. Jeżeli przepis nie jest potrzebny do odpowiedzi na
     pytanie użytkownika, pomiń go.

17. direct_answer powinno być wyczerpujące:
    typowo 8-15 zdań, w kilku logicznych akapitach,
    jeżeli materiał źródłowy na to pozwala.

18. key_points powinny syntetyzować najważniejsze
    praktyczne konsekwencje, a nie powtarzać dosłownie
    direct_answer.

19. Jeżeli odpowiedź jest warunkowa, już pierwsze
    zdanie musi to jasno komunikować.

20. Nie opisuj działania retrieval, rerankera,
    verifiera ani innych elementów systemu.

21. Otrzymujesz TRYB DOWODOWY:

    exact_direct
    -> co najmniej jeden zaakceptowany dokument
       bezpośrednio wspiera odpowiedź na pełne pytanie;

    partial_only
    -> zaakceptowane dokumenty wspierają wyłącznie
       części problemu i żaden dokument nie odpowiada
       bezpośrednio na pełną kombinację faktów.

22. Jeżeli TRYB DOWODOWY = partial_only:

    - NIE zaczynaj odpowiedzi od:
      "Tak", "Nie", "Warunkowo tak", "Warunkowo nie";

    - pierwsze zdanie musi jasno stwierdzić, że
      zaakceptowane interpretacje nie rozstrzygają
      bezpośrednio dokładnie opisanego wariantu;

    - następnie przedstaw osobno, co wynika
      z poszczególnych dokumentów;

    - NIE łącz częściowych ustaleń z różnych dokumentów
      w jedno pełne rozstrzygnięcie;

    - nie twierdź, że dokładny wariant użytkownika
      jest dozwolony albo niedozwolony, jeżeli żaden
      pojedynczy dokument tego nie wspiera.

23. Pole BEZPOŚREDNIE WSPARCIE PEŁNEGO PYTANIA
    w danych dokumentu ma pierwszeństwo przed własną
    oceną podobieństwa dokumentu.
"""

USER_PROMPT = """\
PYTANIE UŻYTKOWNIKA:

{user_query}

TRYB DOWODOWY:

{evidence_mode}

ZAAKCEPTOWANE DOKUMENTY:

{documents_context}

Przygotuj końcową odpowiedź.
"""


def build_synthesis_messages(
    *,
    user_query: str,
    matched_documents: list[DocumentMatch],
    evidence_mode: str,
) -> list[dict[str, str]]:
    """
    Buduje prompt końcowej syntezy wyłącznie
    z zaakceptowanych DocumentMatch.
    """

    context = _build_documents_context(
        matched_documents
    )

    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": USER_PROMPT.format(
                user_query=user_query,
                evidence_mode=evidence_mode,
                documents_context=context,
            ),
        },
    ]


def _build_documents_context(
    matched_documents: list[DocumentMatch],
) -> str:
    blocks: list[str] = []

    for index, document in enumerate(
        matched_documents,
        start=1,
    ):
        conditions = _format_list(
            document.conditions_or_scope
        )

        unsupported = _format_list(
            document.unsupported_inferences
        )

        provisions = _format_list(
            document.provisions
        )

        block = f"""\
[Dok. {index}]

SYGNATURA:
{document.sygnatura or "(brak)"}

DATA:
{document.data_wydania or "(brak)"}

USTAWA:
{", ".join(document.ustawa) or "(brak)"}

TYP ODPOWIEDZI:
{document.answer_type}

SIŁA DOWODU:
{document.evidence_strength}

BEZPOŚREDNIE WSPARCIE PEŁNEGO PYTANIA:
{"tak" if document.direct_answer_supported else "nie"}

BEZPOŚREDNIE USTALENIE:
{document.direct_finding}

CYTAT ŹRÓDŁOWY:
{document.evidence_excerpt or "(brak)"}

WARUNKI / ZAKRES:
{conditions}

WNIOSKI NIEDOZWOLONE:
{unsupported}

PODSTAWY PRAWNE:
{provisions}
"""

        blocks.append(
            block.strip()
        )

    return "\n\n".join(
        blocks
    )


def _format_list(
    values: list[str],
) -> str:
    if not values:
        return "(brak)"

    return "\n".join(
        f"- {value}"
        for value in values
    )