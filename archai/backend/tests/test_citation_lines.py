"""A citation points at the lines the answer quotes, not at the whole block its label stands for.

Overlapping passages are merged into one evidence block, so on a page of 28
lines "[1]" stood for lines 1 to 28 and following it lit the whole page (the
public site, 2026-12-01). The words an answer quotes before a citation are
looked up in that block. Measured on the 62 answerable questions of
eval/chat/answers.json with the default model's saved answers
(qwen3.5-397b-a17b, 2026-11-25): 113 of 174 citations narrowed, the lines a
citation lights from a median of 18 to 2, and the line that holds the answer
still lit in 62 of 62.
"""

from __future__ import annotations

from typing import Any

from app.services.citation_lines import citation_lines

# The first lines of the page read on the site, as the recogniser wrote them.
PAGE = "\n".join(
    [
        "enit qui compedes diuina potñcia soluit",
        "Ex hac uxore non erit sermo pudicus",
        "Inimicos multos habes ⁊ plures amicos",
        "Qsperat cclat differtur per omnsa secla",
        "Ppter tuũ lucrũ iram pacieris amaram",
        "Fortuna bona tibi es felix temꝑe ur̃o",
        "Generare miserum h̾edem si dera donant",
        "Inimicos multos habes ⁊ plures amicos",
    ]
)
SOURCES: list[dict[str, Any]] = [{"label": "1", "run_id": "run-1", "line_start": 1, "line_end": 8, "cited": True}]
TEXTS = {"run-1": PAGE}


def lines(answer: str, sources: list[dict[str, Any]] = SOURCES) -> list[dict[str, Any]]:
    return citation_lines(answer, sources, TEXTS)


def test_the_answer_seen_on_the_site_points_at_the_line_it_quotes() -> None:
    answer = (
        'It states: "From this wife, there will not be a chaste word" (Latin: *Ex hac uxore non erit sermo pudicus*) [1].\n\n'
        "The rest of the text consists of other aphorisms and does not mention the wife again [1]."
    )
    # The first quotes line 2 (its English rendering matches nothing); the second quotes nothing and keeps the block.
    assert lines(answer) == [{"label": "1", "lines": [[2, 2]]}, {"label": "1"}]


def test_a_quote_over_several_lines_and_two_quotes_in_one_sentence() -> None:
    # A quote that runs over the line's end, as a model writes verse ("a / b"): both lines, and only the place
    # where they follow each other (line 8 repeats the second, but not after the first).
    assert lines('The page says "Ex hac uxore non erit sermo pudicus / Inimicos multos habes" [1].') == [{"label": "1", "lines": [[2, 3]]}]
    assert lines('It promises "Fortuna bona" and warns of "iram pacieris amaram" [1].') == [{"label": "1", "lines": [[5, 6]]}]
    assert lines('It opens with "compedes diuina" and ends on "dera donant" [1].') == [{"label": "1", "lines": [[1, 1], [7, 7]]}]
    # Two words must be the page's own: "sidera donant" is not "si dera donant", and a guess is not made.
    assert lines('It ends on "sidera donant" [1].') == [{"label": "1"}]


def test_a_quote_the_model_tidied_is_still_found() -> None:
    # An abbreviation resolved and a slip of the recogniser corrected: nearly, not exactly, the page's words.
    assert lines('The text reads "Propter tuum lucrum iram pacieris amaram" [1].') == [{"label": "1", "lines": [[5, 5]]}]
    # Accents, case and punctuation do not matter.
    assert lines('It says "EX HAC UXORE, non erit sermo pudicus!" [1].') == [{"label": "1", "lines": [[2, 2]]}]


def test_what_is_not_on_the_page_changes_nothing() -> None:
    for answer in (
        "There will be no chaste word from this wife [1].",
        'The page says "From this wife there will not be a chaste word" [1].',
        'It mentions a "wife" [1].',
        'A short "non" [1].',
    ):
        assert lines(answer) == [{"label": "1"}], answer


def test_a_quote_found_in_several_places_is_shown_in_each_or_left_out() -> None:
    # Lines 3 and 8 are the same: both are what the quote can mean.
    assert lines('It says "Inimicos multos habes" [1].') == [{"label": "1", "lines": [[3, 3], [8, 8]]}]
    repeated = "\n".join(["amen dico uobis"] * 4 + ["ego sum pastor bonus"])
    sources = [{"label": "1", "run_id": "run-1", "line_start": 1, "line_end": 5}]
    assert citation_lines('He says "amen dico uobis" [1].', sources, {"run-1": repeated}) == [{"label": "1"}]


def test_each_citation_reads_its_own_sentence_and_its_own_block() -> None:
    sources = [
        {"label": "1", "run_id": "run-1", "line_start": 1, "line_end": 4},
        {"label": "2", "run_id": "run-1", "line_start": 5, "line_end": 8},
        {"label": "3", "run_id": "run-1"},  # no lines known
    ]
    answer = 'First "Ex hac uxore non erit" [1]. Then "Fortuna bona tibi" [2, 1], and at last "Generare miserum" [3][9].'
    assert lines(answer, sources) == [
        {"label": "1", "lines": [[2, 2]]},
        {"label": "2", "lines": [[6, 6]]},  # the second sentence's quote, in block 2
        {"label": "1"},                     # ...which block 1 does not hold
        {"label": "3"},
        {"label": "9"},                     # a label the answer made up
    ]


def test_a_quote_of_the_whole_block_narrows_nothing() -> None:
    sources = [{"label": "1", "run_id": "run-1", "line_start": 2, "line_end": 2}]
    assert lines('It says "Ex hac uxore non erit sermo pudicus" [1].', sources) == [{"label": "1"}]


def test_no_citation_no_entry_and_nothing_breaks_on_empty_input() -> None:
    assert lines("No citation here.") == []
    assert citation_lines("", [], {}) == []
    assert citation_lines('A "quote of words" [1].', SOURCES, {}) == [{"label": "1"}]
