"""Which lines of the page a citation in an answer points at.

An evidence label stands for a block of the page, and overlapping passages are
merged into one block (:func:`rag_store.format_evidence_blocks`). On a page of
28 lines every passage retrieved overlapped the next, so the answer's "[1]"
stood for lines 1 to 28: following a citation lit the whole page (seen on the
public site, 2026-12-01).

An answer usually quotes the words it relies on, in the source's own
language, just before the label. Those words can be found in the block, and
the lines they are on are what the citation points at. Nothing is asked of
the model and its prompt is unchanged: the quotes of the sentence a citation
closes are looked up in the block the label stands for.

A citation is narrowed only when a quote is found: word for word, or, for a
quote of several words, nearly so (a model may resolve an abbreviation or
join a word broken at the line's end). An English rendering in quotes matches
nothing and changes nothing; a citation with no quote found keeps its block.
A wrong pointer is worse than a wide one, so a short quote that occurs in
several places is left out.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher
from typing import Any

# A citation in an answer: [1], [2][3] or [1, 4] (the same as chat_ai._CITATION_RE).
_CITATION_RE = re.compile(r"\[(\d{1,3}(?:\s*[,;]\s*\d{1,3})*)\]")
# Quoted or emphasised words: "...", curly and angle quotes, *...* and **...**.
_QUOTE_RE = re.compile(
    r"\"([^\"\n]{2,400})\"|“([^”\n]{2,400})”|«([^»\n]{2,400})»|‘([^’\n]{2,400})’"
    r"|(?<![\w*])\*{1,2}([^*\n]{2,400})\*{1,2}(?![\w*])"
)
# A quote of several words may differ a little from the page (see the module docstring).
_NEAR = 0.85
# How much better the best near match must be than the next, to be the one meant.
_NEAR_MARGIN = 0.05
# A quote of one word must be at least this long, and a quote found in more
# places than this says nothing about where the answer comes from.
_ONE_WORD_MIN = 5
_MAX_PLACES = 2


def _words(text: str) -> list[str]:
    """*text* as comparable words: case, accents and punctuation set aside, letters of any script kept."""
    plain = "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)).casefold()
    return ["".join(ch for ch in word if ch.isalnum()) for word in re.split(r"[^\w]+", plain) if any(ch.isalnum() for ch in word)]


def _quotes(context: str) -> list[list[str]]:
    quotes = []
    for match in _QUOTE_RE.finditer(context):
        words = _words(next(group for group in match.groups() if group is not None))
        if len(words) >= 2 or (len(words) == 1 and len(words[0]) >= _ONE_WORD_MIN):
            quotes.append(words)
    return quotes


def _lines_of_quote(quote: list[str], block: list[tuple[str, int]]) -> set[int]:
    """The lines of *block* (its words, each with its line number) that hold *quote*, or none."""
    size = len(quote)
    words = [word for word, _ in block]
    exact = [at for at in range(len(words) - size + 1) if words[at : at + size] == quote]
    if exact:
        if len(exact) > _MAX_PLACES:
            return set()
        return {block[at + offset][1] for at in exact for offset in range(size)}
    if size < 3:
        return set()
    wanted = "".join(quote)
    scored: list[tuple[float, int, int]] = []
    for length in (size - 1, size, size + 1):
        if length < 2:
            continue
        for at in range(len(words) - length + 1):
            ratio = SequenceMatcher(None, wanted, "".join(words[at : at + length]), autojunk=False).ratio()
            if ratio >= _NEAR:
                scored.append((ratio, at, length))
    if not scored:
        return set()
    best = max(scored)
    # Another place nearly as good, away from the best one: the quote does not say which is meant.
    for ratio, at, length in scored:
        apart = at + length <= best[1] or best[1] + best[2] <= at
        if apart and ratio > best[0] - _NEAR_MARGIN:
            return set()
    return {block[best[1] + offset][1] for offset in range(best[2])}


def _ranges(lines: set[int]) -> list[list[int]]:
    ranges: list[list[int]] = []
    for line in sorted(lines):
        if ranges and line == ranges[-1][1] + 1:
            ranges[-1][1] = line
        else:
            ranges.append([line, line])
    return ranges


def citation_lines(answer: str, sources: Sequence[Mapping[str, Any]], run_texts: Mapping[str, str]) -> list[dict[str, Any]]:
    """One entry for each label an answer cites, in the order they appear: ``{"label": "1"}``.

    An entry also has ``lines``, the page lines it points at as ``[first, last]``
    pairs (1-based), when the sentence the citation closes quotes words found
    in the block the label stands for, and they are fewer than the block's own
    lines. Without ``lines`` the citation stands for its whole block, as the
    source's ``line_start`` and ``line_end`` say.
    """
    by_label = {str(source.get("label")): source for source in sources}
    blocks: dict[str, list[tuple[str, int]]] = {}
    entries: list[dict[str, Any]] = []
    answer = str(answer or "")
    previous_end = 0
    for match in _CITATION_RE.finditer(answer):
        # The sentence this citation closes: back to the citation before it, or the start of the line.
        start = max(previous_end, answer.rfind("\n", 0, match.start()) + 1)
        quotes = _quotes(answer[start : match.start()])
        previous_end = match.end()
        for label in (part.strip() for part in re.split(r"[,;]", match.group(1))):
            entry: dict[str, Any] = {"label": label}
            entries.append(entry)
            source = by_label.get(label)
            if not quotes or source is None or "line_start" not in source or "line_end" not in source:
                continue
            first, last = int(source["line_start"]), int(source["line_end"])
            if label not in blocks:
                page = str(run_texts.get(str(source.get("run_id") or "")) or "").split("\n")
                blocks[label] = [(word, number) for number in range(first, last + 1) if number <= len(page) for word in _words(page[number - 1])]
            found: set[int] = set()
            for quote in quotes:
                found |= _lines_of_quote(quote, blocks[label])
            if found and len(found) < last - first + 1:
                entry["lines"] = _ranges(found)
    return entries
