"""The authority records behind the names an answer uses.

A name on a page that linking matched to Wikidata, VIAF or GeoNames is given to
the chat model with the record's ids, but the reader saw none of it: an answer
said "Charlemagne" and nothing under it said which record that was. Every
answer now carries ``authorities``: one entry per matched name of the page that
the answer itself uses, with the ids a reader can follow.

Only names the answer writes are listed, by the record's own name or by the
spelling on the page. The list says what the page's names were matched to; it
does not claim the model read the record.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable, Sequence

# What a reader can open: an id that is not of this shape is left out, so the
# workspace never builds a link from free text.
_ID_SHAPES = {
    "wikidata_qid": re.compile(r"Q[1-9]\d{0,11}"),
    "viaf_id": re.compile(r"[1-9]\d{0,24}"),
    "geonames_id": re.compile(r"[1-9]\d{0,11}"),
}
# A two-letter spelling ("li", "de") is found in any answer.
_MIN_NAME_CHARS = 3
MAX_AUTHORITIES = 12


def _fold(text: str) -> str:
    """Lower case without accents, so "Hélène" in an answer finds "Helene" on the page."""
    decomposed = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(char for char in decomposed if not unicodedata.combining(char)).casefold()


def authority_records(link_rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """One record per linked entity of a run that has an id to follow, with the spellings it was matched from.

    *link_rows* are the rows of ``pipeline_db.list_mention_links_for_run``.
    """
    records: dict[str, dict[str, Any]] = {}
    for row in link_rows:
        if str(row.get("link_status") or "").lower() != "linked":
            continue
        ids = {
            key: value
            for key, shape in _ID_SHAPES.items()
            if (value := str(row.get(key) or "").strip()) and shape.fullmatch(value)
        }
        if not ids:
            continue
        surface = str(row.get("surface") or "").strip()
        name = str(row.get("canonical_label") or "").strip() or surface
        if not name:
            continue
        key = str(row.get("entity_id") or "").strip() or "|".join(f"{k}={v}" for k, v in sorted(ids.items()))
        record = records.setdefault(
            key,
            {"name": name, "type": str(row.get("entity_type") or row.get("ent_type") or "").strip().lower(), "surfaces": [], **ids},
        )
        if surface and surface not in record["surfaces"]:
            record["surfaces"].append(surface)
    return list(records.values())


def _written(term: str, folded_answer: str) -> bool:
    folded = _fold(term).strip()
    if len(folded) < _MIN_NAME_CHARS:
        return False
    return re.search(rf"(?<!\w){re.escape(folded)}(?!\w)", folded_answer) is not None


def authorities_named(answer: str, records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The *records* whose name, or whose spelling on the page, the *answer* writes, in the order given.

    Each entry has ``name``, ``type`` and its ids; ``as_written`` is the page's
    spelling when the answer uses that and not the record's name.
    """
    folded_answer = _fold(answer)
    if not folded_answer.strip():
        return []
    named: list[dict[str, Any]] = []
    for record in records:
        entry = {key: value for key, value in record.items() if key != "surfaces"}
        if not _written(record.get("name", ""), folded_answer):
            spelling = next((surface for surface in record.get("surfaces", []) if _written(surface, folded_answer)), None)
            if spelling is None:
                continue
            entry["as_written"] = spelling
        named.append(entry)
        if len(named) == MAX_AUTHORITIES:
            break
    return named
