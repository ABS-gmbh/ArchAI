"""An answer says which authority records the names it uses were matched to.

Linking matches a name on the page to Wikidata, VIAF or GeoNames, and the chat
model is shown the record's ids, but nothing under the answer told the reader
which record "Charlemagne" was. Every answer now carries ``authorities``: the
matched names of the page that the answer itself writes, with ids of a shape a
link can be built from.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.config import settings
from app.services import chat_ai
from app.services.answer_authorities import MAX_AUTHORITIES, authorities_named, authority_records
from app.services.rag_store import RetrievalResult
from tests.test_chat_api import _FakeClient, _FakeStreamClient


def _link(surface: str, label: str, entity_id: str, status: str = "linked", **ids: str) -> dict[str, Any]:
    return {"link_status": status, "surface": surface, "canonical_label": label, "entity_id": entity_id, "entity_type": "Person", **ids}


LINKS = [
    _link("Caldus", "Charlemagne", "e1", wikidata_qid="Q3044", viaf_id="88924203"),
    _link("Charle", "Charlemagne", "e1", wikidata_qid="Q3044", viaf_id="88924203"),
    _link("Ais", "Aachen", "e2", geonames_id="3247449"),
    _link("Rollant", "Roland", "e3", status="unresolved", wikidata_qid="Q207535"),
    _link("Hélène", "Helena", "e4", wikidata_qid="Q131183"),
]


def test_a_run_has_one_record_per_matched_name_with_its_spellings() -> None:
    records = authority_records(LINKS)
    assert [record["name"] for record in records] == ["Charlemagne", "Aachen", "Helena"]  # Roland was not matched
    assert records[0] == {"name": "Charlemagne", "type": "person", "surfaces": ["Caldus", "Charle"], "wikidata_qid": "Q3044", "viaf_id": "88924203"}
    assert records[1]["geonames_id"] == "3247449" and "wikidata_qid" not in records[1]


@pytest.mark.parametrize(
    "ids",
    [{"wikidata_qid": "https://evil.example/Q1"}, {"wikidata_qid": "Q0"}, {"viaf_id": "12/../x"}, {"geonames_id": "abc"}, {}],
)
def test_a_record_without_an_id_of_the_right_shape_is_left_out(ids: dict[str, str]) -> None:
    """The workspace builds links from these ids: free text never reaches it."""
    assert authority_records([_link("Caldus", "Charlemagne", "e1", **ids)]) == []


def test_an_id_of_the_wrong_shape_does_not_cost_the_record_its_good_one() -> None:
    [record] = authority_records([_link("Caldus", "Charlemagne", "e1", wikidata_qid="Q3044", viaf_id="not a number")])
    assert record["wikidata_qid"] == "Q3044" and "viaf_id" not in record


def test_only_names_the_answer_writes_are_listed() -> None:
    records = authority_records(LINKS)
    named = authorities_named("Charlemagne held court [1].", records)
    assert named == [{"name": "Charlemagne", "type": "person", "wikidata_qid": "Q3044", "viaf_id": "88924203"}]
    assert authorities_named("The page names no one.", records) == []
    assert authorities_named("", records) == []


def test_a_name_written_as_on_the_page_is_listed_with_that_spelling() -> None:
    [named] = authorities_named('The line reads "Caldus li roys" [1].', authority_records(LINKS))
    assert named["name"] == "Charlemagne" and named["as_written"] == "Caldus"


def test_accents_and_case_do_not_hide_a_name() -> None:
    records = authority_records(LINKS)
    assert [entry["name"] for entry in authorities_named("HELENA is named.", records)] == ["Helena"]
    [by_spelling] = authorities_named("It names Helene.", records)
    assert by_spelling["as_written"] == "Hélène"


def test_a_name_inside_another_word_is_not_a_mention() -> None:
    """"Ais" is Aachen on the page; "mais" in an answer is not."""
    assert authorities_named("Mais li roys", authority_records(LINKS)) == []
    assert authorities_named("He rode to Ais.", authority_records(LINKS))[0]["name"] == "Aachen"


def test_a_two_letter_spelling_is_never_a_mention() -> None:
    records = authority_records([_link("li", "Li", "e9", wikidata_qid="Q42")])
    assert authorities_named("Caldus li roys", records) == []


def test_the_list_has_an_end() -> None:
    many = [_link(f"Name{n:02d}", f"Name{n:02d}", f"e{n}", wikidata_qid=f"Q{n + 1}") for n in range(MAX_AUTHORITIES + 5)]
    answer = " ".join(f"Name{n:02d}" for n in range(MAX_AUTHORITIES + 5))
    assert len(authorities_named(answer, authority_records(many))) == MAX_AUTHORITIES


def _setup(monkeypatch: pytest.MonkeyPatch, client: Any) -> None:
    monkeypatch.setattr(chat_ai, "_create_client", lambda: client)
    monkeypatch.setattr(settings, "chat_rag_model", "meta-llama-3.1-8b-instruct")
    monkeypatch.setattr(settings, "paleography_verification_enabled", False)
    monkeypatch.setattr("app.db.pipeline_db.list_mention_links_for_run", lambda run_id: LINKS)
    monkeypatch.setattr("app.db.pipeline_db.get_run", lambda run_id: {"ocr_text": "Caldus li roys\n"})
    monkeypatch.setattr("app.services.rag_store.retrieve_entities", lambda *a, **k: RetrievalResult(mode="dense"))
    monkeypatch.setattr("app.services.rag_store.retrieve_chunks", lambda *a, **k: RetrievalResult(mode="hybrid"))


def test_the_answer_carries_its_authorities_streamed_or_not(monkeypatch: pytest.MonkeyPatch) -> None:
    _setup(monkeypatch, _FakeClient(["meta-llama-3.1-8b-instruct"], completion_text="The king is Charlemagne."))
    result = chat_ai.create_chat_completion(messages=[{"role": "user", "content": "Who is the king?"}], context={"ocr_run_id": "run-1"})
    assert result["authorities"] == [{"name": "Charlemagne", "type": "person", "wikidata_qid": "Q3044", "viaf_id": "88924203"}]

    _setup(monkeypatch, _FakeStreamClient(["meta-llama-3.1-8b-instruct"], deltas=["He rode ", "to Ais."]))
    events = list(chat_ai.stream_chat_completion(messages=[{"role": "user", "content": "Where?"}], context={"ocr_run_id": "run-1"}))
    answer = next(event for event in events if event["type"] == "answer")
    expected = [{"name": "Aachen", "type": "person", "geonames_id": "3247449", "as_written": "Ais"}]
    assert answer["authorities"] == events[-1]["authorities"] == expected


def test_an_answer_about_no_page_has_no_authorities(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a run there are no matched names to list, whatever the answer says."""
    _setup(monkeypatch, _FakeClient(["meta-llama-3.1-8b-instruct"], completion_text="Charlemagne was crowned in 800."))
    result = chat_ai.create_chat_completion(messages=[{"role": "user", "content": "Who was Charlemagne?"}])
    assert result["authorities"] == []
