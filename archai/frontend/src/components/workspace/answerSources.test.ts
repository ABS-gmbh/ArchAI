import assert from "node:assert/strict";
import { describe, it } from "node:test";

import type { ChatRetrievalStatus } from "@/lib/api/chat";

import { authorityInWords, authorityLinks, isAnswerRegion, isAuthorityList, parseAuthorities, placeOnPage, regionInWords, uncitedNote } from "./answerSources";

describe("parseAuthorities", () => {
  it("keeps a name with its ids, type and spelling", () => {
    const raw = [{ name: "Charlemagne", type: "person", as_written: "Caldus", wikidata_qid: "Q3044", viaf_id: "88924203", score: 0.9 }];
    assert.deepEqual(parseAuthorities(raw), [{ name: "Charlemagne", type: "person", as_written: "Caldus", wikidata_qid: "Q3044", viaf_id: "88924203" }]);
  });

  it("leaves out an entry with no id of the right shape, and drops a bad id from a good entry", () => {
    assert.deepEqual(parseAuthorities([{ name: "X", wikidata_qid: "javascript:alert(1)" }, { name: "", wikidata_qid: "Q1" }, null, "Q1"]), []);
    assert.deepEqual(parseAuthorities([{ name: "Aachen", geonames_id: "3247449", viaf_id: "../x", wikidata_qid: "Q0" }]), [{ name: "Aachen", geonames_id: "3247449" }]);
    assert.deepEqual(parseAuthorities({ name: "Aachen" }), []);
  });

  it("is what a stored list is checked with", () => {
    assert.equal(isAuthorityList([{ name: "Aachen", geonames_id: "3247449" }]), true);
    assert.equal(isAuthorityList([{ name: "Aachen", geonames_id: "x" }]), false);
    assert.equal(isAuthorityList("Aachen"), false);
  });
});

describe("authorityLinks", () => {
  it("builds each record's address from its id alone", () => {
    assert.deepEqual(authorityLinks({ name: "Charlemagne", wikidata_qid: "Q3044", viaf_id: "88924203", geonames_id: "3247449" }), [
      { source: "Wikidata", id: "Q3044", href: "https://www.wikidata.org/wiki/Q3044" },
      { source: "VIAF", id: "88924203", href: "https://viaf.org/viaf/88924203/" },
      { source: "GeoNames", id: "3247449", href: "https://www.geonames.org/3247449" },
    ]);
  });

  it("builds nothing from an id that is not one", () => {
    assert.deepEqual(authorityLinks({ name: "X", wikidata_qid: "Q1/../../evil", viaf_id: "1?x=2" }), []);
  });
});

describe("authorityInWords", () => {
  it("says the kind of name and the page's spelling when the answer used it", () => {
    assert.equal(authorityInWords({ name: "Charlemagne" }), "Charlemagne");
    assert.equal(authorityInWords({ name: "Charlemagne", type: "person" }), "Charlemagne (person)");
    assert.equal(authorityInWords({ name: "Charlemagne", type: "person", as_written: "Caldus" }), "Charlemagne (person; written Caldus on the page)");
  });
});

describe("placeOnPage", () => {
  const page = { width: 900, height: 1200 };

  it("names the third of the page the box's middle lies in", () => {
    assert.equal(placeOnPage([20, 30, 220, 330], page), "at the top left of the page");
    assert.equal(placeOnPage([350, 500, 550, 700], page), "in the centre of the page");
    assert.equal(placeOnPage([650, 900, 880, 1180], page), "at the bottom right of the page");
    assert.equal(placeOnPage([650, 450, 880, 750], page), "at the middle right of the page");
  });

  it("says so when the box spans the page", () => {
    assert.equal(placeOnPage([20, 20, 880, 200], page), "across the top of the page");
    assert.equal(placeOnPage([20, 20, 120, 1180], page), "down the left of the page");
    assert.equal(placeOnPage([20, 20, 880, 1180], page), "over most of the page");
  });

  it("says nothing without the page's size, or for a box that is not on the page", () => {
    assert.equal(placeOnPage([20, 30, 220, 330], null), null);
    assert.equal(placeOnPage([20, 30, 2200, 330], page), null);
    assert.equal(placeOnPage([220, 30, 20, 330], page), null);
  });
});

describe("regionInWords", () => {
  it("names the kind of region and where it lies", () => {
    assert.equal(regionInWords({ label: "Illustrations", where: "at the top left of the page" }), "An illustration, at the top left of the page");
    assert.equal(regionInWords({ label: "Historiated" }), "A historiated initial");
  });
});

describe("isAnswerRegion", () => {
  const region = { pageId: "p1", label: "Illustrations", bbox: [20, 30, 220, 330], model: "gemma-4-31b-it", withPageText: true, where: "at the top left of the page" };

  it("accepts a region as the workspace stores it", () => {
    assert.equal(isAnswerRegion(region), true);
    assert.equal(isAnswerRegion({ ...region, where: undefined }), true);
  });

  it("refuses one without its box, its page or its model", () => {
    assert.equal(isAnswerRegion({ ...region, bbox: [20, 30, 220] }), false);
    assert.equal(isAnswerRegion({ ...region, bbox: [220, 30, 20, 330] }), false);
    assert.equal(isAnswerRegion({ ...region, pageId: "" }), false);
    assert.equal(isAnswerRegion({ ...region, model: 3 }), false);
    assert.equal(isAnswerRegion(null), false);
  });
});

describe("uncitedNote", () => {
  const retrieval = (patch: Partial<ChatRetrievalStatus> = {}): ChatRetrievalStatus => ({
    status: "ok", chunk_mode: "hybrid", entity_mode: "dense", chunk_hits: 3, entity_hits: 0, run_scoped: true, notes: [], verifier: "skipped", ...patch,
  });

  it("says nothing under an answer that cites a line", () => {
    assert.equal(uncitedNote(retrieval(), 1), null);
  });

  it("says nothing where no search was meant to run", () => {
    assert.equal(uncitedNote(retrieval({ status: "not_used", chunk_hits: 0, run_scoped: false }), 0), null);
    assert.equal(uncitedNote(null, 0), null);
  });

  it("does not call an uncited answer general knowledge when the model was shown the page's text", () => {
    const shown = uncitedNote(retrieval(), 0);
    assert.match(shown ?? "", /cites no line of the page/);
    assert.match(shown ?? "", /may rest on the transcription/);
    assert.equal(uncitedNote(retrieval({ chunk_hits: 0, transcript_in_context: true }), 0), shown);
  });

  it("says the answer is the model's own knowledge when it was shown nothing of the page", () => {
    const note = uncitedNote(retrieval({ status: "no_searchable_run", chunk_hits: 0, chunk_mode: "none", run_scoped: false }), 0);
    assert.match(note ?? "", /shown no text of this page/);
    assert.match(note ?? "", /general knowledge/);
    // Under "the sources do not contain the answer" it must not call the refusal knowledge.
    assert.doesNotMatch(note ?? "", /Read this answer as/);
  });
});
