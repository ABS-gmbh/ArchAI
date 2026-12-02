import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { labelInWords, labelsFound, regionsForTopic, visualTopicInPrompt } from "./visualQuestions";

import type { StoredLabelRegion } from "./workspaceSegmentation";

const box = (id: string, x0: number, y0: number, x1: number, y1: number): StoredLabelRegion => ({ region_id: id, bbox_xyxy: [x0, y0, x1, y1], polygons: [] });

// The page the question was asked of: two pictures inside initials, a border, and its text.
const BOOK_OF_HOURS = {
  Historiated: [box("john", 90, 860, 340, 1110), box("pieta", 85, 350, 320, 610)],
  Border: [box("border", 40, 40, 720, 1450)],
  "Main script black": [box("l1", 90, 230, 700, 270), box("l2", 90, 280, 700, 320)],
  "Plain initial- coloured": [box("small", 330, 870, 360, 900)],
};

describe("visualTopicInPrompt", () => {
  it("knows the question that was answered from the text alone", () => {
    assert.equal(visualTopicInPrompt("what is the illustration on the page depicting?")?.id, "picture");
  });

  it("knows the words a reader uses for what a page shows", () => {
    const topics = (text: string) => visualTopicInPrompt(text)?.id ?? null;
    assert.equal(topics("Who is shown in the miniature?"), "picture");
    assert.equal(topics("What is depicted here?"), "picture");
    assert.equal(topics("Describe the pictures."), "picture");
    assert.equal(topics("What is in the border?"), "border");
    assert.equal(topics("Is there music on this page?"), "music");
    assert.equal(topics("Explain the diagram"), "diagram");
    assert.equal(topics("How is this page decorated?"), "decoration");
  });

  it("leaves a question about the page's words to the transcription", () => {
    for (const text of [
      "What is this page about?",
      "Who is named on this page?",
      "Summarise this page in two sentences.",
      "Translate the first five lines.",
      "What does the text say about the image of Mary?",
      "Which words are written next to the picture?",
      "Is a border mentioned?",
    ]) {
      assert.equal(visualTopicInPrompt(text), null, text);
    }
  });

  it("does not take part of a word for a word", () => {
    assert.equal(visualTopicInPrompt("Who was the imaginer of this pictureless page?"), null);
  });
});

describe("regionsForTopic", () => {
  it("finds the pictures inside initials when the page has no separate illustration, in reading order", () => {
    const { regions, found } = regionsForTopic(visualTopicInPrompt("what is the illustration depicting?")!, BOOK_OF_HOURS);
    assert.deepEqual(regions.map((entry) => [entry.label, entry.region.region_id]), [["Historiated", "pieta"], ["Historiated", "john"]]);
    assert.equal(found, 2);
  });

  it("prefers a separate illustration, and looks at no more than the limit", () => {
    const page = { ...BOOK_OF_HOURS, Illustrations: [box("full", 100, 100, 600, 700)] };
    const topic = visualTopicInPrompt("describe the illustrations")!;
    assert.deepEqual(regionsForTopic(topic, page).regions.map((entry) => entry.region.region_id), ["full", "pieta", "john"]);
    // The separate illustration first, then the larger of the two initials.
    const two = regionsForTopic(topic, page, 2);
    assert.deepEqual(two.regions.map((entry) => entry.region.region_id), ["full", "john"]);
    assert.equal(two.found, 3);
  });

  it("takes the largest when there are more than the limit", () => {
    const many = { Historiated: [box("tiny", 0, 0, 10, 10), box("big", 0, 500, 300, 800), box("mid", 0, 100, 100, 200), box("small", 0, 300, 40, 340)] };
    assert.deepEqual(regionsForTopic(visualTopicInPrompt("the pictures")!, many, 2).regions.map((entry) => entry.region.region_id), ["mid", "big"]);
  });

  it("finds nothing where the layout model marked nothing of the kind", () => {
    const text = { "Main script black": BOOK_OF_HOURS["Main script black"] };
    assert.deepEqual(regionsForTopic(visualTopicInPrompt("what is the illustration?")!, text), { regions: [], found: 0 });
    assert.deepEqual(regionsForTopic(visualTopicInPrompt("what music is here?")!, BOOK_OF_HOURS), { regions: [], found: 0 });
    assert.deepEqual(regionsForTopic(visualTopicInPrompt("what is the illustration?")!, null), { regions: [], found: 0 });
  });

  it("finds the border for a question about the border", () => {
    assert.deepEqual(regionsForTopic(visualTopicInPrompt("what is in the border?")!, BOOK_OF_HOURS).regions.map((entry) => entry.label), ["Border"]);
  });
});

describe("words for the reader", () => {
  it("says a label as a reader would", () => {
    assert.equal(labelInWords("Historiated"), "a historiated initial");
    assert.equal(labelInWords("Illustrations"), "an illustration");
    assert.equal(labelInWords("Something New"), 'a region marked "Something New"');
  });

  it("lists what was marked, with counts", () => {
    assert.equal(labelsFound(BOOK_OF_HOURS), "Border (1), Historiated (2), Main script black (2), Plain initial- coloured (1)");
    assert.equal(labelsFound(null), "");
  });
});
