import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { splitEmphasis } from "./answerMarkup";

const kinds = (text: string) => splitEmphasis(text).map((part) => `${part.kind}:${part.text}`);

describe("splitEmphasis", () => {
  it("reads the marks of the answer seen on the site as emphasis", () => {
    assert.deepEqual(kinds('It states: "From this wife" (Latin: *Ex hac uxore non erit sermo pudicus*) [1].'), [
      'text:It states: "From this wife" (Latin: ',
      "em:Ex hac uxore non erit sermo pudicus",
      "text:) [1].",
    ]);
  });

  it("knows strong, both at once, and underscores around whole words", () => {
    assert.deepEqual(kinds("**Summary** of _the page_ and ***both*** and __strong__"), [
      "strong:Summary",
      "text: of ",
      "em:the page",
      "text: and ",
      "strong-em:both",
      "text: and ",
      "strong:strong",
    ]);
    assert.deepEqual(kinds("*a*"), ["em:a"]);
  });

  it("leaves what is not emphasis as written", () => {
    for (const text of [
      "the setting ocr_run_id and snake_case_name",
      "2 * 3 * 4 = 24",
      "* a list item\n* another",
      "a lone * star, a lone _ line",
      "not * this * either",
      "word*inside*word",
      "an escaped \\*star\\*",
      "*opens here\nand closes on the next line*",
      "",
    ]) {
      assert.deepEqual(kinds(text), [`text:${text}`], text);
    }
  });

  it("keeps an unclosed mark as written while an answer is still arriving", () => {
    assert.deepEqual(kinds("The line reads *Ex hac uxore"), ["text:The line reads *Ex hac uxore"]);
  });

  it("loses no character: the runs and their marks give the text back", () => {
    const text = "A **bold** claim, *quoted* [2], and an_id with 3 * 4.";
    const marks = { text: "", em: "*", strong: "**", "strong-em": "***" } as const;
    assert.equal(splitEmphasis(text).map((part) => `${marks[part.kind]}${part.text}${marks[part.kind]}`).join(""), text);
  });

  it("gives the same result when called again (the pattern keeps no position)", () => {
    assert.deepEqual(kinds("*one* and *two*"), kinds("*one* and *two*"));
  });
});
