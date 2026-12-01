// The emphasis marks of a model's answer, read as emphasis. Plain TypeScript,
// so answerMarkup.test.ts can import it.
//
// Models write Markdown: a quoted line comes back as *Ex hac uxore non erit
// sermo pudicus*, a heading word as **Summary**. The workspace showed the
// marks as written (seen on the public site, 2026-12-01). Only emphasis is
// read, and only where it cannot be anything else, because an answer also
// quotes transcriptions and names settings:
//
// - the marks hug their text (`* not this *`, `2 * 3 * 4` and a list's
//   leading `* ` stay as written) and close on the same line;
// - `_` counts only around whole words, so `ocr_run_id` and `snake_case`
//   stay as written; `*` does not open inside a word either;
// - a mark with no partner stays as written, which is also what a reader
//   sees while an answer is still arriving.

export type MarkedPart = { kind: "text" | "em" | "strong" | "strong-em"; text: string };

// Opening marks, their text, the same marks again. The text has no mark of
// its kind and no line break, and neither starts nor ends with a space.
const EMPHASIS =
  /(\*{1,3})([^\s*](?:[^\n*]*?[^\s*])?)\1(?!\*)|(_{1,3})([^\s_](?:[^\n_]*?[^\s_])?)\3(?![_\p{L}\p{N}])/gu;
const WORD = /[\p{L}\p{N}]/u;
const KINDS = ["em", "strong", "strong-em"] as const;

/** *text* cut into plain and emphasised runs, in order; text without marks comes back as one plain run. */
export function splitEmphasis(text: string): MarkedPart[] {
  const parts: MarkedPart[] = [];
  let plainFrom = 0;
  EMPHASIS.lastIndex = 0;
  for (let match = EMPHASIS.exec(text); match; match = EMPHASIS.exec(text)) {
    const marks = match[1] ?? match[3];
    const inner = match[2] ?? match[4];
    const before = match.index > 0 ? text[match.index - 1] : "";
    // Not after a backslash, another mark of its kind, or inside a word.
    if (before === "\\" || before === marks[0] || WORD.test(before)) {
      EMPHASIS.lastIndex = match.index + 1;
      continue;
    }
    if (match.index > plainFrom) {
      parts.push({ kind: "text", text: text.slice(plainFrom, match.index) });
    }
    parts.push({ kind: KINDS[marks.length - 1], text: inner });
    plainFrom = match.index + match[0].length;
  }
  if (plainFrom < text.length || parts.length === 0) {
    parts.push({ kind: "text", text: text.slice(plainFrom) });
  }
  return parts;
}
