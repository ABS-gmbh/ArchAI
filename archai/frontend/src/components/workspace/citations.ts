// The [n] labels of a chat answer, tied to the lines of the page they stand for.
// Plain TypeScript, so citations.test.ts can import it.
//
// The backend labels each passage it shows the model [1], [2], ... and
// returns `sources`, one entry per label: the run it comes from and, where it
// knows them, the first and last line of the page (1-based, the pane's own
// numbering). The workspace turns a label with lines on the page shown into a
// button that lights those lines up; any other label stays plain text.

import type { ChatCitation, ChatSource } from "@/lib/api/chat";

export type { ChatCitation, ChatSource };

/** The same labels the backend recognises (chat_ai._CITATION_RE): [2], [2, 3], [2;3]. */
const CITATION = /\[(\d{1,3}(?:\s*[,;]\s*\d{1,3})*)\]/g;

export type AnswerPart = { kind: "text"; text: string } | { kind: "cite"; labels: string[] };

/** The answer cut into text and citation groups, in order. */
export function splitCitations(text: string): AnswerPart[] {
  const parts: AnswerPart[] = [];
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    const at = match.index ?? 0;
    if (at > last) {
      parts.push({ kind: "text", text: text.slice(last, at) });
    }
    parts.push({ kind: "cite", labels: match[1].split(/[,;]/).map((label) => label.trim()) });
    last = at + match[0].length;
  }
  if (last < text.length) {
    parts.push({ kind: "text", text: text.slice(last) });
  }
  return parts;
}

const isLineNumber = (value: unknown): value is number => typeof value === "number" && Number.isInteger(value) && value >= 1;

/** One source as the backend sent it, keeping only what the workspace uses; null when it is not one. */
function parseSource(raw: unknown): ChatSource | null {
  if (!raw || typeof raw !== "object") {
    return null;
  }
  const value = raw as Record<string, unknown>;
  if (typeof value.label !== "string" || !/^\d{1,3}$/.test(value.label) || typeof value.run_id !== "string") {
    return null;
  }
  const source: ChatSource = { label: value.label, run_id: value.run_id };
  if (isLineNumber(value.line_start) && isLineNumber(value.line_end) && value.line_end >= value.line_start) {
    source.line_start = value.line_start;
    source.line_end = value.line_end;
  }
  if (typeof value.cited === "boolean") {
    source.cited = value.cited;
  }
  return source;
}

/** The answer's `sources`, validated; anything malformed is left out. */
export function parseSources(raw: unknown): ChatSource[] {
  if (!Array.isArray(raw)) {
    return [];
  }
  return raw.map(parseSource).filter((source): source is ChatSource => source !== null);
}

/** Whether *value* is a list of sources as the workspace stores them (workspacePersistence). */
export function isSourceList(value: unknown): boolean {
  return Array.isArray(value) && value.every((entry) => {
    const parsed = parseSource(entry);
    if (!parsed) {
      return false;
    }
    const raw = entry as Record<string, unknown>;
    // A stored entry has its lines whole or not at all.
    return (raw.line_start === undefined) === (raw.line_end === undefined) && (raw.line_start === undefined || parsed.line_start !== undefined);
  });
}

/**
 * The ids of the rows *source* stands for, among the page's *lines*, or none:
 * when it has no line numbers, comes from another run than the page's
 * (*runId*), or names lines the page does not have.
 */
export function sourceLineIds(source: ChatSource | undefined, lines: readonly { id: string }[], runId: string | null): string[] {
  if (!source || !runId || source.run_id !== runId || source.line_start === undefined || source.line_end === undefined) {
    return [];
  }
  if (source.line_end > lines.length) {
    return [];
  }
  return lines.slice(source.line_start - 1, source.line_end).map((line) => line.id);
}

/** "line 4" or "lines 4 to 7"; null without line numbers. */
export function describeLines(source: ChatSource): string | null {
  if (source.line_start === undefined || source.line_end === undefined) {
    return null;
  }
  return source.line_start === source.line_end ? `line ${source.line_start}` : `lines ${source.line_start} to ${source.line_end}`;
}

const isRange = (value: unknown): value is [number, number] =>
  Array.isArray(value) && value.length === 2 && isLineNumber(value[0]) && isLineNumber(value[1]) && value[1] >= value[0];

/**
 * The answer's `citations`, validated: one entry per label it cites, in order.
 * An entry that is not one ends the list there, since the entries are matched
 * to the answer's labels by position; lines that are not line ranges are left
 * out, and the citation then stands for its whole block.
 */
export function parseCitations(raw: unknown): ChatCitation[] {
  const parsed: ChatCitation[] = [];
  for (const entry of Array.isArray(raw) ? raw : []) {
    const value = entry as Record<string, unknown> | null;
    if (!value || typeof value !== "object" || typeof value.label !== "string" || !/^\d{1,3}$/.test(value.label)) {
      break;
    }
    const citation: ChatCitation = { label: value.label };
    if (Array.isArray(value.lines) && value.lines.length > 0 && value.lines.every(isRange)) {
      citation.lines = value.lines.map(([first, last]) => [first, last] as [number, number]);
    }
    parsed.push(citation);
  }
  return parsed;
}

/** Whether *value* is a list of citations as the workspace stores them (workspacePersistence). */
export function isCitationList(value: unknown): boolean {
  return Array.isArray(value) && parseCitations(value).length === value.length &&
    value.every((entry) => (entry as { lines?: unknown }).lines === undefined || parseCitations([entry])[0]?.lines !== undefined);
}

/**
 * The ranges of a citation that lie within its source's own lines, or none:
 * the citation is for another label, has no lines of its own, or names lines
 * outside the block the label stands for.
 */
function ownRanges(source: ChatSource | undefined, citation: ChatCitation | undefined): [number, number][] {
  if (!source || !citation?.lines || citation.label !== source.label || source.line_start === undefined || source.line_end === undefined) {
    return [];
  }
  const { line_start: first, line_end: last } = source;
  return citation.lines.every(([from, to]) => from >= first && to <= last) ? citation.lines : [];
}

/**
 * The ids of the rows one citation points at: the lines the answer quoted
 * where the backend could tell them (*citation*), else the whole block
 * (:func:`sourceLineIds`). Like it, none when the source is not of this page.
 */
export function citationLineIds(
  source: ChatSource | undefined,
  citation: ChatCitation | undefined,
  lines: readonly { id: string }[],
  runId: string | null,
): string[] {
  const block = sourceLineIds(source, lines, runId);
  const ranges = ownRanges(source, citation);
  if (!block.length || !ranges.length) {
    return block;
  }
  return ranges.flatMap(([from, to]) => lines.slice(from - 1, to).map((line) => line.id));
}

/** "line 4", "lines 4 to 7", "lines 2 and 9", "lines 2, 5 to 6 and 9". */
function rangesInWords(ranges: readonly [number, number][]): string {
  const parts = ranges.map(([from, to]) => (from === to ? `${from}` : `${from} to ${to}`));
  const single = ranges.length === 1 && ranges[0][0] === ranges[0][1];
  const list = parts.length > 1 ? `${parts.slice(0, -1).join(", ")} and ${parts[parts.length - 1]}` : parts[0];
  return `${single ? "line" : "lines"} ${list}`;
}

/** What one citation points at, in words: its own lines where it has them, else its block's. */
export function describeCitation(source: ChatSource, citation: ChatCitation | undefined): string | null {
  const ranges = ownRanges(source, citation);
  return ranges.length ? rangesInWords(ranges) : describeLines(source);
}

/** Line ranges put in order and joined where they touch or overlap. */
function mergeRanges(ranges: readonly [number, number][]): [number, number][] {
  const merged: [number, number][] = [];
  for (const [from, to] of [...ranges].sort((a, b) => a[0] - b[0])) {
    const last = merged[merged.length - 1];
    if (last && from <= last[1] + 1) {
      last[1] = Math.max(last[1], to);
    } else {
      merged.push([from, to]);
    }
  }
  return merged;
}

// More ranges than this for one label read as a list of numbers, not a place: the block is named instead.
const MAX_RANGES_IN_WORDS = 4;

/**
 * The sources the answer cites, in label order, each said in words for the
 * list under the answer. A label whose every citation points at lines of its
 * own is listed by those lines; one cited as a whole anywhere, by its block.
 */
export function citedSourceList(
  sources: readonly ChatSource[],
  lines: readonly { id: string }[],
  runId: string | null,
  citations: readonly ChatCitation[] = [],
): { source: ChatSource; words: string; lineIds: string[] }[] {
  return sources
    .filter((source) => source.cited)
    .sort((a, b) => Number(a.label) - Number(b.label))
    .map((source) => {
      const mine = citations.filter((citation) => citation.label === source.label);
      const narrowed = mine.map((citation) => ownRanges(source, citation));
      const ranges = mine.length > 0 && narrowed.every((own) => own.length > 0) ? mergeRanges(narrowed.flat()) : [];
      const pointed = ranges.length > 0 && ranges.length <= MAX_RANGES_IN_WORDS;
      const block = sourceLineIds(source, lines, runId);
      const lineIds = pointed && block.length ? ranges.flatMap(([from, to]) => lines.slice(from - 1, to).map((line) => line.id)) : block;
      const lineWords = pointed ? rangesInWords(ranges) : describeLines(source);
      const words = lineIds.length && lineWords
        ? lineWords.charAt(0).toUpperCase() + lineWords.slice(1)
        : source.run_id && runId && source.run_id !== runId
          ? "From another reading of the page"
          : "Lines not known";
      return { source, words, lineIds };
    });
}
