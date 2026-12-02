// What stands behind an answer besides the lines it cites (citations.ts): the
// region of the page a picture answer was made from, the authority records of
// the names it writes, and, when it cites nothing, a sentence saying so.
// Plain TypeScript, so answerSources.test.ts can import it.

import type { ChatAuthority, ChatRetrievalStatus } from "@/lib/api/chat";
import type { AnswerRegion } from "@/lib/workspace/types";

import { labelInWords } from "./visualQuestions";

export type { AnswerRegion, ChatAuthority };

// The same shapes the backend keeps (answer_authorities._ID_SHAPES). Checked
// again here because a link is built from each id, and a stored conversation
// is read back from the browser.
const ID_SHAPES = {
  wikidata_qid: /^Q[1-9]\d{0,11}$/,
  viaf_id: /^[1-9]\d{0,24}$/,
  geonames_id: /^[1-9]\d{0,11}$/,
} as const;

type IdKey = keyof typeof ID_SHAPES;
const ID_KEYS = Object.keys(ID_SHAPES) as IdKey[];

const isText = (value: unknown, limit: number): value is string =>
  typeof value === "string" && value.trim().length > 0 && value.length <= limit;

function parseAuthority(raw: unknown): ChatAuthority | null {
  if (!raw || typeof raw !== "object") {
    return null;
  }
  const value = raw as Record<string, unknown>;
  if (!isText(value.name, 200)) {
    return null;
  }
  const authority: ChatAuthority = { name: value.name.trim() };
  for (const key of ID_KEYS) {
    const id = value[key];
    if (typeof id === "string" && ID_SHAPES[key].test(id)) {
      authority[key] = id;
    }
  }
  if (!ID_KEYS.some((key) => authority[key])) {
    return null;
  }
  if (isText(value.type, 40)) {
    authority.type = value.type.trim();
  }
  if (isText(value.as_written, 200)) {
    authority.as_written = value.as_written.trim();
  }
  return authority;
}

/** The answer's `authorities`, validated; an entry without a name or without an id of the right shape is left out. */
export function parseAuthorities(raw: unknown): ChatAuthority[] {
  if (!Array.isArray(raw)) {
    return [];
  }
  return raw.map(parseAuthority).filter((authority): authority is ChatAuthority => authority !== null);
}

/** Whether *value* is a list of authorities as the workspace stores them (workspacePersistence). */
export function isAuthorityList(value: unknown): boolean {
  return Array.isArray(value) && parseAuthorities(value).length === value.length;
}

export interface AuthorityLink {
  /** The authority's own name. */
  source: "Wikidata" | "VIAF" | "GeoNames";
  id: string;
  href: string;
}

/** The records of one name a reader can open, each at its authority's own address. */
export function authorityLinks(authority: ChatAuthority): AuthorityLink[] {
  const links: AuthorityLink[] = [];
  const { wikidata_qid: qid, viaf_id: viaf, geonames_id: geonames } = authority;
  if (qid && ID_SHAPES.wikidata_qid.test(qid)) {
    links.push({ source: "Wikidata", id: qid, href: `https://www.wikidata.org/wiki/${qid}` });
  }
  if (viaf && ID_SHAPES.viaf_id.test(viaf)) {
    links.push({ source: "VIAF", id: viaf, href: `https://viaf.org/viaf/${viaf}/` });
  }
  if (geonames && ID_SHAPES.geonames_id.test(geonames)) {
    links.push({ source: "GeoNames", id: geonames, href: `https://www.geonames.org/${geonames}` });
  }
  return links;
}

/** The name as the list says it: "Charlemagne (person; written Caldus on the page)". */
export function authorityInWords(authority: ChatAuthority): string {
  const notes = [authority.type, authority.as_written ? `written ${authority.as_written} on the page` : ""].filter(Boolean);
  return notes.length ? `${authority.name} (${notes.join("; ")})` : authority.name;
}

const isBox = (value: unknown): value is [number, number, number, number] =>
  Array.isArray(value) &&
  value.length === 4 &&
  value.every((item) => typeof item === "number" && Number.isFinite(item) && item >= 0) &&
  value[2] > value[0] &&
  value[3] > value[1];

/** Whether *value* is an answer's region as the workspace stores it (workspacePersistence). */
export function isAnswerRegion(value: unknown): boolean {
  if (!value || typeof value !== "object") {
    return false;
  }
  const region = value as Record<string, unknown>;
  return (
    isText(region.pageId, 200) &&
    isText(region.label, 120) &&
    isBox(region.bbox) &&
    isText(region.model, 120) &&
    typeof region.withPageText === "boolean" &&
    (region.where === undefined || isText(region.where, 60))
  );
}

/**
 * Where a box lies on its page, in words: "at the top left of the page", "in
 * the centre of the page", or "across the top of the page" for one wider than
 * two thirds of it. Null when the page's size is not known or the box is not
 * on it.
 */
export function placeOnPage(bbox: readonly number[], page: { width: number; height: number } | null | undefined): string | null {
  if (!page || !(page.width > 0) || !(page.height > 0) || !isBox(bbox) || bbox[2] > page.width * 1.02 || bbox[3] > page.height * 1.02) {
    return null;
  }
  const wide = (bbox[2] - bbox[0]) / page.width;
  const tall = (bbox[3] - bbox[1]) / page.height;
  if (wide > 2 / 3 && tall > 2 / 3) {
    return "over most of the page";
  }
  const third = (value: number): 0 | 1 | 2 => (value < 1 / 3 ? 0 : value < 2 / 3 ? 1 : 2);
  const row = ["top", "middle", "bottom"][third((bbox[1] + bbox[3]) / 2 / page.height)];
  const column = ["left", "centre", "right"][third((bbox[0] + bbox[2]) / 2 / page.width)];
  if (wide > 2 / 3) {
    return `across the ${row} of the page`;
  }
  if (tall > 2 / 3) {
    return `down the ${column} of the page`;
  }
  return row === "middle" && column === "centre" ? "in the centre of the page" : `at the ${row} ${column} of the page`;
}

/** The region as its entry under the answer says it: "An illustration, at the top left of the page". */
export function regionInWords(region: Pick<AnswerRegion, "label" | "where">): string {
  const kind = labelInWords(region.label);
  return `${kind.charAt(0).toUpperCase()}${kind.slice(1)}${region.where ? `, ${region.where}` : ""}`;
}

/**
 * The sentence under an answer that cites no line of the page, or null when
 * one is not called for: the answer has its sources, or no search was meant
 * to run (a translation). It says what the model was shown, never more: an
 * uncited answer about a read page may still rest on the transcription. Each
 * sentence has to read true under a refusal ("the sources do not contain the
 * answer") as well as under an answer from the model's own knowledge.
 */
export function uncitedNote(retrieval: ChatRetrievalStatus | null | undefined, citedCount: number): string | null {
  if (!retrieval || retrieval.status === "not_used" || citedCount > 0) {
    return null;
  }
  if ((retrieval.chunk_hits ?? 0) > 0 || retrieval.transcript_in_context) {
    return "This answer cites no line of the page, so nothing in it can be traced to one. It may rest on the transcription the model was shown, or on the model's general knowledge.";
  }
  return "The model was shown no text of this page, so nothing in this answer comes from the page. Anything it states is the model's general knowledge.";
}
