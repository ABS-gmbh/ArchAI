// Questions about what a page shows, as opposed to what it says. Plain
// TypeScript, so visualQuestions.test.ts can import it.
//
// A reader asked "what is the illustration on the page depicting?" and was
// answered from the transcription: "the provided evidence does not contain a
// description of the illustration" (the public site, 2026-12-02). The page
// had two miniatures. The workspace could already crop a region the layout
// model found and have a vision model look at it, but only for a request
// worded as one ("explain the initial") that named a label exactly: the
// question said "illustration", the label is "Illustrations", and on that
// page the pictures were inside initials the model calls "Historiated".
//
// So a question is matched to a topic by the words a reader uses, and a
// topic to the labels that can hold it, in the order to prefer them. The
// regions found for it are cropped and looked at one by one.

import type { StoredLabelRegion, StoredLabelRegionMap } from "./workspaceSegmentation";

export interface VisualTopic {
  id: "picture" | "border" | "music" | "diagram" | "decoration";
  /** What the reader asked about, for the workspace's own sentences: "the illustration". */
  noun: string;
  /** The layout labels that can hold it, most likely first. */
  labels: readonly string[];
}

const TOPICS: readonly (VisualTopic & { words: readonly string[] })[] = [
  {
    id: "picture",
    noun: "illustration",
    words: [
      "illustration", "illustrations", "picture", "pictures", "miniature", "miniatures", "painting", "paintings",
      "drawing", "drawings", "image", "images", "illumination", "illuminations", "portrait", "scene", "artwork",
      "depict", "depicts", "depicted", "depicting", "depiction",
    ],
    // A picture inside an initial is still the page's picture: a Book of Hours
    // often has no other. A diagram comes last: it is asked for by its own name.
    labels: ["Illustrations", "Historiated", "Inhabited", "Zoo - Anthropomorphic", "GraphicZone", "Diagram"],
  },
  { id: "border", noun: "border", words: ["border", "borders"], labels: ["Border"] },
  {
    id: "music",
    noun: "music",
    words: ["music", "musical", "notation", "neume", "neumes", "staves", "chant", "melody"],
    labels: ["Music", "MusicZone", "MusicLine"],
  },
  { id: "diagram", noun: "diagram", words: ["diagram", "diagrams", "chart", "charts", "schema"], labels: ["Diagram", "GraphicZone", "Table"] },
  {
    id: "decoration",
    noun: "decoration",
    words: ["decoration", "decorations", "decorated", "ornament", "ornaments", "ornamentation", "illuminated"],
    labels: ["Border", "Historiated", "Inhabited", "Zoo - Anthropomorphic", "Embellished", "Illustrations"],
  },
];

// A question about the words of the page, even when it names a picture ("what
// does the text say about the image of Mary?"): answered from the transcription.
const ABOUT_THE_TEXT = new Set([
  "say", "says", "said", "written", "write", "text", "transcription", "transcribe", "read", "reads", "word", "words",
  "line", "lines", "mention", "mentions", "mentioned", "translate", "translation",
]);

/** The topic a question is about when it asks what the page shows; null when it is about the page's words, or neither. */
export function visualTopicInPrompt(text: string): VisualTopic | null {
  const words = new Set(text.toLowerCase().replace(/[^a-z\s]/g, " ").split(/\s+/).filter(Boolean));
  for (const word of words) {
    if (ABOUT_THE_TEXT.has(word)) {
      return null;
    }
  }
  const topic = TOPICS.find((candidate) => candidate.words.some((word) => words.has(word)));
  return topic ? { id: topic.id, noun: topic.noun, labels: topic.labels } : null;
}

export interface TopicRegion {
  label: string;
  region: StoredLabelRegion;
}

const area = (region: StoredLabelRegion) => {
  const [x0, y0, x1, y1] = region.bbox_xyxy ?? [0, 0, 0, 0];
  return Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
};

/**
 * The regions of a page to look at for a topic, and how many there were: the
 * *limit* largest among the topic's labels, preferring its first labels, then
 * put in reading order (top to bottom, left to right). Each one is a call to
 * a vision model, so a page with twenty flourished initials is not sent whole.
 */
export function regionsForTopic(
  topic: VisualTopic,
  labelsByName: StoredLabelRegionMap | null | undefined,
  limit = 3,
): { regions: TopicRegion[]; found: number } {
  const all: (TopicRegion & { rank: number })[] = [];
  topic.labels.forEach((label, rank) => {
    for (const region of labelsByName?.[label] ?? []) {
      if (region.bbox_xyxy && area(region) > 0) {
        all.push({ label, region, rank });
      }
    }
  });
  const chosen = [...all].sort((a, b) => a.rank - b.rank || area(b.region) - area(a.region)).slice(0, Math.max(1, limit));
  chosen.sort((a, b) => (a.region.bbox_xyxy![1] - b.region.bbox_xyxy![1]) || (a.region.bbox_xyxy![0] - b.region.bbox_xyxy![0]));
  return { regions: chosen.map(({ label, region }) => ({ label, region })), found: all.length };
}

const LABEL_WORDS: Record<string, string> = {
  Illustrations: "an illustration",
  Historiated: "a historiated initial",
  Inhabited: "an inhabited initial",
  "Zoo - Anthropomorphic": "a figured initial",
  Embellished: "an embellished initial",
  GraphicZone: "a graphic",
  Diagram: "a diagram",
  Table: "a table",
  Border: "a border",
  Music: "music",
  MusicZone: "music",
  MusicLine: "a line of music",
};

/** A layout label as a reader would say it: "a historiated initial". */
export function labelInWords(label: string): string {
  return LABEL_WORDS[label] ?? `a region marked "${label}"`;
}

/** What the layout model marked on a page, for the answer when it holds nothing of the topic: "Border (1), Main script black (14)". */
export function labelsFound(labelsByName: StoredLabelRegionMap | null | undefined): string {
  return Object.entries(labelsByName ?? {})
    .filter(([, regions]) => regions.length > 0)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([label, regions]) => `${label} (${regions.length})`)
    .join(", ");
}
