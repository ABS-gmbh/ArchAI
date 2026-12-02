import type { ChatAuthority, ChatCitation, ChatRetrievalStatus, ChatSource } from "@/lib/api/chat";

export type ChatRole = "user" | "assistant" | "system";

export interface WorkspacePage {
  id: string;
  name: string;
  dataUrl: string;
  mimeType: string;
}

export interface WorkspaceDocumentMetadata {
  language: string;
  year: string;
  placeOrOrigin: string;
  scriptFamily: string;
  documentType: string;
  notes: string;
}

export interface WorkspaceDocument {
  id: string;
  name: string;
  pages: WorkspacePage[];
  createdAt: number;
  metadata: WorkspaceDocumentMetadata;
}

export interface WorkspaceChatMessage {
  id: string;
  role: ChatRole;
  content: string;
  createdAt: number;
  imageUrl?: string;
  imageAlt?: string;
  retrieval?: ChatRetrievalStatus | null;
  /** Quality badges of a finished extraction, on its status message. */
  extractionBadges?: { tone: "ok" | "warn" | "error" | "neutral"; label: string; detail: string }[];
  /** No answer came: the content says why. */
  failed?: boolean;
  /** What the verifier made of an answer, when one ran: its verdict, its own wording and its notes. */
  verification?: { assessment: string; corrected_answer: string; notes: string[]; self_check?: boolean } | null;
  /** The answer is shown and its check is running ("checking"), or the check never came back ("not_checked"). */
  check?: "checking" | "not_checked";
  /** What each [n] label of the answer stands for: its run and its lines on the page. */
  sources?: ChatSource[];
  /** Which lines each citation of the answer points at, in the order the labels appear. */
  citations?: ChatCitation[];
  /** The authority records of the page's names that the answer writes. */
  authorities?: ChatAuthority[];
  /** The region of the page a picture answer was made from. */
  region?: AnswerRegion;
}

/** The region a vision model looked at to give an answer: where it is on which page, and who looked. */
export interface AnswerRegion {
  pageId: string;
  /** The layout model's name for the region, e.g. "Illustrations". */
  label: string;
  /** In the page image's own pixels: left, top, right, bottom. */
  bbox: [number, number, number, number];
  /** The vision model that looked at it. */
  model: string;
  /** Where on the page it lies, in words ("top left"), when the page's size was known. */
  where?: string;
  /** The page's transcription was sent along with the crop. */
  withPageText: boolean;
}

export interface WorkspacePersistedState {
  selectedModel: string | null;
  includeCurrentPageImage: boolean;
}
