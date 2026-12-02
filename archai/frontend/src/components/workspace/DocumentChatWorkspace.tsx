"use client";

import { type ChangeEvent, type KeyboardEvent, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";

import {
  analyzeSegmentLabel,
  createChatCompletion,
  getChatModels,
  type ChatMessagePayload,
} from "@/lib/api/chat";
import { ApiError } from "@/lib/api/client";
import { getRequestLimits } from "@/lib/api/health";
import {
  type FullPageLine,
  type RunSnapshot,
  extractPageText,
  fetchAuthorityReport,
  fetchLinkingReport,
  followRun,
  mergeOCRResultText,
  reserveRun,
} from "@/lib/api/ocrAgent";
import { predictSinglePage } from "@/lib/api/predict";
import {
  type AnswerRegion,
  type WorkspaceChatMessage,
  type WorkspaceDocument,
  type WorkspaceDocumentMetadata,
  type WorkspacePage,
  type WorkspacePersistedState,
} from "@/lib/workspace/types";
import {
  clamp,
  makeId,
  pageToFile,
  PageRefused,
  pageRefusal,
  type RequestLimits,
  readFileAsDataUrl,
  sortedImages,
  toBase64,
} from "./workspaceFiles";
import {
  type CocoPayload,
  type StoredLabelRegionMap,
  availableStoredLabels,
  buildSegmentationSummary,
  buildStoredLabelRegions,
  buildTransparentCropOverlay,
  labelNamedInPrompt,
  resolveCropLabelFromPrompt,
} from "./workspaceSegmentation";
import {
  buildContextualUserPrompt,
  buildEnglishTranslationPrompt,
  detectWorkspaceIntent,
  isLabelAnalysisPrompt,
  resolveOcrPromptHints,
} from "./workspaceIntents";
import { BackendStatusBanner } from "./BackendStatusBanner";
import { answerProper, replyAnnouncement as announcementForReply } from "./chatAnswer";
import { type ProviderWait, waitFrom, waitShown } from "./providerWait";
import { useMediaQuery, useStoredChoice } from "./browserState";
import { parseAuthorities, placeOnPage } from "./answerSources";
import { parseCitations, parseSources } from "./citations";
import { chatNotice, type ChatProviderState, defaultChatModel, providerState } from "./chatAvailability";
import { ChatPanel } from "./ChatPanel";
import { DocumentPanel } from "./DocumentPanel";
import { EntitiesPanel, type LinkingState } from "./EntitiesPanel";
import { labelWarningsInWords } from "./labelWarnings";
import { labelInWords, labelsFound, regionsForTopic, type VisualTopic, visualTopicInPrompt } from "./visualQuestions";
import { groupMentions, splitMentions } from "./linkReason";
import { MetadataDialog } from "./MetadataDialog";
import { PageViewer } from "./PageViewer";
import { RunPanel, stageInWords } from "./RunPanel";
import { IDLE_READ_STATE, type ReadState, type TranscriptionLine, TranscriptionPane } from "./TranscriptionPane";
import { type SidebarItem, WorkspaceSidebar } from "./WorkspaceSidebar";
import {
  type PageStateMaps,
  readingsFromState,
  stateFromReadings,
  type WorkspaceSnapshot,
} from "./workspacePersistence";
import { clearWorkspace, loadWorkspace, saveWorkspace, type StoreStatus } from "./workspaceStore";
import { Button, Icon, Mark } from "./ui";
import {
  type ExtractionBadge,
  describeExtraction,
  withIndexBadge,
  getExtractionStatus,
  cleanTranscription,
} from "./workspaceExtraction";

interface DocumentChatWorkspaceProps {
  initialDocumentId?: string;
}

const STORAGE_KEY = "archai_workspace_state_v1";
const DEFAULT_CHAT_MODEL_ID = "qwen3.5-397b-a17b";
const DEFAULT_TASK_MODELS = {
  ocr_model: "glm-ocr:latest",
  chat_rag_model: DEFAULT_CHAT_MODEL_ID,
  translation_model: DEFAULT_CHAT_MODEL_ID,
  label_visual_model: "gemma-4-31b-it",
  label_visual_fallback_model: "qwen3.5-397b-a17b",
  verifier_model: "deepseek-v4.1-flash-1017",
  embedding_model: "multilingual-e5-large-instruct",
};
const SEGMENTATION_LABEL_VOCAB = [
  "Border",
  "Table",
  "Diagram",
  "Main script black",
  "Main script coloured",
  "Variant script black",
  "Variant script coloured",
  "Historiated",
  "Inhabited",
  "Zoo - Anthropomorphic",
  "Embellished",
  "Plain initial- coloured",
  "Plain initial - Highlighted",
  "Plain initial - Black",
  "Page Number",
  "Quire Mark",
  "Running header",
  "Catchword",
  "Gloss",
  "Illustrations",
  "Column",
  "GraphicZone",
  "MusicLine",
  "MusicZone",
  "Music",
];

type WorkspacePane = "page" | "text" | "ask" | "names" | "run" | "about";

interface PendingUploadDocument {
  baseName: string;
  pages: WorkspacePage[];
}
const EMPTY_DOCUMENT_METADATA: WorkspaceDocumentMetadata = {
  language: "",
  year: "",
  placeOrOrigin: "",
  scriptFamily: "",
  documentType: "",
  notes: "",
};

/** The workspace's settings saved in this tab, or null (none, unreadable, or on the server). */
function readPersistedState(): WorkspacePersistedState | null {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    return raw ? (JSON.parse(raw) as WorkspacePersistedState) : null;
  } catch {
    return null;
  }
}

/**
 * Why a page's names could not be loaded, in words. A reading kept in this
 * browser can outlive its run on the server (RUN_RETENTION_DAYS removes old
 * runs): the reading is still shown, and only what needs the run says so.
 */
function linkingFailure(err: unknown): string {
  if (err instanceof ApiError && err.status === 404) {
    return "The server no longer has this reading's run, so its names cannot be shown. Read the page again to find them.";
  }
  return err instanceof Error ? err.message : "The request failed.";
}

const subscribeToNothing = () => () => {};
const isClient = () => true;
const isServer = () => false;

/**
 * Focus the first element matching *selector* once it is on screen, unless
 * focus has gone somewhere meaningful meanwhile (anywhere but the body). For a
 * control that disappears or is disabled while it has focus.
 */
function focusWhenShown(selector: string, frames = 20): void {
  requestAnimationFrame(() => {
    if (document.activeElement && document.activeElement !== document.body) {
      return;
    }
    const target = document.querySelector<HTMLElement>(selector);
    if (target) {
      target.focus();
    } else if (frames > 0) {
      focusWhenShown(selector, frames - 1);
    }
  });
}

/** No cited lines: one array, so the panes do not re-render for a new empty one. */
const NO_LINES: string[] = [];

export function DocumentChatWorkspace({ initialDocumentId }: DocumentChatWorkspaceProps) {
  // False on the server and while hydrating, true in the browser after: the
  // workspace reads sessionStorage and window, which the server has not got.
  const clientReady = useSyncExternalStore(subscribeToNothing, isClient, isServer);
  const [documents, setDocuments] = useState<WorkspaceDocument[]>([]);
  const [selectedDocumentId, setSelectedDocumentId] = useState<string | null>(null);
  const [pageIndexByDocument, setPageIndexByDocument] = useState<Record<string, number>>({});
  const [zoomByDocument, setZoomByDocument] = useState<Record<string, number>>({});
  const [messagesByDocument, setMessagesByDocument] = useState<Record<string, WorkspaceChatMessage[]>>({});

  const [visionModelIds, setVisionModelIds] = useState<Set<string>>(new Set());
  const [taskModels, setTaskModels] = useState(DEFAULT_TASK_MODELS);
  const [selectedModel, setSelectedModel] = useState<string>(DEFAULT_CHAT_MODEL_ID);
  // The backend's default chat model once /chat/models answers; the frontend's
  // own only until then, or when it does not answer.
  const [backendDefaultModel, setBackendDefaultModel] = useState<string>(DEFAULT_CHAT_MODEL_ID);
  // What the model list said about the chat provider when the workspace opened
  // (chatAvailability.ts): a refused key is said in the Ask panel before anything is asked.
  const [chatProvider, setChatProvider] = useState<ChatProviderState>("unknown");
  // Counts the model list's answers, so the banner checks health again after
  // the provider has been asked (BackendStatusBanner's recheckAfter).
  const [modelsAnswered, setModelsAnswered] = useState(0);
  // Restored from this tab's sessionStorage when the workspace is created (the
  // server has none: the workspace is rendered in the browser only).
  const [includeCurrentPageImage, setIncludeCurrentPageImage] = useState(
    () => readPersistedState()?.includeCurrentPageImage ?? false,
  );

  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  // The wait the provider asked for after a 429 (providerWait.ts), and the
  // clock it is shown against, ticking once a second while there is one.
  const [providerWait, setProviderWait] = useState<ProviderWait | null>(null);
  const [waitNow, setWaitNow] = useState(0);
  // The question the reader typed, while it is being asked: put back in the
  // box if the provider's limit stops it.
  const typedQuestionRef = useRef("");
  const [assistantLoadingLabel, setAssistantLoadingLabel] = useState("Thinking");
  const [error, setError] = useState<string | null>(null);
  const [segmentedPreviewByPageId, setSegmentedPreviewByPageId] = useState<Record<string, string>>({});
  const [segmentationLabelsByPageId, setSegmentationLabelsByPageId] = useState<Record<string, StoredLabelRegionMap>>({});
  const [segmentationErrorByPageId, setSegmentationErrorByPageId] = useState<Record<string, string>>({});
  const [ocrTextByPageId, setOcrTextByPageId] = useState<Record<string, string>>({});
  const [ocrRunIdByPageId, setOcrRunIdByPageId] = useState<Record<string, string>>({});
  const [authorityReportByPageId, setAuthorityReportByPageId] = useState<Record<string, string>>({});
  const [segmentingPageId, setSegmentingPageId] = useState<string | null>(null);
  // What the reading of each page produced, for the viewer and the transcription pane.
  const [pageLinesByPageId, setPageLinesByPageId] = useState<Record<string, FullPageLine[]>>({});
  const [textLinesByPageId, setTextLinesByPageId] = useState<Record<string, TranscriptionLine[]>>({});
  const [marginLinesByPageId, setMarginLinesByPageId] = useState<Record<string, string[]>>({});
  const [pageSizeByPageId, setPageSizeByPageId] = useState<Record<string, { width: number; height: number }>>({});
  const [readStateByPageId, setReadStateByPageId] = useState<Record<string, ReadState>>({});
  const [badgesByPageId, setBadgesByPageId] = useState<Record<string, ExtractionBadge[]>>({});
  const [runSnapshotByPageId, setRunSnapshotByPageId] = useState<Record<string, RunSnapshot>>({});
  const [linkingByRunId, setLinkingByRunId] = useState<Record<string, LinkingState>>({});
  const [openError, setOpenError] = useState<string | null>(null);
  const [activeLineId, setActiveLineId] = useState<string | null>(null);
  const [scrollToLineId, setScrollToLineId] = useState<string | null>(null);
  // The lines an answer's [n] stands for: shown while its button has focus or
  // the pointer, and kept after a click until the next click on it.
  const [citedPreview, setCitedPreview] = useState<string[] | null>(null);
  const [citedPinned, setCitedPinned] = useState<string[] | null>(null);
  const citedLineIds = citedPreview ?? citedPinned ?? NO_LINES;
  // The region of a picture answer, lit on the page while its entry under the
  // answer has the pointer or focus, and kept lit by a click on it.
  const [regionPreview, setRegionPreview] = useState<AnswerRegion | null>(null);
  const [regionPinned, setRegionPinned] = useState<{ messageId: string; region: AnswerRegion } | null>(null);
  // Which region is shown where the screen has room for one: the page, its text, or a panel.
  // On a phone the page comes first; wider screens start on its text. (The
  // workspace renders in the browser only; `window` is checked for the server.)
  const [pane, setPane] = useState<WorkspacePane>(() =>
    typeof window !== "undefined" && window.matchMedia("(max-width: 767px)").matches ? "page" : "text",
  );
  // The sidebar is wide where there is room for it (1440px up) unless the
  // reader folded or unfolded it, which this browser remembers.
  const roomForWideSidebar = useMediaQuery("(min-width: 1440px)");
  const [sidebarChoice, setSidebarChoice] = useStoredChoice("archai_sidebar");
  const sidebarExpanded = sidebarChoice === "wide" || (sidebarChoice !== "narrow" && roomForWideSidebar);
  const runFollowersRef = useRef<Set<AbortController>>(new Set());
  // Counts chat requests: the latest one owns the composer (a check may outlive its answer).
  const chatRequestRef = useRef(0);
  // The run each page's latest read reserved: an older run's follower may not write over it.
  // For the check before a read (workspaceFiles.ts pageRefusal): each page's
  // natural size once its image has loaded, and the server's request limits
  // from /api/health, asked once (again after a failure).
  const naturalSizeByPageIdRef = useRef<Record<string, { width: number; height: number }>>({});
  const requestLimitsRef = useRef<Promise<RequestLimits | null> | null>(null);
  const latestRunByPageRef = useRef<Record<string, string | null>>({});
  // The control that opened the file picker, to give focus back to when the dialog closes.
  const dialogOpenerRef = useRef<HTMLElement | null>(null);
  const [showSegmentationOverlay, setShowSegmentationOverlay] = useState(true);
  const [pendingUpload, setPendingUpload] = useState<PendingUploadDocument | null>(null);
  const [metadataDraft, setMetadataDraft] = useState<WorkspaceDocumentMetadata>(EMPTY_DOCUMENT_METADATA);
  const [metadataError, setMetadataError] = useState<string | null>(null);
  const uploadInputRef = useRef<HTMLInputElement | null>(null);
  const [replyAnnouncement, setReplyAnnouncement] = useState("");
  /** Whether the last chat request failed; its message is in the conversation, not above the composer. */
  // Why the last question got no answer, in the words shown where the answer would be; null when it got one.
  const [chatFailure, setChatFailure] = useState<string | null>(null);
  const metadataDialogWasOpenRef = useRef(false);

  const currentDocument = useMemo(
    () => documents.find((doc) => doc.id === selectedDocumentId) ?? null,
    [documents, selectedDocumentId],
  );

  const currentPageIndex = currentDocument
    ? clamp(pageIndexByDocument[currentDocument.id] ?? 0, 0, Math.max(0, currentDocument.pages.length - 1))
    : 0;

  const currentPage = currentDocument ? currentDocument.pages[currentPageIndex] ?? null : null;
  const currentZoom = currentDocument ? zoomByDocument[currentDocument.id] ?? 1 : 1;
  const currentMessages = currentDocument ? (messagesByDocument[currentDocument.id] ?? []) : [];
  const currentSegmentedPreview = currentPage ? (segmentedPreviewByPageId[currentPage.id] ?? null) : null;
  const currentSegmentationLabels = currentPage ? (segmentationLabelsByPageId[currentPage.id] ?? null) : null;
  const currentSegmentationError = currentPage ? (segmentationErrorByPageId[currentPage.id] ?? null) : null;
  const currentExtractedText = currentPage ? (ocrTextByPageId[currentPage.id] ?? "") : "";
  const currentOcrRunId = currentPage ? (ocrRunIdByPageId[currentPage.id] ?? "") : "";
  const currentAuthorityReport = currentPage ? (authorityReportByPageId[currentPage.id] ?? "") : "";
  const currentMetadata = currentDocument?.metadata ?? null;

  // What the reply announcement was last worked out from: it is worked out
  // again, during render, whenever one of these changes (it was an effect that
  // set state, react-hooks/set-state-in-effect). `chat` is whether the request
  // in flight is a chat request: a page read or a region search also sets
  // `sending`, and only a chat request ends in a reply.
  const [announcedFrom, setAnnouncedFrom] = useState({ sending, label: assistantLoadingLabel, error, chat: false });
  if (announcedFrom.sending !== sending || announcedFrom.label !== assistantLoadingLabel || announcedFrom.error !== error) {
    let chat = announcedFrom.chat;
    if (sending) {
      chat = assistantLoadingLabel !== "Extracting text" && assistantLoadingLabel !== "Segmenting page";
      setReplyAnnouncement("");
    } else if (chat) {
      chat = false;
      setReplyAnnouncement(announcementForReply(chatFailure, error));
    }
    setAnnouncedFrom({ sending, label: assistantLoadingLabel, error, chat });
  }

  // A provider wait counts down once a second and ends by itself; a short
  // one, which held Ask, says once that Ask is back. Only in memory: a reload
  // ends it, so Ask cannot stay held past its time.
  useEffect(() => {
    if (!providerWait) {
      return;
    }
    const timer = window.setInterval(() => {
      const now = Date.now();
      setWaitNow(now);
      if (now >= providerWait.until) {
        setProviderWait(null);
        if (providerWait.holds) {
          setReplyAnnouncement("You can ask again.");
        }
      }
    }, 1000);
    return () => window.clearInterval(timer);
  }, [providerWait]);
  const shownWait = waitShown(providerWait, waitNow);

  // When the metadata dialog closes, hand focus back to the control that
  // opened it; otherwise it falls to the page body and a keyboard user starts
  // again from the top.
  useEffect(() => {
    if (pendingUpload) {
      metadataDialogWasOpenRef.current = true;
    } else if (metadataDialogWasOpenRef.current) {
      metadataDialogWasOpenRef.current = false;
      const opener = dialogOpenerRef.current;
      dialogOpenerRef.current = null;
      if (opener && opener.isConnected) {
        opener.focus();
      } else {
        // The opener is gone (the first-run button, once a document is open).
        document.querySelector<HTMLElement>("[data-open-pages]")?.focus();
      }
    }
  }, [pendingUpload]);

  useEffect(() => {
    let cancelled = false;
    getChatModels()
      .then((payload) => {
        if (cancelled) {
          return;
        }
        setChatProvider(providerState(payload));
        setModelsAnswered((count) => count + 1);
        setVisionModelIds(new Set(payload.vision_models));
        setTaskModels(payload.task_models || DEFAULT_TASK_MODELS);
        const chosen = defaultChatModel(payload, DEFAULT_CHAT_MODEL_ID);
        setBackendDefaultModel(chosen);
        setSelectedModel(chosen);
      })
      .catch(() => {
        // The defaults stay in place. Why the backend did not answer is the
        // status banner's to say, not the chat's.
        if (!cancelled) {
          setModelsAnswered((count) => count + 1);
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  // A new document in the route restores the stored setting again and resets
  // the model, as it did when this was an effect on initialDocumentId. Worked
  // out during render (react-hooks/set-state-in-effect).
  const [restoredFor, setRestoredFor] = useState(initialDocumentId);
  if (restoredFor !== initialDocumentId) {
    setRestoredFor(initialDocumentId);
    const persisted = readPersistedState();
    if (persisted) {
      setIncludeCurrentPageImage(Boolean(persisted.includeCurrentPageImage));
      // The backend's default, not the frontend's: this reset used the
      // constant, and a document opened by its route then asked another model.
      setSelectedModel(backendDefaultModel);
    }
  }

  useEffect(() => {
    const payload: WorkspacePersistedState = {
      selectedModel: selectedModel || null,
      includeCurrentPageImage,
    };
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch {
      // Storage quota/availability should never block workspace usage.
    }
  }, [selectedModel, includeCurrentPageImage]);

  // The document named in the route is selected once it is among the open
  // documents, checked again whenever either changes (it was an effect on both).
  const [routeCheckedFor, setRouteCheckedFor] = useState<{ id: string | undefined; documents: WorkspaceDocument[] | null }>({
    id: undefined,
    documents: null,
  });
  if (routeCheckedFor.id !== initialDocumentId || routeCheckedFor.documents !== documents) {
    setRouteCheckedFor({ id: initialDocumentId, documents });
    if (initialDocumentId && documents.some((doc) => doc.id === initialDocumentId)) {
      setSelectedDocumentId(initialDocumentId);
    }
  }

  const selectDocument = (documentId: string) => {
    setSelectedDocumentId(documentId);
  };

  // Pages arrive from the file picker or by being dropped on the viewer.
  const openFiles = async (files: FileList | File[] | null) => {
    if (!files || files.length === 0) {
      return;
    }

    try {
      setOpenError(null);
      // Browsers cannot draw TIFF, so a TIFF page would be a broken image with its line boxes adrift.
      const all = sortedImages(files);
      const images = all.filter((file) => !/tiff?$/i.test(file.type) && !/\.tiff?$/i.test(file.name));
      const skipped = all.length - images.length;
      if (!images.length) {
        setOpenError(
          skipped
            ? "TIFF images cannot be shown in a browser. Convert the pages to PNG or JPEG and open those."
            : "None of those files is an image. Choose PNG or JPEG page images.",
        );
        return;
      }
      if (skipped) {
        setOpenError(`${skipped} TIFF ${skipped === 1 ? "image was" : "images were"} left out: a browser cannot show TIFF. Convert ${skipped === 1 ? "it" : "them"} to PNG or JPEG.`);
      }

      const pages: WorkspacePage[] = await Promise.all(
        images.map(async (file, index) => ({
          id: makeId(`page-${index + 1}`),
          name: file.name,
          dataUrl: await readFileAsDataUrl(file),
          mimeType: file.type || "image/png",
        })),
      );

      const baseName = images[0].name.replace(/\.[^.]+$/, "") || "Document";
      setPendingUpload({ baseName, pages });
      setMetadataDraft({
        ...EMPTY_DOCUMENT_METADATA,
        scriptFamily: "medieval latin script",
        documentType: "manuscript",
      });
      setMetadataError(null);
    } catch (err) {
      setOpenError(err instanceof Error ? `The files could not be opened. ${err.message}` : "The files could not be opened.");
    }
  };

  const handleUpload = async (event: ChangeEvent<HTMLInputElement>) => {
    try {
      await openFiles(event.target.files);
    } finally {
      event.target.value = "";
    }
  };

  const commitPendingUpload = () => {
    if (!pendingUpload) {
      return;
    }

    const language = metadataDraft.language.trim();
    const year = metadataDraft.year.trim();
    if (!language || !year) {
      setMetadataError("Language and year are required before extraction can begin.");
      return;
    }

    const document: WorkspaceDocument = {
      id: makeId("doc"),
      name: pendingUpload.pages.length > 1 ? `${pendingUpload.baseName} (${pendingUpload.pages.length} pages)` : pendingUpload.baseName,
      pages: pendingUpload.pages,
      createdAt: Date.now(),
      metadata: {
        language,
        year,
        placeOrOrigin: metadataDraft.placeOrOrigin.trim(),
        scriptFamily: metadataDraft.scriptFamily.trim(),
        documentType: metadataDraft.documentType.trim(),
        notes: metadataDraft.notes.trim(),
      },
    };

    setDocuments((prev) => [document, ...prev]);
    setPageIndexByDocument((prev) => ({ ...prev, [document.id]: 0 }));
    setZoomByDocument((prev) => ({ ...prev, [document.id]: 1 }));
    setMessagesByDocument((prev) => ({ ...prev, [document.id]: [] }));
    setSelectedDocumentId(document.id);
    setPendingUpload(null);
    setMetadataDraft(EMPTY_DOCUMENT_METADATA);
    setMetadataError(null);
  };

  const cancelPendingUpload = () => {
    setPendingUpload(null);
    setMetadataDraft(EMPTY_DOCUMENT_METADATA);
    setMetadataError(null);
  };

  const updateCurrentPageIndex = (next: number) => {
    if (!currentDocument) {
      return;
    }
    setPageIndexByDocument((prev) => ({
      ...prev,
      [currentDocument.id]: clamp(next, 0, Math.max(0, currentDocument.pages.length - 1)),
    }));
  };

  const updateZoom = (next: number) => {
    if (!currentDocument) {
      return;
    }
    setZoomByDocument((prev) => ({
      ...prev,
      [currentDocument.id]: clamp(next, 0.5, 2.5),
    }));
  };

  const clearConversation = () => {
    if (!currentDocument) {
      return;
    }
    // The answer that kept a region lit is going: nothing would be left to let it go.
    setRegionPinned(null);
    setRegionPreview(null);
    setMessagesByDocument((prev) => ({ ...prev, [currentDocument.id]: [] }));
  };

  const appendMessages = (documentId: string, nextMessages: WorkspaceChatMessage[]) => {
    setMessagesByDocument((prev) => ({
      ...prev,
      [documentId]: [...(prev[documentId] ?? []), ...nextMessages],
    }));
  };

  // A provider limit (429) with a wait: hold Ask for a short one, tell the
  // time of a long one, and give the reader back the question they typed.
  const noteProviderLimit = (err: unknown) => {
    if (!(err instanceof ApiError) || err.status !== 429) {
      return;
    }
    const now = Date.now();
    const wait = waitFrom(err.retryAfterSeconds, now);
    if (wait) {
      setWaitNow(now);
      setProviderWait(wait);
    }
    const typed = typedQuestionRef.current;
    if (typed) {
      setInput((value) => (value.trim() ? value : typed));
    }
  };

  const sendPromptToChat = async (
    text: string,
    options?: {
      displayText?: string;
      attachImage?: boolean;
      forceAttachImage?: boolean;
      forcedImageDataUrl?: string;
      loadingLabel?: string;
      modelOverride?: string;
      chatStage?: string;
      historyForModel?: WorkspaceChatMessage[];
      /** What a read that just finished produced; the render's own values are still the old ones. */
      pageContext?: { transcript: string; runId: string; authorityReport: string };
      /** The question is already in the conversation (typed in the composer): do not add it again. */
      questionShown?: boolean;
    },
  ): Promise<{ ok: boolean; error?: string }> => {
    if (!currentDocument || sending) {
      return { ok: false, error: "No active document or request already in progress." };
    }

    if (!text) {
      return { ok: false, error: "Prompt is empty." };
    }

    const explicitImageAttach = options?.attachImage;
    const forcedImageAttach = Boolean(options?.forceAttachImage);
    const shouldAttachImage =
      explicitImageAttach !== undefined
        ? explicitImageAttach
        : (forcedImageAttach || includeCurrentPageImage);
    const imageDataUrl = options?.forcedImageDataUrl ?? currentPage?.dataUrl ?? null;
    const requestedModel = (options?.modelOverride || selectedModel || taskModels.chat_rag_model || DEFAULT_CHAT_MODEL_ID).trim();
    let modelForRequest = requestedModel;
    const priorMessagesForModel = [...(options?.historyForModel ?? currentMessages)];
    const chatStage = options?.chatStage || (shouldAttachImage ? "visual_chat" : "rag_chat");

    if (shouldAttachImage && !imageDataUrl) {
      setError("No current page image available to attach.");
      return { ok: false, error: "No current page image available to attach." };
    }
    if (shouldAttachImage) {
      if (!modelForRequest || !visionModelIds.has(modelForRequest)) {
        const fallbackVisionModel =
          [taskModels.label_visual_model, taskModels.label_visual_fallback_model]
            .find((candidate) => candidate && visionModelIds.has(candidate))
          || "";
        if (!fallbackVisionModel) {
          setError("No vision-capable chat model is available on the backend.");
          return { ok: false, error: "No vision-capable chat model is available." };
        }
        modelForRequest = fallbackVisionModel;
      }
    }
    if (!modelForRequest) {
      setError("No chat model selected.");
      return { ok: false, error: "No chat model selected." };
    }

    const displayText = options?.displayText ?? text;
    const userMessage: WorkspaceChatMessage = {
      id: makeId("msg-user"),
      role: "user",
      content: displayText,
      createdAt: Date.now(),
    };
    const assistantMessage: WorkspaceChatMessage = {
      id: makeId("msg-assistant"),
      role: "assistant",
      content: "",
      createdAt: Date.now(),
    };

    setMessagesByDocument((prev) => ({
      ...prev,
      [currentDocument.id]: [
        ...(prev[currentDocument.id] ?? []),
        ...(options?.questionShown ? [] : [userMessage]),
        assistantMessage,
      ],
    }));
    setError(null);
    setChatFailure(null);
    setAssistantLoadingLabel(options?.loadingLabel || "Thinking");
    setSending(true);

    const apiMessages: ChatMessagePayload[] = [
      ...priorMessagesForModel.map((message) => ({
        role: message.role,
        content: message.content,
      })),
      shouldAttachImage && imageDataUrl
        ? {
            role: "user",
            content: [
              { type: "text", text },
              { type: "image_url", image_url: { url: imageDataUrl } },
            ],
          }
        : {
            role: "user",
            content: text,
          },
    ];

    // This request owns the composer until its answer is whole; a later request
    // may start while this one's answer is still being checked.
    const request = ++chatRequestRef.current;
    const updateAnswerMessage = (patch: Partial<WorkspaceChatMessage>) =>
      setMessagesByDocument((prev) => {
        const list = [...(prev[currentDocument.id] ?? [])];
        const index = list.findIndex((msg) => msg.id === assistantMessage.id);
        if (index === -1) {
          return prev;
        }
        list[index] = { ...list[index], ...patch };
        return { ...prev, [currentDocument.id]: list };
      });
    try {
      let streamed = "";
      const result = await createChatCompletion(
        {
          messages: apiMessages,
          model: modelForRequest,
          temperature: 0.2,
          stream: true,
          context: {
            chat_stage: chatStage,
            document_id: currentDocument.id,
            filename: currentPage?.name || currentDocument.name,
            current_page_index: currentPageIndex,
            page_count: currentDocument.pages.length,
            transcript: (options?.pageContext?.transcript ?? currentExtractedText) || undefined,
            authority_report:
              chatStage === "translation"
                ? undefined
                : (options?.pageContext?.authorityReport ?? currentAuthorityReport) || undefined,
            ocr_run_id: (options?.pageContext?.runId ?? currentOcrRunId) || undefined,
            document_language: currentMetadata?.language || undefined,
            document_year: currentMetadata?.year || undefined,
            place_or_origin: currentMetadata?.placeOrOrigin || undefined,
            script_family: currentMetadata?.scriptFamily || undefined,
            document_type: currentMetadata?.documentType || undefined,
            document_notes: currentMetadata?.notes || undefined,
          },
        },
        (delta) => {
          // Everything streamed so far is kept here; the reader is shown the
          // answer only, not the "[Verification]" and "[Retrieval]" blocks
          // the backend appends at the end for text-only clients.
          streamed += delta;
          const shown = answerProper(streamed, true);
          setMessagesByDocument((prev) => {
            const list = [...(prev[currentDocument.id] ?? [])];
            const index = list.findIndex((msg) => msg.id === assistantMessage.id);
            if (index === -1) {
              return prev;
            }
            list[index] = { ...list[index], content: shown };
            return { ...prev, [currentDocument.id]: list };
          });
        },
        (answer) => {
          // The answer is whole: show it, say whether it is being checked, and
          // free the composer before the verdict comes.
          updateAnswerMessage({
            content: answerProper(answer.text),
            retrieval: answer.retrieval ?? null,
            check: answer.check === "checking" ? "checking" : undefined,
            sources: parseSources(answer.sources),
            citations: parseCitations(answer.citations),
            authorities: parseAuthorities(answer.authorities),
          });
          if (chatRequestRef.current === request) {
            setSending(false);
            setAssistantLoadingLabel("Thinking");
          }
        },
      );

      if (result.text) {
        setMessagesByDocument((prev) => {
          const list = [...(prev[currentDocument.id] ?? [])];
          const index = list.findIndex((msg) => msg.id === assistantMessage.id);
          if (index === -1) {
            return prev;
          }
          const answer = answerProper(result.text);
          list[index] = {
            ...list[index],
            content: result.incomplete
              ? `${answer}\n\n[Incomplete answer: the connection closed before the answer finished. It was not verified.]`
              : answer,
            retrieval: result.retrieval ?? null,
            check: result.check === "not_checked" ? "not_checked" : undefined,
            sources: parseSources(result.sources),
            citations: parseCitations(result.citations),
            authorities: parseAuthorities(result.authorities),
            verification: result.verification
              ? {
                  assessment: String(result.verification.assessment || ""),
                  corrected_answer: String(result.verification.corrected_answer || ""),
                  notes: (result.verification.notes ?? []).map(String),
                  self_check: result.verification.self_check === true,
                }
              : null,
          };
          return { ...prev, [currentDocument.id]: list };
        });
      }
      if (result.incomplete) {
        setError("The answer was cut off before it finished. Ask again to get the full answer.");
        if (!result.text) {
          throw new Error("The connection closed before any answer arrived.");
        }
      }
      return { ok: true };
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "Chat request failed.";
      // The failure is shown once, where the answer would have been.
      setChatFailure(message);
      noteProviderLimit(err);
      setMessagesByDocument((prev) => {
        const list = [...(prev[currentDocument.id] ?? [])];
        const index = list.findIndex((msg) => msg.id === assistantMessage.id);
        if (index !== -1) {
          list[index] = {
            ...list[index],
            content: `No answer: ${message}`,
            failed: true,
          };
        }
        return { ...prev, [currentDocument.id]: list };
      });
      return { ok: false, error: message };
    } finally {
      // Only the latest request decides: an earlier one whose check ends late
      // must not free (or busy) the composer of the one asked since.
      if (chatRequestRef.current === request) {
        setSending(false);
        setAssistantLoadingLabel("Thinking");
      }
    }
  };

  const sendMessage = async () => {
    if (shownWait.holdsAsk) {
      return;
    }
    typedQuestionRef.current = input.trim();
    try {
      await sendTypedMessage();
    } finally {
      typedQuestionRef.current = "";
    }
  };

  const sendTypedMessage = async () => {
    const text = input.trim();
    const documentId = currentDocument?.id ?? null;
    if (!text || !documentId) {
      return;
    }
    setInput("");
    const userMessage: WorkspaceChatMessage = {
      id: makeId("msg-user"),
      role: "user",
      content: text,
      // eslint-disable-next-line react-hooks/purity -- sendMessage runs only from onSend (a key or a button press), never during render.
      createdAt: Date.now(),
    };

    const intent = detectWorkspaceIntent(text);
    // A question is about a layout label only when it names one: sharing a word
    // with a label ("page", "script") does not make it a question about regions.
    const matchedLabel = labelNamedInPrompt(text, [
      ...availableStoredLabels(currentSegmentationLabels),
      ...SEGMENTATION_LABEL_VOCAB,
    ]);

    // What the page shows (its illustration, border, music) is not in its
    // transcription: the region the layout model found is cropped, looked at
    // by a vision model and shown with the answer. "Crop ..." and "segment
    // ..." stay what they are.
    const visualTopic = intent === "crop" || intent === "segment" ? null : visualTopicInPrompt(text);
    if (visualTopic) {
      appendMessages(documentId, [userMessage]);
      await handleVisualQuestionInChat(text, visualTopic);
      return;
    }

    if (!intent && matchedLabel && isLabelAnalysisPrompt(text)) {
      appendMessages(documentId, [userMessage]);
      await handleLabelAnalysisInChat(text);
      return;
    }

    if (intent === "segment") {
      appendMessages(documentId, [userMessage]);
      await handleSegmentationInChat();
      return;
    }

    if (intent === "crop") {
      appendMessages(documentId, [userMessage]);
      await handleCropInChat(text);
      return;
    }

    if (intent === "extract") {
      appendMessages(documentId, [userMessage]);
      await handleExtractTextInChat({ userPrompt: text });
      return;
    }

    if (intent === "translate") {
      appendMessages(documentId, [userMessage]);
      await handleTranslateInChat(text, true);
      return;
    }

    if (intent === "entities") {
      appendMessages(documentId, [userMessage]);
      await handleEntityQuestionInChat(text, true);
      return;
    }

    await sendPromptToChat(text, { loadingLabel: "Thinking" });
  };

  const runSegmentationForCurrentPage = async (): Promise<{ previewUrl: string; coco: CocoPayload; labelsByName: StoredLabelRegionMap } | null> => {
    if (!currentPage) {
      return null;
    }
    setError(null);
    setSegmentingPageId(currentPage.id);
    setSegmentationErrorByPageId((prev) => {
      const next = { ...prev };
      delete next[currentPage.id];
      return next;
    });

    try {
      const pageFile = await pageToFile(currentPage);
      const result = await predictSinglePage(pageFile);
      const suffix = result.annotated_image_url.includes("?") ? "&" : "?";
      const url = `${result.annotated_image_url}${suffix}t=${Date.now()}`;
      setSegmentedPreviewByPageId((prev) => ({ ...prev, [currentPage.id]: url }));
      const coco = (result.coco_json || {}) as CocoPayload;
      const labelsByName = buildStoredLabelRegions(coco);
      setSegmentationLabelsByPageId((prev) => ({ ...prev, [currentPage.id]: labelsByName }));
      return { previewUrl: url, coco, labelsByName };
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "Segmentation failed.";
      setSegmentationErrorByPageId((prev) => ({ ...prev, [currentPage.id]: message }));
      setError(message);
      return null;
    } finally {
      setSegmentingPageId((prev) => (prev === currentPage.id ? null : prev));
    }
  };

  const handleLabelAnalysisInChat = async (userText: string) => {
    if (!currentPage || !currentDocument) {
      return;
    }

    const currentDocumentId = currentDocument.id;
    const statusMessageId = makeId("msg-status-label-analysis");
    appendMessages(currentDocumentId, [
      {
        id: statusMessageId,
        role: "assistant",
        content: "Label analysis status: preparing cropped label image...",
        createdAt: Date.now(),
      },
    ]);

    const setLabelStatus = (content: string) => {
      setMessagesByDocument((prev) => {
        const list = [...(prev[currentDocumentId] ?? [])];
        const index = list.findIndex((msg) => msg.id === statusMessageId);
        if (index === -1) {
          return prev;
        }
        list[index] = { ...list[index], content };
        return { ...prev, [currentDocumentId]: list };
      });
    };

    setError(null);
    setSending(true);
    setAssistantLoadingLabel("Analyzing label");

    try {
      let labelsByName = currentSegmentationLabels;
      if (!labelsByName) {
        setLabelStatus("Label analysis status: running segmentation first...");
        const segmentation = await runSegmentationForCurrentPage();
        labelsByName = segmentation?.labelsByName ?? null;
      }

      if (!labelsByName) {
        setLabelStatus("Label analysis failed: segmentation data is unavailable.");
        return;
      }

      const label = resolveCropLabelFromPrompt(userText, labelsByName);
      if (!label) {
        const labels = availableStoredLabels(labelsByName);
        appendMessages(currentDocumentId, [
          {
            id: makeId("msg-assistant-label-analysis-no-match"),
            role: "assistant",
            content: labels.length
              ? `Label analysis failed: no label matched your request. Available labels: ${labels.join(", ")}`
              : "Label analysis failed: no labels are available on this page.",
            createdAt: Date.now(),
          },
        ]);
        setLabelStatus("Label analysis failed: no matching label found.");
        return;
      }

      const regions = labelsByName[label] || [];
      if (!regions.length) {
        setLabelStatus(`Label analysis failed: no stored coordinates found for "${label}".`);
        return;
      }

      setLabelStatus(`Label analysis status: cropping "${label}" and analyzing it...`);
      const response = await analyzeSegmentLabel({
        question: userText,
        label_name: label,
        image_b64: toBase64(currentPage.dataUrl),
        regions,
        filename: currentPage.name,
        page_id: currentPage.id,
        document_id: currentDocumentId,
        page_text: currentExtractedText || null,
      });
      appendMessages(currentDocumentId, [
        {
          id: makeId("msg-assistant-label-analysis"),
          role: "assistant",
          content: response.text,
          createdAt: Date.now(),
          imageUrl: `data:image/png;base64,${response.crop_image_b64}`,
          imageAlt: `${label} crop`,
        },
      ]);
      // What happened on the way (a fallback model, a region read twice) is
      // part of the result, in words, not an error (labelWarnings.ts).
      const notes = labelWarningsInWords(response.warnings ?? []);
      setLabelStatus(
        `${
          response.analysis_mode
            ? `Label analysis complete for "${label}" in ${response.analysis_mode} mode using ${response.model_used}.`
            : `Label analysis complete for "${label}" using ${response.model_used}.`
        }${notes ? ` ${notes}` : ""}`,
      );
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "Label analysis request failed.";
      setError(message);
      setLabelStatus(`Label analysis failed: ${message}`);
      noteProviderLimit(err);
    } finally {
      setSending(false);
      setAssistantLoadingLabel("Thinking");
    }
  };

  // A question about what the page shows: each region found for it is cropped,
  // looked at by a vision model with the page's text beside it, and shown
  // with its answer. At most three regions: each is a request to the provider.
  const handleVisualQuestionInChat = async (userText: string, topic: VisualTopic) => {
    if (!currentPage || !currentDocument) {
      return;
    }
    const documentId = currentDocument.id;
    const page = currentPage;
    const statusMessageId = makeId("msg-status-visual");
    appendMessages(documentId, [
      { id: statusMessageId, role: "assistant", content: `Looking for the ${topic.noun} on the page…`, createdAt: Date.now() },
    ]);
    const setStatus = (content: string) => {
      setMessagesByDocument((prev) => {
        const list = [...(prev[documentId] ?? [])];
        const index = list.findIndex((msg) => msg.id === statusMessageId);
        if (index === -1) {
          return prev;
        }
        list[index] = { ...list[index], content };
        return { ...prev, [documentId]: list };
      });
    };

    setError(null);
    setSending(true);
    setAssistantLoadingLabel("Looking at the page");
    try {
      let labelsByName = currentSegmentationLabels;
      if (!labelsByName) {
        setStatus("Finding the regions of the page first…");
        labelsByName = (await runSegmentationForCurrentPage())?.labelsByName ?? null;
      }
      if (!labelsByName) {
        setStatus(`The regions of the page could not be found, so the ${topic.noun} could not be looked at.`);
        return;
      }

      const { regions, found } = regionsForTopic(topic, labelsByName);
      if (!regions.length) {
        const marked = labelsFound(labelsByName);
        setStatus(
          `No ${topic.noun} was found on this page: the layout model marked ${marked || "nothing"}. Questions about the page's text can still be asked.`,
        );
        return;
      }

      const pageText = currentExtractedText;
      const models = new Set<string>();
      const notes = new Set<string>();
      for (const [index, { label, region }] of regions.entries()) {
        setStatus(`Looking at ${labelInWords(label)}${regions.length > 1 ? ` (${index + 1} of ${regions.length})` : ""}…`);
        const response = await analyzeSegmentLabel({
          question: userText,
          label_name: label,
          image_b64: toBase64(page.dataUrl),
          regions: [region],
          filename: page.name,
          page_id: page.id,
          document_id: documentId,
          page_text: pageText || null,
          describe_visually: true,
        });
        models.add(response.model_used);
        const words = labelWarningsInWords(response.warnings ?? []);
        if (words) {
          notes.add(words);
        }
        appendMessages(documentId, [
          {
            id: makeId("msg-assistant-visual"),
            role: "assistant",
            content: response.text,
            createdAt: Date.now(),
            imageUrl: `data:image/png;base64,${response.crop_image_b64}`,
            imageAlt: `${labelInWords(label)}${regions.length > 1 ? `, ${index + 1} of ${regions.length}` : ""}, cropped from the page`,
            region: {
              pageId: page.id,
              label,
              bbox: region.bbox_xyxy,
              model: response.model_used,
              where: placeOnPage(region.bbox_xyxy, naturalSizeByPageIdRef.current[page.id]) ?? undefined,
              withPageText: Boolean(pageText),
            },
          },
        ]);
      }
      const kinds = [...new Set(regions.map(({ label }) => labelInWords(label)))].join(" and ");
      setStatus(
        [
          regions.length === 1 ? `Looked at ${kinds} the layout model found on the page` : `Looked at ${regions.length} regions the layout model found on the page (${kinds})`,
          found > regions.length ? `, the ${regions.length} largest of ${found}` : "",
          `, with ${[...models].join(" and ")}.`,
          pageText ? " The page's transcription was sent along." : " The page has not been read, so its text could not help to identify what is shown.",
          notes.size ? ` ${[...notes].join(" ")}` : "",
        ].join(""),
      );
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "The region could not be looked at.";
      setError(message);
      setStatus(`The ${topic.noun} could not be looked at: ${message}`);
      noteProviderLimit(err);
    } finally {
      setSending(false);
      setAssistantLoadingLabel("Thinking");
    }
  };

  const handleSegmentationInChat = async () => {
    if (!currentPage || !currentDocument) {
      return;
    }
    const currentDocumentId = currentDocument.id;
    const statusMessageId = makeId("msg-status-seg");
    appendMessages(currentDocumentId, [
      {
        id: statusMessageId,
        role: "assistant",
        content: "Segmentation status: running page segmentation...",
        createdAt: Date.now(),
      },
    ]);

    const setSegmentationStatus = (content: string) => {
      setMessagesByDocument((prev) => {
        const list = [...(prev[currentDocumentId] ?? [])];
        const index = list.findIndex((msg) => msg.id === statusMessageId);
        if (index === -1) {
          return prev;
        }
        list[index] = { ...list[index], content };
        return { ...prev, [currentDocumentId]: list };
      });
    };

    setSending(true);
    setAssistantLoadingLabel("Segmenting page");
    try {
      const segmentation = await runSegmentationForCurrentPage();
      if (!segmentation) {
        setSegmentationStatus("Segmentation failed.");
        return;
      }
      appendMessages(currentDocumentId, [
        {
          id: makeId("msg-assistant-segmentation"),
          role: "assistant",
          content: buildSegmentationSummary(segmentation.coco),
          createdAt: Date.now(),
          imageUrl: segmentation.previewUrl,
          imageAlt: currentPage.name,
        },
      ]);
      setSegmentationStatus("Segmentation complete. Summary posted to chat.");
    } finally {
      setSending(false);
      setAssistantLoadingLabel("Thinking");
    }
  };

  const handleCropInChat = async (userText: string) => {
    if (!currentPage || !currentDocument) {
      return;
    }

    const currentDocumentId = currentDocument.id;
    const statusMessageId = makeId("msg-status-crop");
    appendMessages(currentDocumentId, [
      {
        id: statusMessageId,
        role: "assistant",
        content: "Crop status: resolving segmentation labels...",
        createdAt: Date.now(),
      },
    ]);

    const setCropStatus = (content: string) => {
      setMessagesByDocument((prev) => {
        const list = [...(prev[currentDocumentId] ?? [])];
        const index = list.findIndex((msg) => msg.id === statusMessageId);
        if (index === -1) {
          return prev;
        }
        list[index] = { ...list[index], content };
        return { ...prev, [currentDocumentId]: list };
      });
    };

    setSending(true);
    setAssistantLoadingLabel("Cropping label");
    setError(null);

    try {
      let labelsByName = currentSegmentationLabels;
      if (!labelsByName) {
        setCropStatus("Crop status: running segmentation first...");
        const segmentation = await runSegmentationForCurrentPage();
        labelsByName = segmentation?.labelsByName ?? null;
      }

      if (!labelsByName) {
        setCropStatus("Crop failed: segmentation data is unavailable.");
        return;
      }

      const label = resolveCropLabelFromPrompt(userText, labelsByName);
      if (!label) {
        const labels = availableStoredLabels(labelsByName);
        appendMessages(currentDocumentId, [
          {
            id: makeId("msg-assistant-crop-no-match"),
            role: "assistant",
            content: labels.length
              ? `Crop failed: no label matched your request. Available labels: ${labels.join(", ")}`
              : "Crop failed: no labels are available on this page.",
            createdAt: Date.now(),
          },
        ]);
        setCropStatus("Crop failed: no matching label found.");
        return;
      }

      setCropStatus(`Crop status: isolating "${label}" from the page...`);
      const cropped = await buildTransparentCropOverlay(currentPage.dataUrl, labelsByName, label);
      appendMessages(currentDocumentId, [
        {
          id: makeId("msg-assistant-crop-image"),
          role: "assistant",
          content: `Cropped ${cropped.matchCount} region${cropped.matchCount === 1 ? "" : "s"} for label "${label}".`,
          createdAt: Date.now(),
          imageUrl: cropped.imageUrl,
          imageAlt: `Crop for ${label}`,
        },
      ]);
      setCropStatus(`Crop complete for "${label}".`);
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "Crop request failed.";
      setError(message);
      setCropStatus(`Crop failed: ${message}`);
    } finally {
      setSending(false);
      setAssistantLoadingLabel("Thinking");
    }
  };

  const handleExtractTextInChat = async (options?: {
    includeDebugOutput?: boolean;
    silent?: boolean;
    userPrompt?: string;
  }): Promise<{ text: string; runId: string; authorityReport: string } | null> => {
    if (!currentPage || !currentDocument) {
      return null;
    }
    const silent = options?.silent ?? false;
    const userPrompt = options?.userPrompt ?? "";
    const currentDocumentId = currentDocument.id;

    const statusMessageId = makeId("msg-status");
    const assistantMessageId = makeId("msg-assistant-extract");
    const statusMessage: WorkspaceChatMessage = {
      id: statusMessageId,
      role: "assistant",
      content: "Extraction status: preparing OCR request...",
      createdAt: Date.now(),
    };
    const assistantMessage: WorkspaceChatMessage = {
      id: assistantMessageId,
      role: "assistant",
      content: "",
      createdAt: Date.now(),
    };
    if (!silent) {
      setMessagesByDocument((prev) => ({
        ...prev,
        [currentDocumentId]: [...(prev[currentDocumentId] ?? []), statusMessage, assistantMessage],
      }));
    }

    const setExtractionStatus = (content: string, extractionBadges?: ExtractionBadge[]) => {
      if (silent) {
        return;
      }
      setMessagesByDocument((prev) => {
        const list = [...(prev[currentDocumentId] ?? [])];
        const index = list.findIndex((msg) => msg.id === statusMessageId);
        if (index === -1) {
          return prev;
        }
        list[index] = { ...list[index], content, extractionBadges };
        return { ...prev, [currentDocumentId]: list };
      });
    };

    const pageId = currentPage.id;
    const patchRead = (patch: Partial<ReadState>) =>
      setReadStateByPageId((prev) => ({ ...prev, [pageId]: { ...(prev[pageId] ?? IDLE_READ_STATE), ...patch } }));
    patchRead({ phase: "reading", progress: null, stage: "Preparing the page", error: null });
    let follower: AbortController | null = null;

    setSending(true);
    setAssistantLoadingLabel("Extracting text");
    try {
      setExtractionStatus("Extraction status: transcribing the page...");

      // A reserved run lets this client follow its own request: lines read so
      // far, then each later step. Without one (an older backend) the page is
      // read all the same, only without live progress.
      // Before a run is reserved or anything is sent: a page the server would
      // refuse as too large is refused here, from the limits it states.
      const limitsRequest = (requestLimitsRef.current ??= getRequestLimits());
      const limits = await limitsRequest;
      if (!limits) {
        requestLimitsRef.current = null;
      }
      const refusal = pageRefusal(
        { base64Length: toBase64(currentPage.dataUrl).length, ...naturalSizeByPageIdRef.current[pageId] },
        limits,
      );
      if (refusal) {
        throw new PageRefused(refusal);
      }

      let reservedRunId: string | null = null;
      try {
        reservedRunId = await reserveRun();
      } catch {
        reservedRunId = null;
      }
      latestRunByPageRef.current[pageId] = reservedRunId;
      if (reservedRunId) {
        const runId = reservedRunId;
        const controller = new AbortController();
        follower = controller;
        runFollowersRef.current.add(controller);
        void followRun(
          runId,
          (snapshot) => {
            if (latestRunByPageRef.current[pageId] !== runId) {
              return;
            }
            setRunSnapshotByPageId((prev) => ({ ...prev, [pageId]: snapshot }));
            const events = snapshot.events ?? [];
            const stage = snapshot.run?.current_stage ?? events[events.length - 1]?.stage ?? null;
            let progress: ReadState["progress"] = null;
            for (const event of events) {
              const match = /^lines (\d+)\/(\d+)$/.exec(event.message);
              if (match) {
                progress = { done: Number(match[1]), total: Number(match[2]) };
              }
            }
            setReadStateByPageId((prev) => {
              const current = prev[pageId] ?? IDLE_READ_STATE;
              if (current.phase !== "reading") {
                return prev;
              }
              const readingLines = String(stage || "").toUpperCase() === "OCR_RUNNING";
              return {
                ...prev,
                [pageId]: {
                  ...current,
                  // Until the first count arrives the page's layout is being found, which can take a minute on a CPU.
                  stage: readingLines && !progress ? "Finding the lines on the page" : stageInWords(stage),
                  progress: readingLines ? progress : null,
                },
              };
            });
          },
          controller.signal,
        ).finally(() => runFollowersRef.current.delete(controller));
      }

      const ocrHints = resolveOcrPromptHints(userPrompt, currentMetadata);
      const requestPage = (runId: string | null) =>
        extractPageText({
          run_id: runId ?? undefined,
          document_id: currentDocumentId,
          image_id: currentDocumentId,
          page_id: pageId,
          image_b64: toBase64(currentPage.dataUrl),
          script_hint_seed: ocrHints.scriptHintSeed,
          language_hint: ocrHints.languageHint,
          ocr_backend: "auto",
          apply_proofread: false,
          metadata: currentMetadata
            ? {
                language: currentMetadata.language,
                year: currentMetadata.year,
                place_or_origin: currentMetadata.placeOrOrigin,
                script_family: currentMetadata.scriptFamily,
                document_type: currentMetadata.documentType,
                notes: currentMetadata.notes,
              }
            : undefined,
        });
      let response: Awaited<ReturnType<typeof requestPage>>;
      try {
        response = await requestPage(reservedRunId);
      } catch (refusal: unknown) {
        // The reservation was refused (expired, already used, or unknown after a
        // backend restart): nothing was read. Read once more without one.
        const refused = reservedRunId && refusal instanceof ApiError && [404, 409, 410].includes(refusal.status);
        if (!refused) {
          throw refusal;
        }
        follower?.abort();
        follower = null;
        latestRunByPageRef.current[pageId] = null;
        patchRead({ progress: null, stage: "Reading the page" });
        response = await requestPage(null);
      }
      if (follower && String(response.run_id || "") !== reservedRunId) {
        // The backend did not use the reserved run, so its stream would never end.
        follower.abort();
        follower = null;
      }

      const rawExtractedText = mergeOCRResultText(response);
      const finalText = cleanTranscription(response, rawExtractedText);
      const storedText = finalText || "";
      // Marginalia, folio numbers and stamps are shown, but kept out of the text
      // that chat, search and entity extraction work from.
      const secondaryText = cleanTranscription(response, (response.secondary_lines ?? []).join("\n"));
      const runId = String(response.run_id || "").trim();

      // The pane and the viewer work from the lines themselves when the
      // engine reports them; otherwise from the text, one row per line.
      const fallbackBackends = new Set(
        (response.warnings ?? [])
          .map((warning) => /^LINES_READ_BY_FALLBACK:([^:]+):\d+$/.exec(String(warning))?.[1])
          .filter((name): name is string => Boolean(name)),
      );
      const bodyRegions = [...(response.line_regions ?? [])]
        .filter((region) => region.lane !== "secondary")
        .sort((a, b) => a.reading_order - b.reading_order);
      const textLines: TranscriptionLine[] = bodyRegions.length
        ? bodyRegions.map((region) => ({
            id: region.region_id,
            text: region.text,
            confidence: region.confidence,
            fallbackBackend: region.backend_name && fallbackBackends.has(region.backend_name) ? region.backend_name : null,
            onPage: Array.isArray(region.bbox_xyxy),
          }))
        : finalText
            .split("\n")
            .filter((line) => line.trim())
            .map((text, index) => ({ id: `line-${index}`, text, confidence: null, fallbackBackend: null, onPage: false }));
      setPageLinesByPageId((prev) => ({ ...prev, [pageId]: bodyRegions }));
      setTextLinesByPageId((prev) => ({ ...prev, [pageId]: textLines }));
      setMarginLinesByPageId((prev) => ({ ...prev, [pageId]: secondaryText.split("\n").filter((line) => line.trim()) }));
      if (response.original_image_width && response.original_image_height) {
        const size = { width: response.original_image_width, height: response.original_image_height };
        setPageSizeByPageId((prev) => ({ ...prev, [pageId]: size }));
      }
      setBadgesByPageId((prev) => ({ ...prev, [pageId]: describeExtraction(response, rawExtractedText) }));
      patchRead({ phase: "done", progress: null, stage: null, readBy: response.model_used || null });
      if (runId) {
        // A re-read replaces the run: its names are loaded afresh when asked for.
        setLinkingByRunId((prev) => ({ ...prev, [runId]: { phase: "idle" } }));
      }

      const authorityReport = String(
        response.consolidated_report
        || response.authority_report
        || response.mention_report
        || "",
      ).trim();
      if (!finalText) {
        // The page's state follows this read, not the one before it.
        setOcrTextByPageId((prev) => ({ ...prev, [pageId]: "" }));
        setOcrRunIdByPageId((prev) => ({ ...prev, [pageId]: runId }));
        setAuthorityReportByPageId((prev) => ({ ...prev, [pageId]: authorityReport }));
        const status = getExtractionStatus(response);
        setExtractionStatus(
          `Extraction complete (${status}): no readable text detected.`,
          describeExtraction(response, rawExtractedText),
        );
        if (!silent) {
          setMessagesByDocument((prev) => {
            const list = [...(prev[currentDocumentId] ?? [])];
            const index = list.findIndex((msg) => msg.id === assistantMessageId);
            if (index === -1) {
              return prev;
            }
            list[index] = { ...list[index], content: "No readable text detected on this page." };
            return { ...prev, [currentDocumentId]: list };
          });
        }
        return null;
      }

      setOcrTextByPageId((prev) => ({ ...prev, [currentPage.id]: storedText }));
      setOcrRunIdByPageId((prev) => ({ ...prev, [currentPage.id]: runId }));
      setAuthorityReportByPageId((prev) => ({ ...prev, [currentPage.id]: authorityReport }));

      if (!silent) {
        setMessagesByDocument((prev) => ({
          ...prev,
          [currentDocumentId]: (prev[currentDocumentId] ?? []).map((msg) =>
            msg.id === assistantMessageId
              ? {
                  ...msg,
                  content: `The transcription is in the Transcription pane: ${textLines.length} ${textLines.length === 1 ? "line" : "lines"}.`,
                }
              : msg,
          ),
        }));
      }
      const status = getExtractionStatus(response);
      const pipelineBits = [
        typeof response.chunks_count === "number" ? `${response.chunks_count} chunks` : "",
        typeof response.mentions_count === "number" ? `${response.mentions_count} mentions` : "",
      ].filter(Boolean);
      const readBy = response.model_used ? ` Read by ${response.model_used}.` : "";
      setExtractionStatus(
        pipelineBits.length
          ? `Extraction complete (${status}).${readBy} Knowledge pipeline: ${pipelineBits.join(", ")}.`
          : `Extraction complete (${status}).${readBy}`,
        describeExtraction(response, rawExtractedText),
      );
      return { text: storedText, runId, authorityReport };
    } catch (err: unknown) {
      // A page refused before sending (PageRefused) says why; a 413 from the
      // server carries its own sentence (the JSON or the pixel limit), shown
      // alone: the size advice was prefixed to both, wrong for the pixels.
      const message = err instanceof Error ? err.message : "request failed";
      setExtractionStatus(`Extraction failed: ${message}`);
      patchRead({ phase: "failed", progress: null, stage: null, error: message });
      // A read that failed may never have claimed its run; its stream would stay open for an hour.
      follower?.abort();
      if (!silent) {
        setError(message);
      }
      if (!silent) {
        // The status message carries the failure; drop the empty answer bubble.
        setMessagesByDocument((prev) => ({
          ...prev,
          [currentDocumentId]: (prev[currentDocumentId] ?? []).filter(
            (msg) => msg.id !== assistantMessageId || msg.content,
          ),
        }));
      }
      return null;
    } finally {
      setSending(false);
      setAssistantLoadingLabel("Thinking");
    }
  };

  const handleTranslateInChat = async (userText: string, questionShown = false) => {
    if (!currentPage || !currentDocument) {
      return;
    }
    const userRequest = userText.trim() || "translate to english";
    let sourceText = String(currentExtractedText || "").trim();
    let pageContext: { transcript: string; runId: string; authorityReport: string } | undefined;
    if (!sourceText) {
      const extracted = await handleExtractTextInChat({ includeDebugOutput: false, silent: true });
      sourceText = String(extracted?.text || "").trim();
      if (extracted) {
        pageContext = { transcript: extracted.text, runId: extracted.runId, authorityReport: extracted.authorityReport };
      }
    }

    if (!sourceText) {
      appendMessages(currentDocument.id, [
        {
          id: makeId("msg-assistant-translate-empty"),
          role: "assistant",
          content: "No extracted text is available to translate.",
          createdAt: Date.now(),
        },
      ]);
      return;
    }

    const prompt = buildEnglishTranslationPrompt(userRequest, sourceText, currentMetadata);
    await sendPromptToChat(prompt, {
      displayText: userRequest,
      attachImage: false,
      loadingLabel: "Translating",
      modelOverride: taskModels.translation_model,
      chatStage: "translation",
      historyForModel: [],
      pageContext,
      questionShown,
    });
  };

  const handleEntityQuestionInChat = async (userText: string, questionShown = false) => {
    if (!currentPage || !currentDocument) {
      return;
    }
    let sourceText = String(currentExtractedText || "").trim();
    let authorityReport = String(currentAuthorityReport || "").trim();
    let runId = String(currentOcrRunId || "").trim();

    if (!sourceText || !runId) {
      const extracted = await handleExtractTextInChat({ includeDebugOutput: false, silent: true });
      sourceText = String(extracted?.text || sourceText || "").trim();
      authorityReport = String(extracted?.authorityReport || authorityReport || "").trim();
      runId = String(extracted?.runId || runId || "").trim();
    } else if (!authorityReport && runId) {
      try {
        const authorityPayload = await fetchAuthorityReport(runId);
        authorityReport = String(authorityPayload.report || "").trim();
        if (authorityReport) {
          setAuthorityReportByPageId((prev) => ({ ...prev, [currentPage.id]: authorityReport }));
        }
      } catch {
        authorityReport = "";
      }
    }

    if (!sourceText) {
      appendMessages(currentDocument.id, [
        {
          id: makeId("msg-assistant-entities-empty"),
          role: "assistant",
          content: "No extracted text is available for entity analysis.",
          createdAt: Date.now(),
        },
      ]);
      return;
    }
    const prompt = buildContextualUserPrompt(userText, {
      sourceText,
      authorityReport: authorityReport || "(no authority report available)",
      mode: "entities",
    });
    await sendPromptToChat(prompt, {
      displayText: userText,
      attachImage: false,
      loadingLabel: "Checking entities",
      chatStage: "entity_qa",
      historyForModel: [],
      pageContext: { transcript: sourceText, runId, authorityReport },
      questionShown,
    });
  };

  // Followers of finished or abandoned runs are stopped when the workspace closes.
  useEffect(() => {
    const followers = runFollowersRef.current;
    return () => {
      followers.forEach((controller) => controller.abort());
    };
  }, []);

  const currentPageId = currentPage?.id ?? null;
  const shownRegion = regionPreview ?? regionPinned?.region ?? null;
  const citedRegionOnPage = shownRegion && shownRegion.pageId === currentPageId ? shownRegion.bbox : null;
  const currentReadState: ReadState = (() => {
    const stored = currentPageId ? readStateByPageId[currentPageId] : undefined;
    if (stored) {
      return stored;
    }
    // A page read before this session's pane state existed still has its text.
    return currentExtractedText ? { ...IDLE_READ_STATE, phase: "done" } : IDLE_READ_STATE;
  })();
  const currentTextLines: TranscriptionLine[] = useMemo(() => {
    const stored = currentPageId ? textLinesByPageId[currentPageId] : undefined;
    if (stored) {
      return stored;
    }
    return currentExtractedText
      .split("\n")
      .filter((line) => line.trim())
      .map((text, index) => ({ id: `line-${index}`, text, confidence: null, fallbackBackend: null, onPage: false }));
  }, [currentPageId, textLinesByPageId, currentExtractedText]);
  const currentLinking: LinkingState = currentOcrRunId ? linkingByRunId[currentOcrRunId] ?? { phase: "idle" } : { phase: "idle" };
  const reading = currentReadState.phase === "reading";
  const findingRegions = Boolean(currentPageId) && segmentingPageId === currentPageId;

  // Sets state only when the report arrives (or fails).
  const fetchLinking = (runId: string) => {
    fetchLinkingReport(runId)
      .then((report) => setLinkingByRunId((prev) => ({ ...prev, [runId]: { phase: "ready", report } })))
      .catch((err: unknown) =>
        setLinkingByRunId((prev) => ({
          ...prev,
          [runId]: { phase: "failed", error: linkingFailure(err) },
        })),
      );
  };

  // Retry, from the names panel.
  const loadLinking = (runId: string) => {
    setLinkingByRunId((prev) => ({ ...prev, [runId]: { phase: "loading" } }));
    fetchLinking(runId);
  };

  // The names of a run are fetched when its panel is first opened. The run
  // stays "idle" while they are fetched (the panel shows idle as loading), so
  // the effect sets no state itself (react-hooks/set-state-in-effect); the ref
  // remembers which idle entry was fetched for, so each is fetched once, and a
  // re-read, which puts a new idle entry in its place, is fetched again.
  const linkingFetchedForRef = useRef(new Map<string, LinkingState | undefined>());
  useEffect(() => {
    if (pane !== "names" || !currentOcrRunId) {
      return;
    }
    const entry = linkingByRunId[currentOcrRunId];
    if ((entry?.phase ?? "idle") !== "idle") {
      return;
    }
    const fetched = linkingFetchedForRef.current;
    if (fetched.has(currentOcrRunId) && fetched.get(currentOcrRunId) === entry) {
      return;
    }
    fetched.set(currentOcrRunId, entry);
    fetchLinking(currentOcrRunId);
  }, [pane, currentOcrRunId, linkingByRunId]);

  // ── The open document, kept in this browser (task T) ──────────────────
  // workspaceStore.ts keeps the selected document in IndexedDB; the record is
  // built and checked by workspacePersistence.ts. Loaded once on mount: it
  // sends no request. Saved a moment after the state settles, never while a
  // read or a reply is under way, so a half-finished one is never kept.
  const [keepStatus, setKeepStatus] = useState<StoreStatus | null>(null);
  const [restoreDone, setRestoreDone] = useState(false);
  // The document whose page images are in storage: only the record is
  // rewritten for it; another document replaces them.
  const storedDocumentIdRef = useRef<string | null>(null);
  const documentCountRef = useRef(0);
  useEffect(() => {
    documentCountRef.current = documents.length;
  }, [documents.length]);

  useEffect(() => {
    let cancelled = false;
    void loadWorkspace().then(({ snapshot, status }) => {
      if (cancelled) {
        return;
      }
      setKeepStatus(status);
      // Pages opened while the store was being read win over the kept ones.
      if (snapshot && documentCountRef.current === 0) {
        const maps = stateFromReadings(snapshot.readings);
        const doc = snapshot.document;
        storedDocumentIdRef.current = doc.id;
        setDocuments([doc]);
        setSelectedDocumentId(doc.id);
        setPageIndexByDocument({ [doc.id]: snapshot.pageIndex });
        setZoomByDocument({ [doc.id]: snapshot.zoom });
        setMessagesByDocument({ [doc.id]: snapshot.messages });
        setOcrTextByPageId(maps.text);
        setOcrRunIdByPageId(maps.runId);
        setAuthorityReportByPageId(maps.authorityReport);
        setPageLinesByPageId(maps.lines);
        setTextLinesByPageId(maps.textLines);
        setMarginLinesByPageId(maps.marginLines);
        setPageSizeByPageId(maps.frame);
        setBadgesByPageId(maps.badges);
        setRunSnapshotByPageId(maps.steps);
        setLinkingByRunId(maps.names as Record<string, LinkingState>);
        setSegmentationLabelsByPageId(snapshot.regions);
        setReadStateByPageId(
          Object.fromEntries(
            Object.entries(maps.readState).map(([pageId, read]) => [pageId, { ...IDLE_READ_STATE, phase: "done", readBy: read.readBy }]),
          ),
        );
      }
      setRestoreDone(true);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const anyPageReading = Object.values(readStateByPageId).some((read) => read.phase === "reading");
  useEffect(() => {
    if (!restoreDone || !currentDocument || sending || anyPageReading) {
      return;
    }
    const doc = currentDocument;
    const timer = window.setTimeout(() => {
      const readings = readingsFromState(
        doc.pages.map((page) => page.id),
        {
          text: ocrTextByPageId,
          runId: ocrRunIdByPageId,
          authorityReport: authorityReportByPageId,
          readState: readStateByPageId,
          lines: pageLinesByPageId,
          textLines: textLinesByPageId,
          marginLines: marginLinesByPageId,
          frame: pageSizeByPageId,
          badges: badgesByPageId,
          steps: runSnapshotByPageId,
          names: linkingByRunId as PageStateMaps["names"],
        },
      );
      const snapshot: WorkspaceSnapshot = {
        document: doc,
        pageIndex: pageIndexByDocument[doc.id] ?? 0,
        zoom: zoomByDocument[doc.id] ?? 1,
        messages: (messagesByDocument[doc.id] ?? []).filter((message) => message.content || message.imageUrl),
        readings,
        regions: segmentationLabelsByPageId,
      };
      const withPages = storedDocumentIdRef.current !== doc.id;
      void saveWorkspace(snapshot, withPages).then((status) => {
        if (status === "kept") {
          storedDocumentIdRef.current = doc.id;
        }
        setKeepStatus(status);
      });
    }, 400);
    return () => window.clearTimeout(timer);
  }, [
    restoreDone,
    currentDocument,
    sending,
    anyPageReading,
    pageIndexByDocument,
    zoomByDocument,
    messagesByDocument,
    ocrTextByPageId,
    ocrRunIdByPageId,
    authorityReportByPageId,
    readStateByPageId,
    pageLinesByPageId,
    textLinesByPageId,
    marginLinesByPageId,
    pageSizeByPageId,
    badgesByPageId,
    runSnapshotByPageId,
    linkingByRunId,
    segmentationLabelsByPageId,
  ]);

  /** "Close document": the document leaves the workspace and this browser's storage. */
  const closeCurrentDocument = () => {
    if (!currentDocument) {
      return;
    }
    const closing = currentDocument.id;
    const rest = documents.filter((doc) => doc.id !== closing);
    storedDocumentIdRef.current = null;
    void clearWorkspace();
    setDocuments(rest);
    setSelectedDocumentId(rest[0]?.id ?? null);
    setMessagesByDocument((prev) => {
      const next = { ...prev };
      delete next[closing];
      return next;
    });
    focusWhenShown("[data-open-pages]");
  };

  const choosePages = () => {
    dialogOpenerRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    uploadInputRef.current?.click();
  };

  const readPage = () => {
    if (!currentPage || sending) {
      return;
    }
    setPane((value) => (value === "page" ? "text" : value));
    void handleExtractTextInChat({ silent: true });
  };

  const findRegions = async () => {
    if (!currentPage || findingRegions) {
      return;
    }
    const found = await runSegmentationForCurrentPage();
    if (found) {
      setShowSegmentationOverlay(true);
    }
    // The button had focus, was disabled while the regions were found, and is
    // replaced by the legend when they are: focus fell to the document body.
    // Put it on the legend, or back on the button if nothing was found.
    focusWhenShown("#pane-page details > summary, #pane-page [data-find-regions]");
  };

  const translate = () => {
    // On a phone the transcription and the conversation are tabs: showing the
    // Ask tab hides the Translate button, and focus fell to the document body.
    // Put it on the question box, where the translation is announced.
    if (!window.matchMedia("(min-width: 768px)").matches && document.activeElement instanceof HTMLElement) {
      document.activeElement.blur();
    }
    setPane("ask");
    focusWhenShown("#ask-input");
    void handleTranslateInChat("Translate this page into English.");
  };

  if (!clientReady) {
    return (
      <div className="flex h-dvh items-center justify-center bg-ground text-sm text-ink-muted" suppressHydrationWarning>
        Opening the workspace
      </div>
    );
  }

  const pageCount = currentDocument?.pages.length ?? 0;
  const metadataLine = currentMetadata
    ? [currentMetadata.language, currentMetadata.year, currentMetadata.placeOrOrigin, currentMetadata.scriptFamily, currentMetadata.documentType]
        .map((value) => String(value || "").trim())
        .filter(Boolean)
        .join(" · ")
    : "";
  const panel: "ask" | "names" | "run" | "about" = pane === "names" || pane === "run" || pane === "about" ? pane : "ask";
  // Names only, one per row, as the panel counts them (titles, roles and dates are listed apart).
  const namesCount =
    currentLinking.phase === "ready" ? groupMentions(splitMentions(currentLinking.report.mention_results ?? []).names).length : null;
  const tabs: { id: WorkspacePane; label: string; only?: string }[] = [
    { id: "page", label: "Page", only: "md:hidden" },
    { id: "text", label: "Transcription", only: "md:hidden" },
    { id: "ask", label: "Ask" },
    { id: "names", label: namesCount === null ? "Names" : `Names ${namesCount}` },
    { id: "run", label: "Steps" },
    { id: "about", label: "Document" },
  ];
  // From 768px the conversation and the other panels are listed down the
  // sidebar and shown in the middle; the page and its transcription stay open
  // on the right. The row of tabs above is what a phone has instead.
  const sidebarItems: SidebarItem[] = [
    { id: "ask", label: "Ask", icon: "ask", controls: "pane-panel" },
    { id: "names", label: "Names", icon: "names", count: namesCount, controls: "pane-panel" },
    { id: "run", label: "Steps", icon: "steps", controls: "pane-panel" },
    { id: "about", label: "Document", icon: "document", controls: "pane-panel" },
  ];
  const PANE_REGION: Record<WorkspacePane, string> = {
    page: "pane-page",
    text: "pane-text",
    ask: "pane-panel",
    names: "pane-panel",
    run: "pane-panel",
    about: "pane-panel",
  };
  // Left and right move between the tabs on show, as the tab pattern expects; only the selected tab is a tab stop.
  const onTabKey = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft" && event.key !== "Home" && event.key !== "End") {
      return;
    }
    const shown = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]')).filter(
      (tab) => tab.offsetParent !== null,
    );
    const at = shown.indexOf(document.activeElement as HTMLButtonElement);
    if (at === -1 || !shown.length) {
      return;
    }
    event.preventDefault();
    const next =
      event.key === "Home" ? 0 : event.key === "End" ? shown.length - 1 : (at + (event.key === "ArrowRight" ? 1 : -1) + shown.length) % shown.length;
    shown[next].focus();
    shown[next].click();
  };
  const tabButton = (tab: { id: WorkspacePane; label: string; only?: string }, selected: boolean, group: string) => (
    <button
      key={tab.id}
      id={`${group}-tab-${tab.id}`}
      type="button"
      role="tab"
      aria-selected={selected}
      aria-controls={PANE_REGION[tab.id]}
      tabIndex={selected ? 0 : -1}
      onClick={() => setPane(tab.id)}
      className={`relative -mb-px h-11 flex-none whitespace-nowrap border-b-2 px-1 text-sm outline-none focus-visible:ring-2 focus-visible:ring-brand ${
        selected ? "border-ink font-semibold text-ink" : "border-transparent text-ink-muted hover:text-ink"
      } ${tab.only ?? ""}`}
    >
      {tab.label}
    </button>
  );

  // aria-disabled, not disabled, at the first and last page: a button that is
  // disabled while it has focus drops a keyboard user on the document body.
  const pageNav =
    currentDocument && pageCount > 0 ? (
      <div className="flex items-center">
        <Button
          variant="quiet"
          className="w-8 px-0"
          aria-label="Previous page"
          aria-disabled={currentPageIndex <= 0 || undefined}
          onClick={() => {
            if (currentPageIndex > 0) {
              updateCurrentPageIndex(currentPageIndex - 1);
            }
          }}
        >
          <Icon name="chevron-left" />
        </Button>
        <select
          aria-label="Go to page"
          value={currentPageIndex}
          onChange={(event) => updateCurrentPageIndex(Number(event.target.value))}
          className="h-8 rounded-md bg-transparent px-1 text-sm tabular-nums outline-none hover:bg-active focus-visible:ring-2 focus-visible:ring-brand"
        >
          {currentDocument.pages.map((page, index) => (
            <option key={page.id} value={index}>
              Page {index + 1} of {pageCount}
            </option>
          ))}
        </select>
        <Button
          variant="quiet"
          className="w-8 px-0"
          aria-label="Next page"
          aria-disabled={currentPageIndex >= pageCount - 1 || undefined}
          onClick={() => {
            if (currentPageIndex < pageCount - 1) {
              updateCurrentPageIndex(currentPageIndex + 1);
            }
          }}
        >
          <Icon name="chevron-right" />
        </Button>
      </div>
    ) : null;

  // A fixed-height shell: its panes scroll, the page does not. Below 30rem of
  // height (a phone on its side, or a small window at 200% zoom) the panes
  // would be slits, so the shell keeps that height and the page scrolls.
  return (
    <div className="flex h-dvh min-h-[30rem] bg-ground text-ink">
      {/* Down the left from 768px: the product, the panes and the document's pages. */}
      <WorkspaceSidebar
        inert={Boolean(pendingUpload)}
        expanded={sidebarExpanded}
        onToggle={() => setSidebarChoice(sidebarExpanded ? "narrow" : "wide")}
        items={sidebarItems}
        selectedId={panel}
        onSelect={(id) => setPane(id as WorkspacePane)}
        pages={currentDocument?.pages ?? []}
        currentPageIndex={currentPageIndex}
        onSelectPage={updateCurrentPageIndex}
        onOpenPages={choosePages}
      />
      <div className="flex min-w-0 flex-1 flex-col">
      {/* A page change is otherwise silent for a screen reader: the buttons keep
          focus and the new page is an image. Announced when it changes. */}
      <p role="status" className="sr-only">
        {currentPage ? `Page ${currentPageIndex + 1} of ${pageCount}: ${currentPage.name}` : ""}
      </p>
      <input
        ref={uploadInputRef}
        type="file"
        accept="image/*"
        multiple
        className="sr-only"
        tabIndex={-1}
        aria-hidden="true"
        onChange={handleUpload}
      />

      {/* The frame: product, document and page on the left; the page's one job on the right. */}
      <header inert={pendingUpload ? true : undefined} className="flex h-12 flex-none items-center gap-3 px-4">
        {/* On a phone the product is named here; from 768px the sidebar names it. */}
        <Mark className="md:hidden" />
        <span className="hidden font-text text-lg leading-none sm:inline md:hidden">ArchAI</span>
        <span aria-hidden="true" className="hidden h-5 w-px bg-line sm:block md:hidden" />
        <h1 className="min-w-0 truncate font-text text-xl leading-none">{currentDocument ? currentDocument.name : "Manuscript workspace"}</h1>
        {documents.length > 1 ? (
          <select
            aria-label="Switch document"
            value={currentDocument?.id ?? ""}
            onChange={(event) => selectDocument(event.target.value)}
            className="h-8 max-w-40 rounded-md border border-field bg-sheet px-2 text-sm outline-none focus-visible:ring-2 focus-visible:ring-brand"
          >
            {documents.map((doc) => (
              <option key={doc.id} value={doc.id}>
                {doc.name}
              </option>
            ))}
          </select>
        ) : null}
        {metadataLine ? <p className="hidden min-w-0 truncate text-sm text-ink-muted lg:block">{metadataLine}</p> : null}

        <div className="ml-auto flex flex-none items-center gap-2">
          {pageNav ? <div className="hidden sm:block">{pageNav}</div> : null}
          {/* From 768px "Open pages" is in the sidebar. */}
          <Button variant="secondary" data-open-pages onClick={choosePages} className="md:hidden">
            <Icon name="upload" /> <span className="hidden sm:inline">Open pages</span>
            <span className="sr-only sm:hidden">Open pages</span>
          </Button>
          {currentPage ? (
            <Button variant="primary" onClick={readPage} disabled={sending} title={sending && !reading ? "Another request is still running" : undefined}>
              {reading ? "Reading" : currentTextLines.length ? "Read again" : "Read page"}
            </Button>
          ) : null}
        </div>
      </header>

      <div inert={pendingUpload ? true : undefined}>
        <BackendStatusBanner recheckAfter={modelsAnswered} />
      </div>

      <div inert={pendingUpload ? true : undefined} className="flex min-h-0 flex-1 flex-col gap-3 px-2 pb-2 md:flex-row md:pl-3">
        {/* On a phone: one region at a time, chosen here. */}
        <div
          role="tablist"
          aria-label="Workspace"
          onKeyDown={onTabKey}
          className="flex flex-none gap-5 overflow-x-auto rounded-2xl border border-line bg-sheet px-5 [scrollbar-width:none] md:hidden"
        >
          {tabs.map((tab) => tabButton(tab, pane === tab.id, "all"))}
        </div>

        {/* In the middle: the conversation, or the panel chosen in the sidebar. */}
        <div
          className={`min-h-0 min-w-0 flex-1 flex-col rounded-2xl border border-line bg-sheet md:flex ${
            pane === "ask" || pane === "names" || pane === "run" || pane === "about" ? "flex" : "hidden"
          }`}
        >
          <div id="pane-panel" role="tabpanel" aria-label={tabs.find((tab) => tab.id === panel)?.label} className="min-h-0 flex-1 overflow-y-auto">
                {panel === "ask" ? (
                  <ChatPanel
                    messages={currentMessages}
                    sending={sending}
                    asking={sending && !reading && !findingRegions}
                    loadingLabel={assistantLoadingLabel}
                    error={error}
                    input={input}
                    onInput={setInput}
                    onSend={() => void sendMessage()}
                    onClear={clearConversation}
                    disabledReason={
                      !currentDocument
                        ? "Open a document to ask about it"
                        : !selectedModel
                          ? "No chat model is available"
                          : (chatNotice(chatProvider)?.disabledReason ?? null)
                    }
                    notice={chatNotice(chatProvider)?.sentence ?? null}
                    announcement={replyAnnouncement}
                    hasTranscription={currentTextLines.length > 0}
                    waitNote={shownWait.note}
                    askHeld={shownWait.holdsAsk}
                    lines={currentTextLines}
                    runId={currentOcrRunId || null}
                    pinnedLineIds={citedPinned}
                    pageId={currentPageId}
                    pinnedRegionId={regionPinned?.messageId ?? null}
                    onPreviewRegion={setRegionPreview}
                    onPinRegion={(messageId, region) => {
                      const same = regionPinned?.messageId === messageId;
                      setRegionPinned(same ? null : { messageId, region });
                      // On a phone the page is not beside the answer: show it (the Ask tab leads back).
                      if (!same && !window.matchMedia("(min-width: 768px)").matches) {
                        setPane("page");
                      }
                    }}
                    onPreviewLines={setCitedPreview}
                    onPinLines={(ids) => {
                      const same = citedPinned !== null && citedPinned.join(" ") === ids.join(" ");
                      setCitedPinned(same ? null : ids);
                      if (!same && ids.length) {
                        setScrollToLineId(ids[0]);
                        // On a phone neither the page nor the transcription is
                        // beside the answer, and a tap lit nothing that could be
                        // seen: show the transcription, with focus on the first
                        // cited line (the Ask tab leads back).
                        if (!window.matchMedia("(min-width: 768px)").matches) {
                          // The tapped button is about to be hidden; let go of it,
                          // or focusWhenShown would see it still focused and wait.
                          if (document.activeElement instanceof HTMLElement) {
                            document.activeElement.blur();
                          }
                          setPane("text");
                          focusWhenShown(`[data-line-id="${CSS.escape(ids[0])}"] button`);
                        }
                      }
                    }}
                  />
                ) : null}
                {panel !== "ask" ? (
                  // The other panels keep the conversation's measure, centred in the column.
                  <div className="mx-auto w-full max-w-3xl">
                    {panel === "names" ? (
                      <EntitiesPanel
                        state={currentLinking}
                        hasRun={Boolean(currentOcrRunId)}
                        onRetry={() => currentOcrRunId && loadLinking(currentOcrRunId)}
                      />
                    ) : null}
                    {panel === "about" ? (
                      <DocumentPanel document={currentDocument} keep={keepStatus} onClose={closeCurrentDocument} />
                    ) : null}
                    {panel === "run" ? (
                      <RunPanel snapshot={currentPageId ? runSnapshotByPageId[currentPageId] ?? null : null} runId={currentOcrRunId || null} />
                    ) : null}
                  </div>
                ) : null}
          </div>
        </div>

        {/* On the right: the page, and its transcription underneath it. */}
        <div
          className={`min-h-0 min-w-0 flex-col gap-3 md:flex md:w-[360px] md:flex-none lg:w-[440px] xl:w-[520px] 2xl:w-[600px] ${
            pane === "page" || pane === "text" ? "flex flex-1" : "hidden"
          }`}
        >
          {/* The page, on a well one step darker than the frame. */}
          <div
            id="pane-page"
            role="group"
            aria-label="Page"
            className={`min-h-0 min-w-0 flex-col md:flex md:flex-[1.15] ${pane === "page" ? "flex flex-1" : "hidden"}`}
          >
            <div className="relative min-h-0 flex-1">
              {/* Before the viewer in the DOM, so Tab reaches it before the zoom bar at
                  the bottom of the page, as it is placed; z-10 keeps it painted on top. */}
              {currentPage && !currentSegmentedPreview ? (
                <div className="absolute left-4 top-4 z-10">
                  <Button data-find-regions variant="secondary" onClick={() => void findRegions()} disabled={findingRegions || sending}>
                    {findingRegions ? "Finding regions" : "Find layout regions"}
                  </Button>
                </div>
              ) : null}
              <PageViewer
                page={currentPage}
                onNaturalSize={(id, width, height) => {
                  naturalSizeByPageIdRef.current[id] = { width, height };
                }}
                zoom={currentZoom}
                onZoom={updateZoom}
                regions={currentSegmentationLabels}
                showRegions={showSegmentationOverlay}
                onShowRegions={setShowSegmentationOverlay}
                lines={currentPageId ? pageLinesByPageId[currentPageId] ?? [] : []}
                pageSize={currentPageId ? pageSizeByPageId[currentPageId] ?? null : null}
                activeLineId={activeLineId}
                citedLineIds={citedLineIds}
                citedRegion={citedRegionOnPage}
                revealRegionKey={regionPinned && regionPinned.region.pageId === currentPageId ? regionPinned.messageId : null}
                onActiveLine={setActiveLineId}
                onSelectLine={(id) => {
                  setActiveLineId(id);
                  setScrollToLineId(id);
                  setPane((value) => (value === "page" ? "text" : value));
                }}
                onOpenPages={choosePages}
                onDropFiles={(files) => void openFiles(files)}
                openError={openError}
                pageNav={pageNav}
              />
              {currentSegmentationError ? (
                <p role="alert" className="absolute inset-x-4 top-14 rounded-md border border-line bg-sheet px-3 py-2 text-sm text-negative">
                  Layout regions could not be found. {currentSegmentationError}
                </p>
              ) : null}
            </div>
          </div>

          {/* The page's text, under the page: a line and its place light up together. */}
          <div
            id="pane-text"
            className={`min-h-0 min-w-0 flex-col rounded-2xl border border-line bg-sheet md:flex md:flex-1 ${pane === "text" ? "flex flex-1" : "hidden"}`}
          >
            <TranscriptionPane
              pageName={currentPage?.name ?? null}
              state={currentReadState}
              lines={currentTextLines}
              marginLines={currentPageId ? marginLinesByPageId[currentPageId] ?? [] : []}
              badges={
                currentPageId
                  ? withIndexBadge(badgesByPageId[currentPageId] ?? [], runSnapshotByPageId[currentPageId]?.events)
                  : []
              }
              activeLineId={activeLineId}
              citedLineIds={citedLineIds}
              scrollToLineId={scrollToLineId}
              onActiveLine={setActiveLineId}
              onRead={readPage}
              onTranslate={translate}
              busy={sending}
            />
          </div>
        </div>
      </div>
      </div>

      {pendingUpload ? (
        <MetadataDialog
          draft={metadataDraft}
          pageCount={pendingUpload.pages.length}
          error={metadataError}
          onChange={setMetadataDraft}
          onCancel={cancelPendingUpload}
          onSave={commitPendingUpload}
        />
      ) : null}
    </div>
  );
}
