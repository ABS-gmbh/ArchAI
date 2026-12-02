"use client";

import { Fragment, type ReactNode, useEffect, useId, useRef } from "react";
import Image from "next/image";

import type { AnswerRegion, WorkspaceChatMessage } from "@/lib/workspace/types";

import { describeVerification } from "./chatAnswer";
import { followsTheChange, isAtEnd } from "./conversationScroll";
import { splitEmphasis } from "./answerMarkup";
import { type ChatAuthority, authorityInWords, authorityLinks, regionInWords, uncitedNote } from "./answerSources";
import { type ChatCitation, type ChatSource, citationLineIds, citedSourceList, describeCitation, splitCitations } from "./citations";
import { ExtractionBadges } from "./ExtractionBadges";
import { RetrievalBadges } from "./RetrievalBadges";
import { Button, Icon } from "./ui";

interface ChatPanelProps {
  messages: WorkspaceChatMessage[];
  /** Any request is running (a question, a page read, a region search): the composer is off. */
  sending: boolean;
  /** A question is being answered. */
  asking: boolean;
  loadingLabel: string;
  error: string | null;
  input: string;
  onInput: (value: string) => void;
  onSend: () => void;
  onClear: () => void;
  /** Why the composer is off, in words; null when a question can be asked. */
  disabledReason: string | null;
  /** Said at the top of the panel before anything is asked: the chat provider refused the key, or did not answer. */
  notice?: string | null;
  /** Said once to screen readers when a reply ends. */
  announcement: string;
  hasTranscription: boolean;
  /** Said beside Ask while the provider asks the reader to wait ("Ask again in 5 s", "You can ask again at 14:32"). */
  waitNote?: string | null;
  /** Ask is held until a short provider wait has passed; the box stays usable. */
  askHeld?: boolean;
  /** The page's lines, numbered as in the transcription, and the run they were read in: what an answer's [n] can point at. */
  lines?: readonly { id: string }[];
  runId?: string | null;
  /** The lines kept lit by a click on a [n], or null. */
  pinnedLineIds?: readonly string[] | null;
  /** Light up these lines while a [n] has focus or the pointer; null when it loses them. */
  onPreviewLines?: (ids: string[] | null) => void;
  /** A click on a [n]: keep its lines lit (a second click lets them go). */
  onPinLines?: (ids: string[]) => void;
  /** The page shown: only a region of this page can be lit on it. */
  pageId?: string | null;
  /** The answer whose region is kept lit by a click, or null. */
  pinnedRegionId?: string | null;
  /** Light up a picture answer's region while its entry has focus or the pointer; null when it loses them. */
  onPreviewRegion?: (region: AnswerRegion | null) => void;
  /** A click on a picture answer's region: keep it lit (a second click lets it go). */
  onPinRegion?: (messageId: string, region: AnswerRegion) => void;
}

interface CitationProps {
  lines: readonly { id: string }[];
  runId: string | null;
  pinnedKey: string | null;
  onPreviewLines: (ids: string[] | null) => void;
  onPinLines: (ids: string[]) => void;
}

/** One [n] that stands for lines of the page: a button that lights them up. */
function CitationButton({
  source,
  where,
  lineIds,
  children,
  pinnedKey,
  onPreviewLines,
  onPinLines,
  className,
}: { source: ChatSource; where: string | null; lineIds: string[]; children: ReactNode; className: string } & Pick<
  CitationProps,
  "pinnedKey" | "onPreviewLines" | "onPinLines"
>) {
  return (
    <button
      type="button"
      aria-label={`Source ${source.label}: ${where} of the page`}
      aria-pressed={pinnedKey === lineIds.join(" ")}
      onFocus={() => onPreviewLines(lineIds)}
      onBlur={() => onPreviewLines(null)}
      onMouseEnter={() => onPreviewLines(lineIds)}
      onMouseLeave={() => onPreviewLines(null)}
      onClick={() => onPinLines(lineIds)}
      className={`rounded-sm outline-none focus-visible:ring-2 focus-visible:ring-brand aria-pressed:bg-brand-wash ${className}`}
    >
      {children}
    </button>
  );
}

/**
 * A model's text with its emphasis marks read as emphasis (answerMarkup.ts):
 * *quoted* is set in italics and **named** in bold, not shown with its
 * asterisks. *children* renders the text of each run, so an answer's [n]
 * inside an emphasised run is still a button.
 */
function Marked({ text, children = (run) => run }: { text: string; children?: (run: string) => ReactNode }) {
  return (
    <>
      {splitEmphasis(text).map((part, index) => {
        const run = children(part.text);
        if (part.kind === "text") {
          return <Fragment key={index}>{run}</Fragment>;
        }
        if (part.kind === "em") {
          return <em key={index}>{run}</em>;
        }
        return (
          <strong key={index} className="font-semibold">
            {part.kind === "strong-em" ? <em>{run}</em> : run}
          </strong>
        );
      })}
    </>
  );
}

/** The answer's text, each [n] that stands for lines of this page a button; any other label stays as written. */
function CitedAnswer({
  text,
  sources,
  citations,
  ...props
}: { text: string; sources: readonly ChatSource[]; citations: readonly ChatCitation[] } & CitationProps) {
  const byLabel = new Map(sources.map((source) => [source.label, source]));
  // The backend lists the answer's labels in the order they appear, each with
  // the lines the answer quoted where it could tell them: the n-th label here
  // is its n-th entry. The runs are rendered in order, so a count will do.
  let nth = 0;
  const cited = (run: string) =>
    splitCitations(run).map((part, index) => {
      if (part.kind === "text") {
        return <Fragment key={index}>{part.text}</Fragment>;
      }
      return (
        <Fragment key={index}>
          [
          {part.labels.map((label, at) => {
            const source = byLabel.get(label);
            const citation = citations[nth++];
            const lineIds = citationLineIds(source, citation, props.lines, props.runId);
            const separator = at ? ", " : "";
            if (!source || !lineIds.length) {
              return (
                <Fragment key={at}>
                  {separator}
                  {label}
                </Fragment>
              );
            }
            return (
              <Fragment key={at}>
                {separator}
                <CitationButton
                  source={source}
                  where={describeCitation(source, citation)}
                  lineIds={lineIds}
                  pinnedKey={props.pinnedKey}
                  onPreviewLines={props.onPreviewLines}
                  onPinLines={props.onPinLines}
                  // The label is one or two digits of small text: an overlay
                  // makes the target about 24 px each way for a finger,
                  // without moving the line.
                  className="relative px-0.5 text-xs font-medium not-italic text-brand underline decoration-dotted underline-offset-2 after:absolute after:-inset-x-2 after:-inset-y-1 after:content-[''] hover:decoration-solid"
                >
                  {label}
                </CitationButton>
              </Fragment>
            );
          })}
          ]
        </Fragment>
      );
    });
  return <Marked text={text}>{cited}</Marked>;
}

/**
 * The sources the answer cites, in words, under it. Text, not buttons: the
 * answer's own [n] buttons are the way to them by keyboard, and the list
 * repeated them, two tab stops and two identical names per label (a reader
 * with three answers met 18 stops on the way back up). A pointer over an
 * entry, or a click on it, still lights its lines up.
 */
function SourceList({
  sources,
  citations,
  ...props
}: { sources: readonly ChatSource[]; citations: readonly ChatCitation[] } & CitationProps) {
  const headingId = useId();
  const listed = citedSourceList(sources, props.lines, props.runId, citations);
  if (!listed.length) {
    return null;
  }
  return (
    <div className="mt-2 border-t border-rule pt-2 text-xs">
      <p id={headingId} className="text-ink-muted">
        Sources on this page
      </p>
      <ul aria-labelledby={headingId} className="mt-1 flex flex-wrap gap-x-3 gap-y-1">
        {listed.map(({ source, words, lineIds }) => (
          <li key={source.label}>
            {lineIds.length ? (
              <span
                onMouseEnter={() => props.onPreviewLines(lineIds)}
                onMouseLeave={() => props.onPreviewLines(null)}
                onClick={() => props.onPinLines(lineIds)}
                className={`cursor-pointer rounded-sm px-1 hover:bg-well ${props.pinnedKey === lineIds.join(" ") ? "bg-brand-wash" : ""}`}
              >
                <span className="font-medium text-brand">[{source.label}]</span> {words}
              </span>
            ) : (
              <span className="px-1 text-ink-muted">
                [{source.label}] {words}
              </span>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}

/**
 * The region of the page a picture answer was made from, under it: where it
 * lies, which model looked at it, and whether the page's text went with it. A
 * button, since nothing in the answer itself leads to the region.
 */
function RegionSource({
  region,
  here,
  pinned,
  onPreview,
  onPin,
}: {
  region: AnswerRegion;
  /** The region's page is the one shown. */
  here: boolean;
  pinned: boolean;
  onPreview: (region: AnswerRegion | null) => void;
  onPin: () => void;
}) {
  const words = regionInWords(region);
  return (
    <div className="mt-2 border-t border-rule pt-2 text-xs">
      <p className="text-ink-muted">{here ? "Source on this page" : "Source"}</p>
      <p className="mt-1">
        {here ? (
          <button
            type="button"
            aria-pressed={pinned}
            onFocus={() => onPreview(region)}
            onBlur={() => onPreview(null)}
            onMouseEnter={() => onPreview(region)}
            onMouseLeave={() => onPreview(null)}
            onClick={onPin}
            className="rounded-sm px-1 text-left font-medium text-brand outline-none hover:bg-well focus-visible:ring-2 focus-visible:ring-brand aria-pressed:bg-brand-wash"
          >
            {words}
            <span className="sr-only">: show it on the page</span>
          </button>
        ) : (
          <span className="px-1">{words.replace(/ of the page$/, "")}, on another page of this document</span>
        )}
        <span className="text-ink-muted">
          {" "}
          Looked at by {region.model}, {region.withPageText ? "with the page's transcription sent along" : "without the page's text"}.
        </span>
      </p>
    </div>
  );
}

/**
 * The names the answer writes that were matched to an authority record, each
 * with the records a reader can open. The list says what the page's names
 * were matched to, not that the model read the record.
 */
function AuthorityList({ authorities }: { authorities: readonly ChatAuthority[] }) {
  const headingId = useId();
  if (!authorities.length) {
    return null;
  }
  return (
    <div className="mt-2 border-t border-rule pt-2 text-xs">
      <p id={headingId} className="text-ink-muted">
        Names matched to authority records
      </p>
      <ul aria-labelledby={headingId} className="mt-1 space-y-0.5">
        {authorities.map((authority) => (
          <li key={`${authority.name}|${authority.wikidata_qid ?? ""}|${authority.viaf_id ?? ""}|${authority.geonames_id ?? ""}`} className="px-1">
            {authorityInWords(authority)}
            {authorityLinks(authority).map((link) => (
              <Fragment key={link.source}>
                {" · "}
                <a
                  href={link.href}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="rounded-sm font-medium text-brand underline decoration-rule underline-offset-2 outline-none hover:decoration-brand focus-visible:ring-2 focus-visible:ring-brand"
                >
                  {link.source} {link.id}
                  <span className="sr-only"> (opens in a new tab)</span>
                </a>
              </Fragment>
            ))}
          </li>
        ))}
      </ul>
    </div>
  );
}

/** Under an answer that cites no line of the page: what the model was shown, so the answer is not taken for the page's text. */
function UncitedNote({ message }: { message: WorkspaceChatMessage }) {
  const note = uncitedNote(message.retrieval, (message.sources ?? []).filter((source) => source.cited).length);
  if (!note) {
    return null;
  }
  return (
    <div className="mt-2 border-t border-rule pt-2 text-xs">
      <p className="text-ink-muted">Sources on this page: none cited</p>
      <p className="mt-1 px-1">{note}</p>
    </div>
  );
}

const SUGGESTIONS = ["Who is named on this page?", "Summarise this page in two sentences.", "Translate the first five lines."];

const VERDICT_TONE = { ok: "text-positive", warn: "text-warning", error: "text-negative" } as const;

/** What a second model made of the answer: its verdict, and its own wording where that differs. */
function VerificationNote({ message }: { message: WorkspaceChatMessage }) {
  // The answer comes first and the check after it (2026-11-25): meanwhile the
  // message says so, and a check that never came back says that.
  if (message.check === "checking") {
    return (
      <p role="status" className="mt-2 border-t border-rule pt-2 text-xs text-ink-muted">
        Checking the answer…
      </p>
    );
  }
  if (message.check === "not_checked") {
    return (
      <p className="mt-2 border-t border-rule pt-2 text-xs text-ink-muted">
        Not checked: the check did not finish before the connection closed.
      </p>
    );
  }
  const note = describeVerification(message.verification, message.content);
  if (!note) {
    return null;
  }
  return (
    <div className="mt-2 border-t border-rule pt-2 text-xs">
      <p className={`font-medium ${VERDICT_TONE[note.tone]}`} title={note.detail}>
        {note.label}
        <span className="sr-only">. {note.detail}</span>
      </p>
      {note.corrected ? (
        <p className="mt-1 whitespace-pre-wrap break-words text-sm leading-6">
          <span className="text-xs text-ink-muted">The checker&apos;s wording: </span>
          <Marked text={note.corrected} />
        </p>
      ) : null}
      {note.notes.length ? (
        <ul className="mt-1 list-disc space-y-0.5 pl-4 text-ink-muted">
          {note.notes.map((text) => (
            <li key={text}>
              <Marked text={text} />
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

/**
 * Questions about the page, answered from its own text. Each answer says how
 * it was grounded (the badges under it), so an answer without sources is seen
 * as one.
 */
export function ChatPanel({
  messages,
  sending,
  asking,
  loadingLabel,
  error,
  input,
  onInput,
  onSend,
  onClear,
  disabledReason,
  notice,
  announcement,
  hasTranscription,
  waitNote = null,
  askHeld = false,
  lines = [],
  runId = null,
  pinnedLineIds = null,
  onPreviewLines = () => {},
  onPinLines = () => {},
  pageId = null,
  pinnedRegionId = null,
  onPreviewRegion = () => {},
  onPinRegion = () => {},
}: ChatPanelProps) {
  const endRef = useRef<HTMLDivElement | null>(null);
  const citation: CitationProps = {
    lines,
    runId,
    pinnedKey: pinnedLineIds ? pinnedLineIds.join(" ") : null,
    onPreviewLines,
    onPinLines,
  };

  // Where the reader is: at the end of the conversation, or scrolled up to
  // read something. A streamed piece or a late verdict moves only the former.
  const atEndRef = useRef(true);
  const countRef = useRef(messages.length);
  useEffect(() => {
    const follow = followsTheChange({ countBefore: countRef.current, messages, wasAtEnd: atEndRef.current });
    countRef.current = messages.length;
    if (follow) {
      endRef.current?.scrollIntoView({ block: "end" });
    }
  }, [messages, sending]);

  return (
    <div className="flex h-full min-h-0 flex-col">
      {notice ? (
        <p role="note" className="mx-auto mt-4 w-[calc(100%-3rem)] max-w-3xl rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-900 dark:border-amber-800 dark:bg-amber-950 dark:text-amber-100">
          {notice}
        </p>
      ) : null}
      <div
        role="log"
        aria-label="Conversation"
        aria-live={sending ? "off" : "polite"}
        aria-busy={sending}
        onScroll={(event) => {
          atEndRef.current = isAtEnd(event.currentTarget);
        }}
        className="min-h-0 flex-1 overflow-y-auto px-6 py-4"
      >
        {/* The conversation keeps a reading measure, centred in its column, as a chat app's does. */}
        <div className="mx-auto w-full max-w-3xl">
        {!messages.length ? (
          <div className="pt-[12vh]">
            <p className="font-text text-2xl leading-tight first-letter:text-rubric">Ask about this page.</p>
            <p className="mt-2 text-sm text-ink-muted">
              {hasTranscription
                ? "Answers are drawn from the page's transcription and say so when the page does not hold the answer."
                : "Read the page first: without its transcription, answers cannot be grounded in the page."}
            </p>
            {!disabledReason ? (
              <ul className="mt-5 flex flex-col items-start gap-2">
                {SUGGESTIONS.map((suggestion) => (
                  <li key={suggestion}>
                    <button
                      type="button"
                      onClick={() => onInput(suggestion)}
                      className="rounded-full border border-line bg-sheet px-3.5 py-1.5 text-left text-sm outline-none hover:border-control hover:bg-well focus-visible:ring-2 focus-visible:ring-brand"
                    >
                      {suggestion}
                    </button>
                  </li>
                ))}
              </ul>
            ) : null}
          </div>
        ) : (
          <ol className="flex flex-col gap-5">
            {messages.map((message) => {
              const mine = message.role === "user";
              return (
                <li key={message.id} className={mine ? "ml-10" : ""}>
                  <p className={`mb-1 text-xs text-ink-muted ${mine ? "text-right" : ""}`}>{mine ? "You" : "ArchAI"}</p>
                  {/* A question is a bubble on the reader's side; an answer is set on the
                      sheet itself, in the manuscript face, as a page of text is. */}
                  <div
                    className={`text-sm leading-6 ${
                      mine ? "rounded-2xl rounded-br-md bg-well px-4 py-2.5" : message.failed ? "rounded-xl border border-negative/40 px-3 py-2" : ""
                    }`}
                  >
                    {/* The region the answer is about, cropped from the page: first, at a size
                        that leaves the answer on screen, never stretched past its own pixels. */}
                    {message.imageUrl ? (
                      <Image
                        src={message.imageUrl}
                        alt={message.imageAlt || "Image from the page"}
                        width={1200}
                        height={1200}
                        unoptimized
                        className="mb-3 h-auto max-h-72 w-auto max-w-full rounded-lg border border-line object-contain"
                      />
                    ) : null}
                    {message.content ? (
                      <p
                        className={`whitespace-pre-wrap break-words ${
                          message.failed ? "text-negative" : mine ? "" : "font-text text-[17px] leading-7"
                        }`}
                      >
                        {!mine && !message.failed && message.sources?.length ? (
                          <CitedAnswer text={message.content} sources={message.sources} citations={message.citations ?? []} {...citation} />
                        ) : !mine && !message.failed ? (
                          // A model's answer without sources; a reader's own words and an error stay as written.
                          <Marked text={message.content} />
                        ) : (
                          message.content
                        )}
                      </p>
                    ) : sending && !mine ? (
                      <p role="status" className="text-ink-muted">
                        {loadingLabel}…
                      </p>
                    ) : null}
                    {message.extractionBadges?.length ? <ExtractionBadges badges={message.extractionBadges} /> : null}
                    {!mine && !message.failed && message.sources?.length ? (
                      <SourceList sources={message.sources} citations={message.citations ?? []} {...citation} />
                    ) : null}
                    {!mine && !message.failed && message.region ? (
                      <RegionSource
                        region={message.region}
                        here={message.region.pageId === pageId}
                        pinned={pinnedRegionId === message.id}
                        onPreview={onPreviewRegion}
                        onPin={() => onPinRegion(message.id, message.region as AnswerRegion)}
                      />
                    ) : null}
                    {!mine && !message.failed ? <UncitedNote message={message} /> : null}
                    {!mine && !message.failed && message.authorities?.length ? <AuthorityList authorities={message.authorities} /> : null}
                    {!mine && message.retrieval ? <RetrievalBadges retrieval={message.retrieval} /> : null}
                    {!mine ? <VerificationNote message={message} /> : null}
                  </div>
                </li>
              );
            })}
          </ol>
        )}
        <div ref={endRef} />
        </div>
      </div>

      <p role="status" className="sr-only">
        {announcement}
      </p>

      <div className="mx-auto w-full max-w-3xl px-4 pb-4 pt-2">
        {error ? (
          <p role="alert" className="mb-2 text-sm text-negative">
            {error}
          </p>
        ) : null}
        {/* One field, as a conversation has: the question, and under it what can be done with it. */}
        <div className="rounded-3xl border border-field bg-sheet focus-within:ring-2 focus-within:ring-brand has-[textarea:disabled]:bg-well has-[textarea:read-only]:bg-well">
        <label htmlFor="ask-input" className="sr-only">
          Question about this page
        </label>
        <textarea
          id="ask-input"
          value={input}
          onChange={(event) => onInput(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              if (!sending) {
                onSend();
              }
            }
          }}
          rows={2}
          placeholder={disabledReason ?? "Ask a question about this page"}
          // Read-only, not disabled, while a question is sent: a disabled field
          // loses focus, and a keyboard user who pressed Enter was left on the
          // document body until the answer came.
          disabled={Boolean(disabledReason)}
          readOnly={sending}
          className="block w-full resize-none bg-transparent px-4 pb-1 pt-3 text-sm outline-none placeholder:text-ink-muted"
        />
        <div className="flex items-center justify-between gap-2 px-2 pb-2">
          <Button variant="quiet" onClick={onClear} disabled={!messages.length || sending}>
            Clear conversation
          </Button>
          <div className="flex items-center gap-2">
            {/* Not a live region: the wait is said once, with the failure; this counts down for the eye. */}
            {waitNote ? <span className="text-xs tabular-nums text-ink-muted">{waitNote}</span> : null}
            <Button
              variant="primary"
              onClick={onSend}
              disabled={Boolean(disabledReason) || sending || askHeld || !input.trim()}
              className="h-9 w-9 rounded-full px-0"
              aria-label={asking ? "Asking" : "Ask"}
              title={asking ? "Asking" : "Ask"}
            >
              <Icon name="arrow-up" />
            </Button>
          </div>
        </div>
        </div>
      </div>
    </div>
  );
}
