// Small shared pieces of the workspace's interface: one button, one pill, one
// icon set. Controls are 32px tall with an 8px radius; the one filled button
// is ink, and the brand hue is kept for the line or region in focus.

import type { ButtonHTMLAttributes, ReactNode } from "react";

type ButtonVariant = "primary" | "secondary" | "quiet";

const BUTTON_VARIANTS: Record<ButtonVariant, string> = {
  primary: "bg-ink text-sheet hover:bg-ink/90 active:bg-ink/80 aria-disabled:bg-control aria-disabled:text-sheet",
  secondary: "border border-field bg-sheet text-ink hover:bg-well active:bg-active aria-disabled:bg-sheet aria-disabled:text-ink-muted",
  quiet: "text-ink hover:bg-active active:bg-control/60 aria-disabled:bg-transparent aria-disabled:text-ink-muted",
};

/**
 * The workspace's button. Unavailable is aria-disabled, not disabled: a button
 * that is disabled while it has focus (Read page while reading, Next page on
 * the last page, Zoom in at the largest zoom) loses that focus, and a keyboard
 * user is left on the document body. An unavailable button keeps focus, is
 * announced as unavailable, looks as it did, and ignores presses.
 */
export function Button({
  variant = "secondary",
  className = "",
  children,
  disabled,
  onClick,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: ButtonVariant }) {
  const unavailable = Boolean(disabled) || props["aria-disabled"] === true || props["aria-disabled"] === "true";
  return (
    <button
      type="button"
      {...props}
      aria-disabled={unavailable || undefined}
      onClick={(event) => {
        if (unavailable) {
          event.preventDefault();
          return;
        }
        onClick?.(event);
      }}
      className={`inline-flex h-8 shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-lg px-3 text-sm font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-brand focus-visible:ring-offset-1 aria-disabled:cursor-not-allowed ${BUTTON_VARIANTS[variant]} ${className}`}
    >
      {children}
    </button>
  );
}

export type PillTone = "positive" | "negative" | "warning" | "neutral";

const PILL_TONES: Record<PillTone, string> = {
  positive: "bg-pill-positive text-pill-positive-ink",
  negative: "bg-pill-negative text-pill-negative-ink",
  warning: "bg-pill-warning text-pill-warning-ink ring-1 ring-inset ring-[#e6d3a3]",
  neutral: "bg-pill-neutral text-pill-neutral-ink",
};

export function Pill({ tone = "neutral", title, children }: { tone?: PillTone; title?: string; children: ReactNode }) {
  return (
    <span
      title={title}
      className={`inline-flex h-5 flex-none items-center whitespace-nowrap rounded-full px-2 text-xs font-medium ${PILL_TONES[tone]}`}
    >
      {children}
    </span>
  );
}

/** 16px outline icons, 1.5px stroke, drawn on a 16 grid; decorative unless given a title. */
export function Icon({ name, className = "" }: { name: IconName; className?: string }) {
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 16 16"
      className={`h-4 w-4 flex-none ${className}`}
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      {ICONS[name]}
    </svg>
  );
}

export type IconName =
  | "plus"
  | "minus"
  | "chevron-left"
  | "chevron-right"
  | "upload"
  | "retry"
  | "external"
  | "send"
  | "arrow-up"
  | "text"
  | "ask"
  | "names"
  | "steps"
  | "document"
  | "page"
  | "sidebar";

const ICONS: Record<IconName, ReactNode> = {
  plus: <path d="M8 3.5v9M3.5 8h9" />,
  minus: <path d="M3.5 8h9" />,
  "chevron-left": <path d="M9.5 3.5 5 8l4.5 4.5" />,
  "chevron-right": <path d="M6.5 3.5 11 8l-4.5 4.5" />,
  upload: <path d="M8 10.5v-7M5 6l3-3 3 3M3 12.5h10" />,
  retry: <path d="M13 8a5 5 0 1 1-1.6-3.7M13 3v2.5h-2.5" />,
  external: <path d="M6.5 3.5h-3v9h9v-3M9 3.5h3.5V7M12.5 3.5 7.5 8.5" />,
  send: <path d="M3 8h9M8.5 4 12.5 8l-4 4" />,
  "arrow-up": <path d="M8 12.5v-9M4 7.5l4-4 4 4" />,
  // The lines of a transcription.
  text: <path d="M3 4h10M3 7h10M3 10h10M3 13h6" />,
  // A speech balloon.
  ask: <path d="M3 4.5a1.5 1.5 0 0 1 1.5-1.5h7A1.5 1.5 0 0 1 13 4.5v5a1.5 1.5 0 0 1-1.5 1.5H7l-3 2.5V11h-.5A1.5 1.5 0 0 1 3 9.5z" />,
  // A head and shoulders.
  names: <path d="M8 8a2.5 2.5 0 1 0 0-5 2.5 2.5 0 0 0 0 5ZM3 13.5c.6-2.2 2.6-3.5 5-3.5s4.4 1.3 5 3.5" />,
  // Steps down a list, each ticked.
  steps: <path d="M2.5 4.500l1 1 1.5-2M7.5 4.500h6M2.5 8.500l1 1 1.5-2M7.5 8.500h6M2.5 12.500l1 1 1.5-2M7.5 12.500h6" />,
  // A leaf with a folded corner.
  document: <path d="M4 2.500h5.500L12 5v8.500H4zM9.5 2.500V5H12M6 8h4M6 10.500h4" />,
  // A framed picture: the page image.
  page: <path d="M3 3h10v10H3zM3 10.500l3-3 2.5 2.5 1.5-1.5 3 3M10.2 6.200h.01" />,
  // A window with its side panel.
  sidebar: <path d="M2.5 3.500h11v9h-11zM6 3.500v9" />,
};

/**
 * The product's mark: a rubricated initial A, the letter a scribe leaves in
 * red at the head of a text, on a leaf with one lapis point beside it.
 */
export function Mark({ className = "" }: { className?: string }) {
  return (
    <svg aria-hidden="true" viewBox="0 0 28 28" className={`h-7 w-7 flex-none ${className}`}>
      <rect x="1.25" y="1.25" width="25.5" height="25.5" rx="6" fill="var(--aa-sheet)" stroke="var(--aa-control)" strokeWidth="1" />
      {/* The versal: two stems meeting at a flat apex, a bar, and slab feet. */}
      <path
        d="M6.5 21.500h5M16.5 21.500h5M8.8 21.5 13.3 6.500h1.400L19.2 21.500M10.6 16h6.8"
        fill="none"
        stroke="var(--aa-rubric)"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path d="M22 5.200l1.3 1.3-1.3 1.3-1.3-1.300z" fill="var(--aa-brand)" />
    </svg>
  );
}
