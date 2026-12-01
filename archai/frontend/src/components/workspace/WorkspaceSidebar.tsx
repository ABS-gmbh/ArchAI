"use client";

// The workspace's sidebar: the product, the document's panes and its pages,
// down the left of the frame, as a conversation app lists its conversations.
// The page itself stays open beside it at every width the sidebar shows at
// (768px up); below that the workspace keeps its row of tabs.
//
// Two widths. Wide (232px), each pane is a row with its icon and name and
// each page a row with its thumbnail and file name. Narrow (76px), a pane is
// its icon over its name and a page its thumbnail over its number: the names
// stay, since an icon alone does not say "Names" or "Steps".

import type { KeyboardEvent } from "react";

import { Icon, type IconName, Mark } from "./ui";

export interface SidebarItem {
  id: string;
  label: string;
  /** The name where the sidebar is narrow, when the full one does not fit under an icon ("Text" for "Transcription"). */
  short?: string;
  icon: IconName;
  /** A count shown after the label (the names found on the page). */
  count?: number | null;
  /** The element the item shows, for aria-controls. */
  controls: string;
  /** Extra classes: an item that only exists below some width. */
  only?: string;
}

export interface SidebarPage {
  id: string;
  name: string;
  dataUrl: string;
}

interface WorkspaceSidebarProps {
  /** A dialog is open over the workspace: the sidebar cannot be reached. */
  inert?: boolean;
  expanded: boolean;
  onToggle: () => void;
  items: readonly SidebarItem[];
  selectedId: string;
  onSelect: (id: string) => void;
  pages: readonly SidebarPage[];
  currentPageIndex: number;
  onSelectPage: (index: number) => void;
  onOpenPages: () => void;
}

const FOCUS = "outline-none focus-visible:ring-2 focus-visible:ring-brand";

export function WorkspaceSidebar({
  inert = false,
  expanded,
  onToggle,
  items,
  selectedId,
  onSelect,
  pages,
  currentPageIndex,
  onSelectPage,
  onOpenPages,
}: WorkspaceSidebarProps) {
  // Up and down move between the panes on show, as a vertical tab list expects; only the selected one is a tab stop.
  const onKey = (event: KeyboardEvent<HTMLDivElement>) => {
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) {
      return;
    }
    const shown = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]')).filter((tab) => tab.offsetParent !== null);
    const at = shown.indexOf(document.activeElement as HTMLButtonElement);
    if (at === -1) {
      return;
    }
    event.preventDefault();
    const next = event.key === "Home" ? 0 : event.key === "End" ? shown.length - 1 : (at + (event.key === "ArrowDown" ? 1 : -1) + shown.length) % shown.length;
    shown[next].focus();
    shown[next].click();
  };

  return (
    <aside
      inert={inert ? true : undefined}
      aria-label="Sidebar"
      className={`hidden min-h-0 flex-none flex-col border-r border-line md:flex ${expanded ? "w-[232px]" : "w-[76px]"}`}
    >
      {/* The product, and the control that folds the sidebar. */}
      <div className={`flex h-12 flex-none items-center ${expanded ? "justify-between pl-4 pr-2" : "justify-center"}`}>
        {expanded ? (
          <span className="flex items-center gap-2">
            <Mark />
            <span className="font-text text-lg leading-none">ArchAI</span>
          </span>
        ) : null}
        <button
          type="button"
          onClick={onToggle}
          aria-expanded={expanded}
          aria-label={expanded ? "Narrow the sidebar" : "Widen the sidebar"}
          title={expanded ? "Narrow the sidebar" : "Widen the sidebar"}
          className={`flex h-8 w-8 items-center justify-center rounded-lg text-ink-muted hover:bg-active hover:text-ink ${FOCUS}`}
        >
          {expanded ? <Icon name="sidebar" /> : <Mark />}
        </button>
      </div>

      <div className={expanded ? "px-3 pb-2" : "px-2 pb-2"}>
        <button
          type="button"
          data-open-pages
          onClick={onOpenPages}
          className={`flex w-full items-center rounded-lg border border-field bg-sheet text-sm font-medium hover:bg-well ${FOCUS} ${
            expanded ? "h-9 gap-2 px-3" : "h-12 flex-col justify-center gap-0.5 text-[11px] leading-none"
          }`}
        >
          <Icon name="upload" />
          {expanded ? "Open pages" : "Open"}
          {expanded ? null : <span className="sr-only"> pages</span>}
        </button>
      </div>

      {/* The panes, where a conversation app keeps its sections. */}
      <div role="tablist" aria-label="Workspace" aria-orientation="vertical" onKeyDown={onKey} className={`flex flex-none flex-col gap-0.5 ${expanded ? "px-3" : "px-2"}`}>
        {items.map((item) => {
          const selected = item.id === selectedId;
          return (
            <button
              key={item.id}
              id={`side-tab-${item.id}`}
              type="button"
              role="tab"
              aria-selected={selected}
              aria-controls={item.controls}
              tabIndex={selected ? 0 : -1}
              onClick={() => onSelect(item.id)}
              className={`relative flex items-center rounded-lg text-sm ${FOCUS} ${
                expanded ? "h-9 gap-2.5 px-3" : "h-12 flex-col justify-center gap-0.5 text-[11px] leading-none"
              } ${selected ? "bg-sheet font-medium text-ink ring-1 ring-inset ring-line" : "text-ink-muted hover:bg-active hover:text-ink"} ${item.only ?? ""}`}
            >
              {/* The rubric: a red stroke beside the pane that is open, as beside a chapter's first line. */}
              {selected ? <span aria-hidden="true" className="absolute inset-y-2 left-0 w-[3px] rounded-full bg-rubric" /> : null}
              <Icon name={item.icon} />
              {expanded || !item.short ? (
                <span className={expanded ? "min-w-0 flex-1 truncate text-left" : ""}>{item.label}</span>
              ) : (
                <>
                  <span aria-hidden="true">{item.short}</span>
                  <span className="sr-only">{item.label}</span>
                </>
              )}
              {typeof item.count === "number" ? (
                <span className={`tabular-nums ${expanded ? "text-xs text-ink-muted" : "sr-only"}`}>{item.count}</span>
              ) : null}
            </button>
          );
        })}
      </div>

      {/* The document's pages: each a leaf to turn to. */}
      {pages.length > 0 ? (
        <nav aria-label="Pages" className="mt-3 flex min-h-0 flex-1 flex-col border-t border-line pt-2">
          {expanded ? (
            <p className="flex-none px-4 pb-1 text-xs text-ink-muted">
              {pages.length === 1 ? "1 page" : `${pages.length} pages`}
            </p>
          ) : null}
          <ol className={`flex min-h-0 flex-1 flex-col overflow-y-auto pb-2 ${expanded ? "gap-0.5 px-3" : "gap-2 px-2 pt-1"}`}>
            {pages.map((page, index) => {
              const selected = index === currentPageIndex;
              return (
                <li key={page.id}>
                  <button
                    type="button"
                    aria-label={`Page ${index + 1}: ${page.name}`}
                    aria-current={selected ? "page" : undefined}
                    onClick={() => onSelectPage(index)}
                    className={`w-full rounded-lg ${FOCUS} ${
                      expanded
                        ? `flex items-center gap-2.5 px-2 py-1.5 text-left ${selected ? "bg-sheet ring-1 ring-inset ring-line" : "hover:bg-active"}`
                        : "block"
                    }`}
                  >
                    {/* eslint-disable-next-line @next/next/no-img-element -- a local data URL thumbnail */}
                    <img
                      src={page.dataUrl}
                      alt=""
                      className={`flex-none rounded object-cover object-top ${
                        expanded ? "h-11 w-8 ring-1 ring-line" : `h-[78px] w-full ${selected ? "ring-2 ring-ink" : "ring-1 ring-line hover:ring-control"}`
                      }`}
                    />
                    {expanded ? (
                      <span className="min-w-0">
                        <span className={`block text-sm tabular-nums ${selected ? "font-medium text-ink" : "text-ink"}`}>Page {index + 1}</span>
                        <span className="block truncate text-xs text-ink-muted">{page.name}</span>
                      </span>
                    ) : (
                      <span className={`mt-0.5 block text-center text-xs tabular-nums ${selected ? "text-ink" : "text-ink-muted"}`}>{index + 1}</span>
                    )}
                  </button>
                </li>
              );
            })}
          </ol>
        </nav>
      ) : null}
    </aside>
  );
}
