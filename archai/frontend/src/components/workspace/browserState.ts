"use client";

// Two facts about the reader's browser that the workspace's frame depends on,
// read the way React asks for outside state to be read (useSyncExternalStore),
// so the server's markup and the first client render agree.

import { useCallback, useSyncExternalStore } from "react";

/** Whether the viewport matches *query* now; false on the server and until the page is hydrated. */
export function useMediaQuery(query: string): boolean {
  const subscribe = useCallback(
    (onChange: () => void) => {
      const list = window.matchMedia(query);
      list.addEventListener("change", onChange);
      return () => list.removeEventListener("change", onChange);
    },
    [query],
  );
  return useSyncExternalStore(subscribe, () => window.matchMedia(query).matches, () => false);
}

const CHANGED = "archai:stored-choice";

/**
 * A small choice the reader made, kept in this browser (localStorage) under
 * *key*: null until they choose, and when storage cannot be used (a private
 * window, blocked site data), in which case the choice lasts for the visit.
 */
export function useStoredChoice(key: string): [string | null, (value: string) => void] {
  const subscribe = useCallback((onChange: () => void) => {
    window.addEventListener("storage", onChange);
    window.addEventListener(CHANGED, onChange);
    return () => {
      window.removeEventListener("storage", onChange);
      window.removeEventListener(CHANGED, onChange);
    };
  }, []);
  const read = useCallback(() => {
    try {
      return window.localStorage.getItem(key) ?? volatile.get(key) ?? null;
    } catch {
      return volatile.get(key) ?? null;
    }
  }, [key]);
  const value = useSyncExternalStore(subscribe, read, () => null);
  const set = useCallback(
    (next: string) => {
      volatile.set(key, next);
      try {
        window.localStorage.setItem(key, next);
      } catch {
        // Kept in memory for this visit.
      }
      window.dispatchEvent(new Event(CHANGED));
    },
    [key],
  );
  return [value, set];
}

// Choices of this visit, for a browser whose storage cannot be written.
const volatile = new Map<string, string>();
