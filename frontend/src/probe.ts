import { useSyncExternalStore } from "react";

/** The picture being looked at: a validation image of a dataset, or a drawing
 * (rows of 0-1 values). The Predict tab sets it; feature maps on layers follow it. */
export type Probe = { dataset: string; index: number } | { dataset: string; pixels: number[][]; drawn: true };

let current: Probe | null = null;
const listeners = new Set<() => void>();

export function setProbe(p: Probe | null) {
  current = p;
  listeners.forEach((l) => l());
}

export function useProbe(): Probe | null {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => current,
  );
}

/** The request fields for a probe: an index or pixels, and the dataset. */
export function probeBody(p: Probe | null, fallbackDataset?: string): Record<string, unknown> {
  if (!p) return { index: 0, dataset: fallbackDataset };
  return "pixels" in p ? { pixels: p.pixels, dataset: p.dataset } : { index: p.index, dataset: p.dataset };
}

export const probeKey = (p: Probe | null) =>
  !p ? "" : "pixels" in p ? `${p.dataset}:drawn:${p.pixels.flat().join("").length}:${p.pixels.flat().reduce((a, b) => a + b, 0).toFixed(3)}` : `${p.dataset}:${p.index}`;
