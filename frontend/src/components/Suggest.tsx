import { useEffect, useState } from "react";
import { api } from "../api";
import { humanCount, shapeText } from "../format";
import type { Suggestion, Suggestions } from "../types";

const GROUPS: { kind: Suggestion["kind"]; title: (id: string) => string }[] = [
  { kind: "change", title: () => "Change a setting" },
  { kind: "after", title: (id) => `Add after ${id}` },
  { kind: "before", title: (id) => `Add in front of ${id}` },
  { kind: "input", title: (id) => `Feed ${id} from` },
];

const hasFix = (r: Suggestions, kind: Suggestion["kind"]) => r.suggestions.some((s) => s.kind === kind && s.fix);

/** Hints about a layer, and the layers that usually come next: each one already
 * tried on a copy of the graph, so a click never adds a shape error. */
export function LayerSuggestions({
  docId,
  block,
  node,
  version,
  onApply,
}: {
  docId: string;
  block: string | null;
  node: string;
  /** Changes whenever the graph's layers, settings or connections do. */
  version: string;
  onApply: (s: Suggestion) => Promise<void>;
}) {
  const [r, setR] = useState<Suggestions | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    let live = true;
    api<Suggestions>(`/api/graphs/${docId}/suggest`, { node, block })
      .then((x) => live && setR(x))
      .catch(() => live && setR(null));
    return () => {
      live = false;
    };
  }, [docId, block, node, version]);

  if (!r || r.node !== node || (!r.hints.length && !r.suggestions.length)) return null;
  const apply = async (s: Suggestion) => {
    setBusy(true);
    try {
      await onApply(s);
    } finally {
      setBusy(false);
    }
  };
  return (
    <section className="suggest" aria-label="Suggestions">
      <h4>Suggestions</h4>
      {r.hints.map((h, i) => (
        <div key={i} className={`hint ${h.level}`}>
          {h.text}
        </div>
      ))}
      {/* a group holding a fix for the tip or error above comes first */}
      {[...GROUPS].sort((a, b) => Number(hasFix(r, b.kind)) - Number(hasFix(r, a.kind))).map(({ kind, title }) => {
        const items = r.suggestions.filter((s) => s.kind === kind);
        if (!items.length) return null;
        return (
          <div key={kind} className="suggest-group">
            <div className="suggest-title">{title(node)}</div>
            {items.map((s) => (
              <button
                key={JSON.stringify(s.edit)}
                className={`suggest-item${s.fix ? " fix" : ""}`}
                disabled={busy}
                onClick={() => apply(s)}
                title={s.fix ? "Fixes the problem above" : undefined}
              >
                <span className="suggest-op">{kind === "input" ? `${s.label} →` : kind === "change" ? s.label : `+ ${s.label}`}</span>
                <span className="suggest-out">{shapeText(s.out, s.dtype)}</span>
                <span className="suggest-why">
                  {s.why}
                  {s.params ? <span className="suggest-size"> · {s.params > 0 ? "+" : "−"}{humanCount(Math.abs(s.params))} params</span> : null}
                </span>
              </button>
            ))}
          </div>
        );
      })}
    </section>
  );
}
