import { useEffect, useState } from "react";
import { CATEGORY_COLORS, fullCount, humanCount, safeUrl, shapeText } from "../format";
import type { Catalog, Doc, GNode, Graph, Inference, NodeInfo, OpSpec, Suggestion } from "../types";
import { ParamField } from "./ParamField";
import { LayerSuggestions } from "./Suggest";

interface NodeProps {
  node: GNode;
  info?: NodeInfo;
  spec?: OpSpec;
  graph: Graph;
  docId: string;
  block: string | null;
  /** Changes whenever the model's layers, settings or connections do. */
  version: string;
  blockNames: string[];
  inBlock: boolean;
  onApply: (s: Suggestion) => Promise<void>;
  onSetParams: (params: Record<string, unknown>) => void;
  onRename: (newId: string) => void;
  onDelete: () => void;
  onOpenBlock: (name: string) => void;
  onError: (msg: string) => void;
}

export function NodeInspector(p: NodeProps) {
  const { node, info, spec } = p;
  const [name, setName] = useState(node.id);
  useEffect(() => setName(node.id), [node.id]);
  const embeddings = p.graph.nodes.filter((n) => n.op === "Embedding").map((n) => n.id);
  // A block's Input only has an index; a model's Input has a shape and dtype.
  const params = (spec?.params ?? []).filter(
    (x) => node.op !== "Input" || (p.inBlock ? x.name === "index" : x.name !== "index"),
  );

  return (
    <div className="inspector-body">
      <div className="insp-title" style={{ borderColor: CATEGORY_COLORS[spec?.category ?? "shape"] }}>
        <span className="insp-op" style={{ color: CATEGORY_COLORS[spec?.category ?? "shape"] }}>
          {node.op}
        </span>
        <input
          className="insp-name"
          value={name}
          onChange={(e) => setName(e.target.value)}
          onBlur={() => name !== node.id && p.onRename(name)}
          onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
          title="Rename this layer"
        />
      </div>
      {spec && <p className="muted">{spec.summary}</p>}

      {info?.error && <div className="callout error">{info.error}</div>}

      <dl className="facts">
        {info?.inputs.length ? (
          <>
            <dt>in</dt>
            <dd className="mono">{info.inputs.join(" + ")}</dd>
          </>
        ) : null}
        <dt>out</dt>
        <dd className="mono">{info?.out ? shapeText(info.out, info.dtype) : "—"}</dd>
        <dt>params</dt>
        <dd>
          {info ? fullCount(info.params) : "—"}
          {info?.tied_to && <span className="muted"> (weights shared with {info.tied_to})</span>}
        </dd>
        {info?.torch && (
          <>
            <dt>PyTorch</dt>
            <dd className="mono code-line">{info.torch}</dd>
          </>
        )}
      </dl>

      {(node.op === "Block" || node.op === "Experts") && node.params.block != null && (
        <button className="btn wide" onClick={() => p.onOpenBlock(String(node.params.block))}>
          Open {node.op === "Experts" ? "the expert" : "block"} {String(node.params.block)} ↗
        </button>
      )}

      <LayerSuggestions docId={p.docId} block={p.block} node={node.id} version={p.version} onApply={p.onApply} />

      {params.length > 0 && <h4>Settings</h4>}
      {params.map((param) => (
          <ParamField
            key={param.name}
            param={param}
            value={node.params[param.name]}
            names={param.name === "block" ? p.blockNames : param.name === "tie_weight" ? embeddings : undefined}
            onCommit={(v) => p.onSetParams({ [param.name]: v })}
            onError={p.onError}
          />
        ))}

      {spec?.paper && (
        <p className="paper">
          Paper:{" "}
          <a href={spec.paper.url} target="_blank" rel="noreferrer">
            {spec.paper.title}
          </a>
        </p>
      )}
      <button className="btn danger wide" onClick={p.onDelete}>
        Delete layer
      </button>
    </div>
  );
}

interface GraphProps {
  doc: Doc;
  graph: Graph;
  inference?: Inference;
  catalog: Catalog;
  block: string | null;
  onResize: (options: Record<string, unknown>) => void;
  onSelect: (id: string) => void;
}

function parseOption(text: string, previous: unknown): unknown {
  const t = text.trim();
  if (t === "" || t === "None" || t === "null") return null;
  if (typeof previous === "boolean") return t === "true";
  if (typeof previous === "number") return Number(t);
  if (Array.isArray(previous)) {
    const items = t.replace(/^\[|\]$/g, "").split(",").map((s) => s.trim()).filter(Boolean);
    return items.map((s) => (Number.isFinite(Number(s)) ? Number(s) : s));
  }
  if (previous === null && Number.isFinite(Number(t))) return Number(t);
  return t;
}

export function GraphInspector({ doc, graph, inference, catalog, block, onResize, onSelect }: GraphProps) {
  const meta = doc.graph?.meta ?? {};
  const template = meta.template ? catalog.templates.find((t) => t.id === meta.template!.id) : undefined;
  const [draft, setDraft] = useState<Record<string, string>>({});
  useEffect(() => setDraft({}), [doc.id, meta.template]);
  const card = doc.info.card;
  const source = meta.source;

  const changed = Object.entries(draft).filter(
    ([k, v]) => meta.template && v !== String(meta.template.options[k] ?? ""),
  );

  return (
    <div className="inspector-body">
      <div className="insp-title">
        <span className="insp-op">{block ? "Block" : "Graph"}</span>
        <span className="insp-graph-name">{block ?? graph.name}</span>
      </div>
      {block && doc.blocks_inference?.[block] && (
        <p className="muted">Used by {doc.blocks_inference[block].callers.join(", ")}. Shapes shown are for that call.</p>
      )}
      {block && !doc.blocks_inference?.[block] && (
        <p className="muted">Not used yet: add a Block layer that calls it to see its shapes.</p>
      )}

      {inference && (
        <dl className="facts">
          <dt>params</dt>
          <dd>
            {fullCount(inference.total_params)} <span className="muted">({humanCount(inference.total_params)})</span>
          </dd>
          <dt>output</dt>
          <dd className="mono">
            {inference.outputs.map((o) => shapeText(inference.nodes[o]?.out, inference.nodes[o]?.dtype)).join(", ") ||
              "—"}
          </dd>
        </dl>
      )}

      {inference && inference.errors.length > 0 && (
        <>
          <h4>Problems</h4>
          {inference.errors.map((e) => {
            const id = e.split(":")[0];
            return (
              <button key={e} className="callout error clickable" onClick={() => onSelect(id)}>
                {e}
              </button>
            );
          })}
        </>
      )}
      {inference && inference.warnings.length > 0 && (
        <>
          <h4>Warnings</h4>
          {inference.warnings.map((w) => (
            <button key={w} className="callout warn clickable" onClick={() => onSelect(w.split(":")[0])}>
              {w}
            </button>
          ))}
        </>
      )}

      {!block && (source?.url || card) && (
        <>
          <h4>Source</h4>
          <p>
            {safeUrl(source?.url ?? card?.url) ? (
              <a href={safeUrl(source?.url ?? card?.url)} target="_blank" rel="noreferrer">
                {card?.repo_id ?? source?.url}
              </a>
            ) : (
              <span>{card?.repo_id ?? source?.url}</span>
            )}
          </p>
          {card && (
            <p className="muted small">
              {[card.license && `license ${card.license}`, card.pipeline_tag, card.library].filter(Boolean).join(" · ")}
            </p>
          )}
          {doc.info.notes?.map((n) => (
            <div key={n} className={`callout ${n.startsWith("Parameter count matches") ? "ok" : "info"}`}>
              {n}
            </div>
          ))}
        </>
      )}
      {!block && source?.template && !source.url && (
        <p className="muted small">
          From template <b>{source.template}</b>
          {source.preset ? ` (${source.preset})` : ""}
        </p>
      )}

      {!block && template && meta.template && (
        <>
          <h4>Size</h4>
          <p className="muted small">Rebuild the model with different settings. Undo restores it.</p>
          {Object.entries(template.option_docs).map(([k, docText]) => {
            const current = meta.template!.options[k];
            const shown = Array.isArray(current) ? current.join(", ") : current === null ? "" : String(current);
            return (
              <label key={k} className="field" title={docText}>
                <span className="field-name">{k}</span>
                <input
                  value={draft[k] ?? shown}
                  placeholder="default"
                  onChange={(e) => setDraft({ ...draft, [k]: e.target.value })}
                />
                <span className="field-doc">{docText}</span>
              </label>
            );
          })}
          <button
            className="btn primary wide"
            disabled={changed.length === 0}
            onClick={() =>
              onResize(
                Object.fromEntries(changed.map(([k, v]) => [k, parseOption(v, meta.template!.options[k])])),
              )
            }
          >
            Rebuild with {changed.length || "no"} change{changed.length === 1 ? "" : "s"}
          </button>
        </>
      )}

      {!block && meta.papers && meta.papers.length > 0 && (
        <>
          <h4>Papers</h4>
          <ul className="papers">
            {meta.papers.map((p) => (
              <li key={p.url}>
                {safeUrl(p.url) ? (
                  <a href={safeUrl(p.url)} target="_blank" rel="noreferrer">
                    {p.title}
                  </a>
                ) : (
                  p.title
                )}
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}
