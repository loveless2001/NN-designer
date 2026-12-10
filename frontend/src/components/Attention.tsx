import { useEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import { createPortal } from "react-dom";
import { api } from "../api";
import { tokenText } from "../format";
import type { StackInfo } from "../types";
import { Modal } from "./Panels";
import { changedPasses, LoopPasses, type Passes } from "./LoopPasses";

export type AttentionResult = {
  node: string;
  block: string | null;
  tokens: { id: number; text: string }[];
  calls: { path: string; label: string; heads: number[][][]; patterns: string[] }[];
  n_heads: number;
  causal: boolean;
  trained: boolean;
  note: string;
  passes: Record<string, number>;
};

// One hue, light -> dark (the reference palette's blue ramp); near-zero recedes toward the surface.
export const RAMP = ["#f3f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
export function rampColor(v: number): string {
  const x = Math.max(0, Math.min(1, v)) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(x));
  const t = x - i;
  const a = RAMP[i].match(/\w\w/g)!.map((h) => parseInt(h, 16));
  const b = RAMP[i + 1].match(/\w\w/g)!.map((h) => parseInt(h, 16));
  return `rgb(${a.map((c, k) => Math.round(c + (b[k] - c) * t)).join(",")})`;
}
export const pct = (v: number) => (v >= 0.995 ? "100%" : v < 0.001 ? "<0.1%" : `${(v * 100).toFixed(v < 0.1 ? 1 : 0)}%`);

/** A sensible prompt to look at: a little of the training text, then the dataset's prompt. */
export function defaultAttentionPrompt(stack: StackInfo | null | undefined): string {
  const name = stack?.weights?.dataset ?? (stack?.training?.dataset as string | undefined);
  const ds = stack?.datasets.find((d) => d.name === name) ?? stack?.datasets[0];
  if (!ds) return "the cat sat on the mat";
  const lines = ds.preview.split("\n").filter(Boolean);
  if (lines[0] && lines[0].length <= 24) return `${lines.slice(0, 2).join("\n")}\n${ds.prompt}`;
  const first = (lines[0] ?? ds.prompt).slice(0, 60);
  return first.length < 60 ? first : first.slice(0, first.lastIndexOf(" "));
}

/** The element's inner width, kept current as it resizes. */
export function useWidth<T extends HTMLElement>(fallback: number) {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width] as const;
}

export function useAttention(
  docId: string,
  block: string | null,
  node: string,
  prompt: string,
  version: string,
  passes: Passes | null = null,
) {
  const passKey = JSON.stringify(passes);
  const [data, setData] = useState<AttentionResult | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    let live = true;
    setBusy(true);
    const t = setTimeout(() => {
      api<AttentionResult>(`/api/graphs/${docId}/attention`, { node, block, prompt, passes: JSON.parse(passKey) })
        .then((r) => live && (setData(r), setError("")))
        .catch((e) => live && setError((e as Error).message))
        .finally(() => live && setBusy(false));
    }, 350);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [docId, block, node, prompt, version, passKey]);
  return { data, error, busy };
}

/** Where each token looks: rows are the tokens reading, columns the tokens they attend to. */
export function Heatmap({
  tokens,
  grid,
  causal,
  width,
  label,
}: {
  tokens: string[];
  grid: number[][];
  causal: boolean;
  width: number;
  label: string;
}) {
  const T = tokens.length;
  const labelW = 34;
  const cell = Math.max(3, Math.floor((width - labelW) / T));
  const showLabels = cell >= 9;
  const top = showLabels ? 30 : 4;
  const gap = cell >= 8 ? 1 : 0;
  const W = labelW + cell * T;
  const H = top + cell * T;
  const [hover, setHover] = useState<[number, number] | null>(null);
  const pid = useMemo(() => `hatch-${Math.random().toString(36).slice(2)}`, []);

  const onMove = (e: PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const i = Math.floor((e.clientY - r.top - top) / cell);
    const j = Math.floor((e.clientX - r.left - labelW) / cell);
    setHover(i >= 0 && j >= 0 && i < T && j < T ? [i, j] : null);
  };
  const masked = (i: number, j: number) => causal && j > i;
  return (
    <div className="heatmap">
      <svg width={W} height={H} role="img" aria-label={label} onPointerMove={onMove} onPointerLeave={() => setHover(null)}>
        <defs>
          <pattern id={pid} width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="4" stroke="#e2e8f0" strokeWidth="1.5" />
          </pattern>
        </defs>
        {grid.map((row, i) =>
          row.map((v, j) => (
            <rect
              key={`${i}-${j}`}
              x={labelW + j * cell}
              y={top + i * cell}
              width={cell - gap}
              height={cell - gap}
              rx={cell >= 10 ? 1.5 : 0}
              fill={masked(i, j) ? `url(#${pid})` : rampColor(v)}
            />
          )),
        )}
        {hover && (
          <>
            <rect x={labelW} y={top + hover[0] * cell - 0.5} width={cell * T} height={cell} className="hm-row" />
            <rect
              x={labelW + hover[1] * cell - 0.5}
              y={top + hover[0] * cell - 0.5}
              width={cell}
              height={cell}
              className="hm-cell"
            />
          </>
        )}
        {showLabels &&
          tokens.map((t, i) => (
            <g key={i}>
              <text
                x={labelW - 4}
                y={top + i * cell + cell / 2 + 3.5}
                textAnchor="end"
                className={`hm-label ${hover?.[0] === i ? "on" : ""}`}
              >
                {tokenText(t).slice(0, 5)}
              </text>
              <text
                transform={`translate(${labelW + i * cell + cell / 2 + 3},${top - 4}) rotate(-60)`}
                className={`hm-label ${hover?.[1] === i ? "on" : ""}`}
              >
                {tokenText(t).slice(0, 5)}
              </text>
            </g>
          ))}
      </svg>
      {hover && !masked(hover[0], hover[1]) && (
        <div
          className="hm-tip"
          style={{
            left: Math.min(W - 170, Math.max(0, labelW + hover[1] * cell - 60)),
            top: top + (hover[0] + 1) * cell + 6,
          }}
        >
          <b>{pct(grid[hover[0]][hover[1]])}</b> of token {hover[0] + 1} <code>{tokenText(tokens[hover[0]])}</code>'s
          attention goes to token {hover[1] + 1} <code>{tokenText(tokens[hover[1]])}</code>
        </div>
      )}
      {hover && masked(hover[0], hover[1]) && (
        <div className="hm-tip" style={{ left: Math.max(0, W - 170), top: top + (hover[0] + 1) * cell + 6 }}>
          Token {hover[1] + 1} comes later: the causal mask hides it from token {hover[0] + 1}.
        </div>
      )}
    </div>
  );
}

export function HeatLegend({ causal }: { causal: boolean }) {
  return (
    <div className="hm-legend">
      <span>0%</span>
      <i style={{ background: `linear-gradient(90deg, ${RAMP.join(",")})` }} />
      <span>100% of a token's attention</span>
      {causal && (
        <span className="hm-masked">
          <i /> future (masked)
        </span>
      )}
    </div>
  );
}

export function Chips({
  n,
  value,
  onChange,
  prefix,
  titles,
}: {
  n: number;
  value: number;
  onChange: (v: number) => void;
  prefix: string;
  titles?: string[];
}) {
  return (
    <div className="hm-chips" role="group" aria-label={prefix}>
      <span>{prefix}</span>
      {Array.from({ length: n }, (_, i) => (
        <button key={i} className={i === value ? "on" : ""} title={titles?.[i]} onClick={() => onChange(i)}>
          {i + 1}
        </button>
      ))}
    </div>
  );
}

/** "Layer", or "Run" when a loop runs some layers more than once. */
function callPrefix(data: AttentionResult): string {
  return data.calls.some((c) => c.label.includes(", pass ")) ? "Run" : "Layer";
}

/** Compact view for the info card: one layer and head at a time, and a way to see all heads. */
export function AttentionPreview({
  docId,
  block,
  node,
  stack,
  version,
}: {
  docId: string;
  block: string | null;
  node: string;
  stack: StackInfo | null | undefined;
  version: string;
}) {
  const [prompt, setPrompt] = useState(() => defaultAttentionPrompt(stack));
  const [passes, setPasses] = useState<Passes>({});
  const { data, error, busy } = useAttention(docId, block, node, prompt, version, changedPasses(stack?.loops, passes));
  const [layer, setLayer] = useState<number | null>(null);
  const [head, setHead] = useState(0);
  const [open, setOpen] = useState(false);
  const [wrap, width] = useWidth<HTMLElement>(340);

  const L = data ? Math.min(layer ?? data.calls.length - 1, data.calls.length - 1) : 0;
  const call = data?.calls[L];
  const h = data ? Math.min(head, data.n_heads - 1) : 0;
  const tokens = data?.tokens.map((t) => t.text) ?? [];
  return (
    <section className="attn" ref={wrap}>
      <h5>Attention for a prompt</h5>
      <textarea className="attn-prompt" rows={2} value={prompt} onChange={(e) => setPrompt(e.target.value)} />
      <LoopPasses loops={stack?.loops} value={passes} onChange={setPasses} />
      {error && <div className="callout error">{error}</div>}
      {data && call && (
        <>
          {data.calls.length > 1 && (
            <Chips
              n={data.calls.length}
              value={L}
              onChange={setLayer}
              prefix={callPrefix(data)}
              titles={data.calls.map((c) => c.label)}
            />
          )}
          <Chips n={data.n_heads} value={h} onChange={setHead} prefix="Head" />
          <p className="attn-pattern">
            <b>
              {call.label}, head {h + 1}
            </b>{" "}
            {call.patterns[h]}.
          </p>
          <div className={busy ? "attn-busy" : ""}>
            <Heatmap
              tokens={tokens}
              grid={call.heads[h]}
              causal={data.causal}
              width={width}
              label={`Attention of ${call.label}, head ${h + 1}: each row is a token, each column a token it can look at`}
            />
          </div>
          <HeatLegend causal={data.causal} />
          <p className="info-note">
            Each row is a token reading the text; its row shows where its attention goes and sums to 100%.
            {!data.trained && " Untrained: random weights, so the patterns mean nothing yet."}
            {data.note && ` ${data.note}.`}
          </p>
          <button className="btn wide" onClick={() => setOpen(true)}>
            See all {data.n_heads} heads side by side
          </button>
        </>
      )}
      {open &&
        data &&
        createPortal(
          <AttentionModal
            data={data}
            layer={L}
            prompt={prompt}
            onPrompt={setPrompt}
            onLayer={setLayer}
            busy={busy}
            onClose={() => setOpen(false)}
          />,
          document.body,
        )}
    </section>
  );
}

function AttentionModal({
  data,
  layer,
  prompt,
  onPrompt,
  onLayer,
  busy,
  onClose,
}: {
  data: AttentionResult;
  layer: number;
  prompt: string;
  onPrompt: (p: string) => void;
  onLayer: (l: number) => void;
  busy: boolean;
  onClose: () => void;
}) {
  const call = data.calls[Math.min(layer, data.calls.length - 1)];
  const tokens = data.tokens.map((t) => t.text);
  const cols = data.n_heads <= 2 ? data.n_heads : data.n_heads <= 4 ? 2 : data.n_heads <= 6 ? 3 : 4;
  const [grid, gridW] = useWidth<HTMLDivElement>(840);
  const width = Math.floor((gridW - (cols - 1) * 20) / cols);
  return (
    <Modal title={`Attention in ${data.block ? `${data.block} › ` : ""}${data.node}`} onClose={onClose} wide>
      <div className="attn-modal">
        <textarea className="attn-prompt" rows={2} value={prompt} onChange={(e) => onPrompt(e.target.value)} />
        <div className="attn-modal-bar">
          {data.calls.length > 1 && (
            <Chips
              n={data.calls.length}
              value={layer}
              onChange={onLayer}
              prefix={callPrefix(data)}
              titles={data.calls.map((c) => c.label)}
            />
          )}
          <HeatLegend causal={data.causal} />
        </div>
        <div ref={grid} className={`attn-grid ${busy ? "attn-busy" : ""}`} style={{ gridTemplateColumns: `repeat(${cols}, 1fr)` }}>
          {call.heads.map((grid, h) => (
            <figure key={h}>
              <figcaption>
                <b>Head {h + 1}</b> {call.patterns[h]}
              </figcaption>
              <Heatmap
                tokens={tokens}
                grid={grid}
                causal={data.causal}
                width={width}
                label={`${call.label}, head ${h + 1}`}
              />
            </figure>
          ))}
        </div>
        <p className="info-note">
          {call.label}. Rows: each token as it reads the text. Columns: the tokens it can look at. Different heads
          learn to look for different things; together they give each token the context it needs.
          {!data.trained && " Untrained: random weights, so the patterns mean nothing yet."}
        </p>
      </div>
    </Modal>
  );
}
