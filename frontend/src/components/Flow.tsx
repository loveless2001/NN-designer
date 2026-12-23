import { useEffect, useMemo, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { api } from "../api";
import { fullCount, tokenText } from "../format";
import type { StackInfo, Token } from "../types";
import { pct } from "./Attention";
import { changedPasses, LoopPasses, type Passes } from "./LoopPasses";
import { Modal } from "./Panels";

type Guess = Token & { prob: number };
/** An arrow: in layer run `call`, token `to` reads the key and value of token `from`. */
type Arrow = [call: number, to: number, from: number];
type Grid = (number | null)[][];

type FlowResult = {
  tokens: Token[];
  target: number;
  calls: { label: string; attention: number[][]; effect: Grid; left: Grid }[];
  predictions: Guess[];
  before: Guess[];
  after: Guess[] | null;
  strongest: { call: number; to: number; from: number; effect: number; attention: number; left: number }[];
  measured: number;
  arrows: number;
  trained: boolean;
  note: string;
};

type CacheResult = {
  tokens: Token[];
  prompt_len: number;
  columns: number;
  steps: Guess[];
  calls: {
    label: string;
    attention: number[][];
    query_heads: number;
    kv_heads: number;
    key_dim: number;
    value_dim: number;
    values_per_token: number;
  }[];
  values_per_token: number;
  context: number;
  drift: number;
  stable: boolean;
  trained: boolean;
  note: string;
};

type Mode = "flow" | "cache";

function useResult<T>(path: string, body: unknown, on: boolean) {
  const key = JSON.stringify(body);
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    if (!on) {
      setBusy(false);
      return;
    }
    let live = true;
    setBusy(true);
    const t = setTimeout(() => {
      api<T>(path, JSON.parse(key))
        .then((r) => live && (setData(r), setError("")))
        .catch((e) => live && (setData(null), setError((e as Error).message)))
        .finally(() => live && setBusy(false));
    }, 300);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [path, key, on]);
  return { data, error, busy };
}

/** The width of an element that may appear later than the component (after loading). */
function useMeasured(fallback: number) {
  const [el, setEl] = useState<HTMLElement | null>(null);
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, [el]);
  return [setEl, width] as const;
}

const Tok = ({ t }: { t: string }) => <code>{tokenText(t)}</code>;
const same = (a: Arrow, b: Arrow) => a.every((x, i) => x === b[i]);

/** Bytes at 16 bits per number, the usual way to store a cache. */
function size(numbers: number): string {
  const b = numbers * 2;
  if (b >= 2 ** 30) return `${(b / 2 ** 30).toFixed(1)} GB`;
  if (b >= 2 ** 20) return `${(b / 2 ** 20).toFixed(1)} MB`;
  return `${(b / 1024).toFixed(b < 10240 ? 1 : 0)} KB`;
}

/** Opens the Flow view for a language model. */
export function FlowButton({
  stack,
  prompt,
  className,
  children,
}: {
  stack: StackInfo;
  prompt?: string;
  className?: string;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button className={className} onClick={() => setOpen(true)}>
        {children}
      </button>
      {open && createPortal(<FlowModal stack={stack} prompt={prompt} onClose={() => setOpen(false)} />, document.body)}
    </>
  );
}

function FlowModal({ stack, prompt: first, onClose }: { stack: StackInfo; prompt?: string; onClose: () => void }) {
  const [mode, setMode] = useState<Mode>("flow");
  const [prompt, setPrompt] = useState(() => {
    const name = stack.weights?.dataset ?? stack.training?.dataset;
    return first || stack.datasets.find((d) => d.name === name)?.prompt || "the cat sat on the mat";
  });
  const [passes, setPasses] = useState<Passes>({});
  const props = { docId: stack.doc, prompt, passes: changedPasses(stack.loops, passes), looped: Boolean(stack.loops?.length) };
  // A new prompt or pass count is a new picture: cuts, target and step start over.
  const key = JSON.stringify([prompt, props.passes]);
  return (
    <Modal title="How information flows" onClose={onClose} wide="full">
      <div className="flowview">
        <div className="flow-bar">
          <div className="seg" role="group" aria-label="View">
            <button className={mode === "flow" ? "on" : ""} aria-pressed={mode === "flow"} onClick={() => setMode("flow")}>
              What the prediction depends on
            </button>
            <button className={mode === "cache" ? "on" : ""} aria-pressed={mode === "cache"} onClick={() => setMode("cache")}>
              KV cache
            </button>
          </div>
          <textarea
            className="attn-prompt"
            aria-label="Prompt"
            rows={prompt.includes("\n") ? 3 : 1}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
          />
        </div>
        <LoopPasses loops={stack.loops} value={passes} onChange={setPasses} />
        {mode === "flow" ? <DependsView key={key} {...props} /> : <CacheView key={key} {...props} />}
      </div>
    </Modal>
  );
}

type ViewProps = { docId: string; prompt: string; passes: Passes | null; looped: boolean };

// ---------------------------------------------------------------------------
// the drawing both views share: tokens left to right, layers bottom to top

type Layout = ReturnType<typeof layoutFor>;
const LEFT = 92;
const TOP = 46;
const BOTTOM = 30;

function layoutFor(width: number, cols: number, rows: number) {
  const col = Math.max(32, Math.min(92, Math.floor((width - LEFT - 12) / cols)));
  const row = rows <= 4 ? 88 : rows <= 8 ? 70 : 58;
  const top = (r: number) => TOP + (rows - 1 - r) * row;
  return {
    col,
    row,
    W: LEFT + col * cols + 12,
    H: TOP + row * rows + BOTTOM,
    x: (i: number) => LEFT + col * i + col / 2,
    box: (r: number) => top(r) + 14, // the attention computation
    dot: (r: number) => top(r) + 36, // the key and value it leaves for later tokens
    base: TOP + row * rows,
  };
}

/** From token `from`'s key and value, under the tokens between, up into token `to`'s attention. */
function arc(l: Layout, r: number, to: number, from: number, start: [number, number] = [6, 0]): string {
  const [x0, x1, y0, y1] = [l.x(from) + start[0], l.x(to) - 1, l.dot(r) + start[1], l.box(r) + 8];
  const dip = y0 + Math.min(l.row - 44, 6 + 5 * (to - from));
  const d = x1 - x0;
  return `M${x0},${y0} C${x0 + d * 0.3},${dip} ${x1 - Math.min(26, d * 0.35)},${dip} ${x1},${y1}`;
}

const strokeOf = (v: number) => ({ strokeWidth: 1.2 + 5 * Math.sqrt(v), opacity: 0.3 + 0.7 * Math.sqrt(v) });

function Labels({ l, calls }: { l: Layout; calls: { label: string }[] }) {
  return (
    <>
      {calls.map((c, r) => (
        <text key={r} x={4} y={l.box(r) + 12} className="flow-layer">
          <title>{c.label}</title>
          {c.label.length > 15 ? `${c.label.slice(0, 14)}…` : c.label}
        </text>
      ))}
    </>
  );
}

function Residual({ l, i, dim }: { l: Layout; i: number; dim?: boolean }) {
  return (
    <g className={`flow-residual ${dim ? "dim" : ""}`}>
      <line x1={l.x(i)} y1={l.base} x2={l.x(i)} y2={TOP - 6} />
      <path d={`M${l.x(i) - 4},${TOP - 2} l4,-7 l4,7`} />
    </g>
  );
}

// ---------------------------------------------------------------------------
// what the prediction depends on

function DependsView({ docId, prompt, passes }: ViewProps) {
  const [target, setTarget] = useState<number | null>(null);
  const [shade, setShade] = useState<"effect" | "attention">("effect");
  const [cuts, setCuts] = useState<Arrow[]>([]);
  const [hover, setHover] = useState<Arrow | null>(null);
  const [wrap, width] = useMeasured(700);
  const path = `/api/graphs/${docId}/flow`;
  const { data, error, busy } = useResult<FlowResult>(path, { prompt, passes, target }, true);
  const cut = useResult<FlowResult>(path, { prompt, passes, target, cuts, effects: false }, cuts.length > 0);
  const compared = cuts.length && !cut.busy ? cut.data : null;

  const toggle = (a: Arrow) => setCuts((cs) => (cs.some((c) => same(c, a)) ? cs.filter((c) => !same(c, a)) : [...cs, a]));

  const arrows = useMemo(() => {
    if (!data) return [];
    const floor = shade === "effect" ? 0.01 : 0.05;
    const out: { a: Arrow; v: number }[] = [];
    data.calls.forEach((c, r) =>
      c[shade].forEach((row, to) => row.forEach((v, from) => from < to && v != null && v >= floor && out.push({ a: [r, to, from], v }))),
    );
    return out.sort((p, q) => p.v - q.v); // the strongest are drawn last, on top
  }, [data, shade]);

  if (error) return <div className="callout error">{error}</div>;
  if (!data) return <p className="muted">Cutting every arrow to see which ones matter…</p>;

  const tokens = data.tokens.map((t) => t.text);
  const l = layoutFor(width, tokens.length, data.calls.length);
  const info = hover && {
    label: data.calls[hover[0]].label,
    attention: data.calls[hover[0]].attention[hover[1]][hover[2]],
    effect: data.calls[hover[0]].effect[hover[1]][hover[2]],
    left: data.calls[hover[0]].left[hover[1]][hover[2]],
  };
  const drawn = [...arrows, ...cuts.filter((c) => !arrows.some((x) => same(x.a, c))).map((a) => ({ a, v: 0 }))];
  return (
    <>
      <p className="flow-lead">
        Each token's state rises through the layers (gray). In every layer it leaves a key and value (purple dot) that
        later tokens can read.{" "}
        {shade === "effect"
          ? "An arrow's thickness is how much of the prediction moves when that arrow alone is cut."
          : "An arrow's thickness is attention: how much a token reads, whether or not it matters for the prediction."}{" "}
        Click an arrow to cut it.
      </p>
      <div className="flow-main">
        <div>
          <div className="flow-tools">
            <div className="seg" role="group" aria-label="Arrow thickness">
              <button className={shade === "effect" ? "on" : ""} aria-pressed={shade === "effect"} onClick={() => setShade("effect")}>
                Effect
              </button>
              <button className={shade === "attention" ? "on" : ""} aria-pressed={shade === "attention"} onClick={() => setShade("attention")}>
                Attention
              </button>
            </div>
            <span className="muted small">
              {arrows.length
                ? `${arrows.length} arrows of ${shade === "effect" ? "1%" : "5%"} or more`
                : "No single arrow moves the prediction by 1%"}
            </span>
          </div>
          <div className={`flow-canvas ${busy ? "attn-busy" : ""}`} ref={wrap}>
            <svg width={l.W} height={l.H} role="img" aria-label={`Arrows between ${tokens.length} tokens in ${data.calls.length} layers; the strongest are listed beside the picture`}>
              <Labels l={l} calls={data.calls} />
              {tokens.map((t, i) => (
                <g key={i}>
                  <Residual l={l} i={i} dim={i > data.target} />
                  {data.calls.map((_, r) => (
                    <g key={r} opacity={i > data.target ? 0.35 : 1}>
                      <rect x={l.x(i) - 9} y={l.box(r) - 5} width={18} height={13} rx={3} className="flow-attn" />
                      <circle cx={l.x(i)} cy={l.dot(r)} r={5} className="flow-kv" />
                    </g>
                  ))}
                  <text x={l.x(i)} y={l.base + 19} className="flow-token">
                    {tokenText(t).slice(0, Math.max(3, Math.floor(l.col / 8)))}
                  </text>
                </g>
              ))}
              {drawn.map(({ a, v }) => {
                const isCut = cuts.some((c) => same(c, a));
                const on = hover !== null && same(hover, a);
                return (
                  <g key={a.join()} className={`flow-arrow ${isCut ? "cut" : shade} ${on ? "on" : ""}`}>
                    <path d={arc(l, ...a)} style={isCut ? undefined : strokeOf(v)} />
                    <path
                      className="hit"
                      d={arc(l, ...a)}
                      onPointerEnter={() => setHover(a)}
                      onPointerLeave={() => setHover(null)}
                      onClick={() => toggle(a)}
                    />
                  </g>
                );
              })}
              {data.predictions.map((p, i) => (
                <g key={i} className={`flow-out ${i === data.target ? "on" : ""}`} onClick={() => setTarget(i)}>
                  <title>{`After ${tokenText(tokens[i])}: ${tokenText(p.text)} ${pct(p.prob)}. Click to see what it depends on.`}</title>
                  <rect x={l.x(i) - l.col / 2 + 2} y={8} width={l.col - 4} height={24} rx={6} />
                  <text x={l.x(i)} y={24}>
                    {tokenText(p.text).slice(0, Math.max(3, Math.floor(l.col / 9)))}
                  </text>
                </g>
              ))}
              <text x={4} y={24} className="flow-layer">
                Predicts next
              </text>
              <text x={4} y={l.base + 19} className="flow-layer">
                Token
              </text>
            </svg>
          </div>
          <div className="flow-info" aria-live="polite">
            {hover && info ? (
              <>
                <b>{info.label}</b>: <Tok t={tokens[hover[1]]} /> reads <Tok t={tokens[hover[2]]} /> with{" "}
                {pct(info.attention)} of its attention.{" "}
                {info.effect == null
                  ? hover[1] > data.target
                    ? "It comes after the chosen prediction, so it cannot affect it."
                    : "Its effect was not measured."
                  : `Cutting it moves ${pct(info.effect)} of the prediction: ${tokenText(data.before[0].text)} goes from ${pct(data.before[0].prob)} to ${pct(info.left ?? 0)}.`}
              </>
            ) : (
              "Point at an arrow for its numbers. Click a prediction at the top to see what that one depends on."
            )}
          </div>
        </div>
        <aside className="flow-side">
          <h4>
            After <Tok t={tokens[data.target]} />, the model predicts
          </h4>
          <Predictions before={compared?.before ?? data.before} after={compared?.after ?? null} />
          {cut.error && <div className="callout error">{cut.error}</div>}
          {cuts.length > 0 && (
            <button className="btn wide" onClick={() => setCuts([])}>
              Restore {cuts.length === 1 ? "the cut arrow" : `all ${cuts.length} cut arrows`}
            </button>
          )}
          <h4>Arrows that matter most</h4>
          {data.strongest.length === 0 && <p className="muted small">Cutting any single arrow changes nothing here.</p>}
          <ul className="flow-list">
            {data.strongest.slice(0, 8).map((s) => {
              const a: Arrow = [s.call, s.to, s.from];
              const isCut = cuts.some((c) => same(c, a));
              return (
                <li key={a.join()}>
                  <button
                    className={isCut ? "on" : ""}
                    aria-pressed={isCut}
                    title={isCut ? "Restore this arrow" : "Cut this arrow"}
                    onClick={() => toggle(a)}
                    onPointerEnter={() => setHover(a)}
                    onPointerLeave={() => setHover(null)}
                  >
                    <span>
                      {data.calls[s.call].label}: <Tok t={tokens[s.to]} /> reads <Tok t={tokens[s.from]} />
                      <small>attention {pct(s.attention)}</small>
                    </span>
                    <b>{pct(s.effect)}</b>
                  </button>
                </li>
              );
            })}
          </ul>
          <p className="info-note">
            Arrows are cut one at a time, so two that carry the same information can each look unimportant. Cut both to
            find out.
            {!data.trained && " Untrained: random weights, so this means nothing yet."}
            {data.note && ` ${data.note}.`}
          </p>
        </aside>
      </div>
    </>
  );
}

function Predictions({ before, after }: { before: Guess[]; after: Guess[] | null }) {
  const rows = new Map<number, { id: number; text: string; b?: number; a?: number }>();
  before.forEach((g) => rows.set(g.id, { id: g.id, text: g.text, b: g.prob }));
  after?.forEach((g) => rows.set(g.id, { ...rows.get(g.id), id: g.id, text: g.text, a: g.prob }));
  const shown = [...rows.values()].sort((p, q) => Math.max(q.a ?? 0, q.b ?? 0) - Math.max(p.a ?? 0, p.b ?? 0)).slice(0, 5);
  return (
    <div className="flow-pred">
      {shown.map((r) => (
        <div key={r.id} className="flow-pred-row">
          <span className="sm-label">{tokenText(r.text)}</span>
          <span className="flow-pred-bars">
            <i className="before" style={{ width: `${(r.b ?? 0) * 100}%` }} />
            {after && <i className="after" style={{ width: `${(r.a ?? 0) * 100}%` }} />}
          </span>
          <span className="sm-val">
            {r.b == null ? "–" : pct(r.b)}
            {after && <b>{r.a == null ? "–" : pct(r.a)}</b>}
          </span>
        </div>
      ))}
      <div className="flow-key">
        <span>
          <i className="before" /> {after ? "before" : "probability"}
        </span>
        {after && (
          <span>
            <i className="after" /> after the cut
          </span>
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// the KV cache, step by step

function CacheView({ docId, prompt, passes, looped }: ViewProps) {
  const [newTokens, setNewTokens] = useState(8);
  const [at, setAt] = useState(1);
  const [playing, setPlaying] = useState(false);
  const [hover, setHover] = useState<[number, number] | null>(null);
  const [wrap, width] = useMeasured(700);
  const { data, error, busy } = useResult<CacheResult>(`/api/graphs/${docId}/kv_cache`, { prompt, passes, new_tokens: newTokens }, true);
  const last = data?.steps.length ?? 1;
  const step = Math.min(at, last);

  useEffect(() => {
    if (!playing) return;
    if (step >= last) {
      setPlaying(false);
      return;
    }
    const t = setTimeout(() => setAt(step + 1), 1100);
    return () => clearTimeout(t);
  }, [playing, step, last]);

  if (error) return <div className="callout error">{error}</div>;
  if (!data) return <p className="muted">Generating, and collecting every layer's keys and values…</p>;

  const P = data.prompt_len;
  const held = P + step - 1; // tokens in the cache once this step has run
  const reader = held - 1;
  const fresh = (i: number) => (step === 1 ? i < P : i === reader);
  const without = Array.from({ length: step }, (_, s) => P + s).reduce((a, b) => a + b, 0);
  const l = layoutFor(width, data.columns, data.calls.length);
  const out = data.steps[step - 1];
  const c0 = data.calls[0];
  const go = (n: number) => (setPlaying(false), setAt(Math.max(1, Math.min(last, n))));
  const h = hover && hover[1] < held ? { c: data.calls[hover[0]], i: hover[1] } : null;
  return (
    <>
      <p className="flow-lead">
        A token's keys and values never change once computed, because it cannot see later tokens. So a model can keep them
        and run only the newest token at each step. That store is the KV cache.
      </p>
      <div className="flow-main">
        <div>
          <div className="flow-tools">
            <button className="btn" disabled={step <= 1} onClick={() => go(step - 1)} aria-label="Previous step">
              ‹
            </button>
            <button className="btn" onClick={() => (playing ? setPlaying(false) : (step >= last && setAt(1), setPlaying(true)))}>
              {playing ? "Pause" : "Play"}
            </button>
            <button className="btn" disabled={step >= last} onClick={() => go(step + 1)} aria-label="Next step">
              ›
            </button>
            <input type="range" min={1} max={last} value={step} aria-label="Step" onChange={(e) => go(Number(e.target.value))} />
            <span className="flow-step">
              Step {step} of {last}
            </span>
            <label className="muted small">
              new tokens{" "}
              <select value={newTokens} onChange={(e) => setNewTokens(Number(e.target.value))}>
                {[4, 8, 16, 32].map((n) => (
                  <option key={n}>{n}</option>
                ))}
              </select>
            </label>
          </div>
          <div className={`flow-canvas ${busy ? "attn-busy" : ""}`} ref={wrap}>
            <svg width={l.W} height={l.H} role="img" aria-label={`Step ${step}: the cache holds keys and values of ${held} tokens in ${data.calls.length} layers`}>
              <Labels l={l} calls={data.calls} />
              <text x={4} y={24} className="flow-layer">
                Predicts next
              </text>
              <text x={4} y={l.base + 19} className="flow-layer">
                Token
              </text>
              {data.calls.map((c, r) =>
                c.attention[reader].slice(0, reader).map((v, from) =>
                  v >= 0.02 ? (
                    <g key={`${r}-${from}`} className="flow-arrow attention still">
                      <path d={arc(l, r, reader, from, [0, 9])} style={strokeOf(v)} />
                    </g>
                  ) : null,
                ),
              )}
              {Array.from({ length: data.columns }, (_, i) => (
                <g key={i}>
                  {fresh(i) && <Residual l={l} i={i} />}
                  {data.calls.map((_, r) => (
                    <g
                      key={r}
                      className={`flow-cell ${i >= held ? "empty" : fresh(i) ? "fresh" : "kept"}`}
                      onPointerEnter={() => setHover([r, i])}
                      onPointerLeave={() => setHover(null)}
                    >
                      {fresh(i) && <rect x={l.x(i) - 9} y={l.box(r) - 5} width={18} height={13} rx={3} className="flow-attn" />}
                      <rect x={l.x(i) - 14} y={l.dot(r) - 7} width={13} height={15} rx={3} className="kv" />
                      <rect x={l.x(i) + 1} y={l.dot(r) - 7} width={13} height={15} rx={3} className="kv" />
                      {i < held && (
                        <>
                          <text x={l.x(i) - 7.5} y={l.dot(r) + 4}>
                            K
                          </text>
                          <text x={l.x(i) + 7.5} y={l.dot(r) + 4}>
                            V
                          </text>
                        </>
                      )}
                    </g>
                  ))}
                  {i < held && (
                    <text x={l.x(i)} y={l.base + 19} className={`flow-token ${i >= P ? "new" : ""}`}>
                      {tokenText(data.tokens[i].text).slice(0, Math.max(3, Math.floor(l.col / 8)))}
                    </text>
                  )}
                </g>
              ))}
              <g className="flow-out on still">
                <rect x={l.x(reader) - l.col / 2 + 2} y={8} width={l.col - 4} height={24} rx={6} />
                <text x={l.x(reader)} y={24}>
                  {tokenText(out.text).slice(0, Math.max(3, Math.floor(l.col / 9)))}
                </text>
              </g>
            </svg>
          </div>
          <div className="flow-info" aria-live="polite">
            {h ? (
              <>
                <b>{h.c.label}</b>, token <Tok t={data.tokens[h.i].text} />: {h.c.kv_heads} heads × ({h.c.key_dim} for the
                key + {h.c.value_dim} for the value) = {fullCount(h.c.values_per_token)} numbers. <Tok t={data.tokens[reader].text} />{" "}
                gives it {pct(h.c.attention[reader][h.i])} of its attention.
              </>
            ) : step === 1 ? (
              <>
                <b>The prompt.</b> All {P} tokens run at once and every layer stores their keys and values. The last one
                predicts <Tok t={out.text} /> ({pct(out.prob)}).
              </>
            ) : (
              <>
                Only <Tok t={data.tokens[reader].text} /> runs. Each layer adds its key and value, then reads all {held} stored
                (thicker: more attention). It predicts <Tok t={out.text} /> ({pct(out.prob)}).
              </>
            )}
          </div>
          <div className="flow-key">
            <span>
              <i className="fresh" /> computed in this step
            </span>
            <span>
              <i className="kept" /> read from the cache
            </span>
            <span>
              <i className="empty" /> not there yet
            </span>
          </div>
        </div>
        <aside className="flow-side">
          <h4>In the cache</h4>
          <p className="flow-big">{size(held * data.values_per_token)}</p>
          <p className="muted small">
            {held} tokens × {fullCount(data.values_per_token)} numbers, at 16 bits each. At the full context of{" "}
            {fullCount(data.context)} tokens: {size(data.context * data.values_per_token)}.
          </p>
          <h4>Tokens run so far</h4>
          <Work label="With a cache" n={held} max={without} on />
          <Work label="Without" n={without} max={without} />
          <p className="muted small">
            Without one, every step runs the whole text again. This app's Generate does that: it keeps things simple, and
            these models are small.
          </p>
          <p className="info-note">
            {data.stable
              ? "Checked on this model: the prompt's keys and values were the same before and after generating."
              : `Careful: this model's keys and values changed by up to ${pct(data.drift)} while generating, so a cache would change its output.`}
            {c0.kv_heads < c0.query_heads &&
              ` Its ${c0.query_heads} query heads share ${c0.kv_heads} key/value ${c0.kv_heads === 1 ? "head" : "heads"} (grouped-query attention), which makes the cache ${+(c0.query_heads / c0.kv_heads).toFixed(1)}× smaller.`}
            {looped && " A loop reuses its weights, not its cache: every pass stores its own keys and values."}
            {!data.trained && " Untrained: random weights, so the text and the arrows mean nothing yet. The sizes are right."}
            {data.note && ` ${data.note}.`}
          </p>
        </aside>
      </div>
    </>
  );
}

function Work({ label, n, max, on }: { label: string; n: number; max: number; on?: boolean }) {
  return (
    <div className="flow-work">
      <span>{label}</span>
      <span className="flow-pred-bars">
        <i className={on ? "fresh" : "before"} style={{ width: `${(n / max) * 100}%` }} />
      </span>
      <b>{fullCount(n)}</b>
    </div>
  );
}
