import { useEffect, useState, type PointerEvent } from "react";
import { api } from "../api";
import { tokenText } from "../format";
import type { StackInfo } from "../types";
import { Chips, defaultAttentionPrompt, pct, RAMP, rampColor, useWidth } from "./Attention";
import { changedPasses, LoopPasses, type Passes } from "./LoopPasses";

export type RoutingResult = {
  node: string;
  block: string | null;
  tokens: { id: number; text: string }[];
  calls: {
    path: string;
    label: string;
    probs: number[][];
    chosen: number[][];
    weights: number[][];
    load: number[];
    summary: string;
  }[];
  n_experts: number;
  top_k: number;
  normalize: boolean;
  trained: boolean;
  note: string;
  passes: Record<string, number>;
};

function useRouting(docId: string, block: string | null, node: string, prompt: string, version: string, passes: Passes | null) {
  const [data, setData] = useState<RoutingResult | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const passKey = JSON.stringify(passes);
  useEffect(() => {
    let live = true;
    setBusy(true);
    const t = setTimeout(() => {
      api<RoutingResult>(`/api/graphs/${docId}/routing`, { node, block, prompt, passes: JSON.parse(passKey) })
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

const BAR = "#1757ac"; // the ramp's dark step: one hue for every magnitude here

/**
 * Where a mixture of experts sends each token. Rows are tokens, columns
 * experts; a cell's shade is the router's probability, an outlined cell is
 * an expert the token was sent to (with its weight). Bars on top: each
 * expert's share of all the choices.
 */
export function RoutingMap({
  tokens,
  call,
  topK,
  width,
}: {
  tokens: string[];
  call: RoutingResult["calls"][number];
  topK: number;
  width: number;
}) {
  const T = tokens.length;
  const E = call.load.length;
  const labelW = 40;
  const cw = Math.max(6, Math.min(44, Math.floor((width - labelW) / E)));
  const ch = Math.min(18, Math.max(8, cw));
  const barH = 30;
  const head = barH + 16;
  const W = labelW + cw * E;
  const H = head + ch * T;
  const maxLoad = Math.max(...call.load, 1 / E);
  const even = 1 / E;
  const [hover, setHover] = useState<{ t: number | null; e: number } | null>(null);
  const slot = (t: number, e: number) => call.chosen[t].indexOf(e);

  const onMove = (ev: PointerEvent<SVGSVGElement>) => {
    const r = ev.currentTarget.getBoundingClientRect();
    const e = Math.floor((ev.clientX - r.left - labelW) / cw);
    const y = ev.clientY - r.top;
    if (e < 0 || e >= E) return setHover(null);
    if (y < head) return setHover({ t: null, e });
    const t = Math.floor((y - head) / ch);
    setHover(t >= 0 && t < T ? { t, e } : null);
  };
  const y = (v: number) => barH - (v / maxLoad) * (barH - 2);
  return (
    <div className="heatmap">
      <svg
        width={W}
        height={H}
        role="img"
        aria-label={`Routing of ${call.label}: rows are tokens, columns experts`}
        onPointerMove={onMove}
        onPointerLeave={() => setHover(null)}
      >
        {call.load.map((v, e) => (
          <rect
            key={`bar-${e}`}
            x={labelW + e * cw + 1}
            y={y(v)}
            width={Math.max(2, cw - 3)}
            height={barH - y(v)}
            rx={cw >= 10 ? 2 : 0}
            fill={BAR}
            opacity={hover && hover.e !== e ? 0.45 : 1}
          />
        ))}
        <line x1={labelW} x2={W} y1={y(even)} y2={y(even)} className="rt-even" />
        <line x1={labelW} x2={W} y1={barH + 0.5} y2={barH + 0.5} className="rt-axis" />
        {cw >= 14 &&
          call.load.map((_, e) => (
            <text
              key={`n-${e}`}
              x={labelW + e * cw + cw / 2}
              y={barH + 12}
              textAnchor="middle"
              className={`hm-label ${hover?.e === e ? "on" : ""}`}
            >
              {e + 1}
            </text>
          ))}
        {call.probs.map((row, t) =>
          row.map((v, e) => (
            <rect
              key={`${t}-${e}`}
              x={labelW + e * cw}
              y={head + t * ch}
              width={cw - 1}
              height={ch - 1}
              rx={1.5}
              fill={rampColor(v)}
            />
          )),
        )}
        {call.chosen.map((row, t) =>
          row.map((e) => (
            <rect
              key={`c-${t}-${e}`}
              x={labelW + e * cw + 0.75}
              y={head + t * ch + 0.75}
              width={cw - 2.5}
              height={ch - 2.5}
              rx={1.5}
              className="rt-chosen"
            />
          )),
        )}
        {hover?.t != null && (
          <rect x={labelW} y={head + hover.t * ch - 0.5} width={cw * E} height={ch} className="hm-row" />
        )}
        {ch >= 10 &&
          tokens.map((tk, t) => (
            <text
              key={`t-${t}`}
              x={labelW - 4}
              y={head + t * ch + ch / 2 + 3.5}
              textAnchor="end"
              className={`hm-label ${hover?.t === t ? "on" : ""}`}
            >
              {tokenText(tk).slice(0, 6)}
            </text>
          ))}
      </svg>
      {hover && (
        <div
          className="hm-tip"
          style={{
            left: Math.min(W - 170, Math.max(0, labelW + hover.e * cw - 60)),
            top: hover.t == null ? head : head + (hover.t + 1) * ch + 6,
          }}
        >
          {hover.t == null ? (
            <>
              Expert {hover.e + 1} gets <b>{pct(call.load[hover.e])}</b> of the choices ({pct(even)} would be even).
            </>
          ) : slot(hover.t, hover.e) >= 0 ? (
            <>
              Token <code>{tokenText(tokens[hover.t])}</code> goes to expert {hover.e + 1}: router{" "}
              {pct(call.probs[hover.t][hover.e])}, weight <b>{pct(call.weights[hover.t][slot(hover.t, hover.e)])}</b>{" "}
              of its output.
            </>
          ) : (
            <>
              Router gives expert {hover.e + 1} {pct(call.probs[hover.t][hover.e])} for token{" "}
              <code>{tokenText(tokens[hover.t])}</code>, not in its top {topK}: that expert does not run for it.
            </>
          )}
        </div>
      )}
    </div>
  );
}

export function RoutingLegend({ topK }: { topK: number }) {
  return (
    <div className="hm-legend">
      <span>0%</span>
      <i style={{ background: `linear-gradient(90deg, ${RAMP.join(",")})` }} />
      <span>100% router probability</span>
      <span className="rt-key">
        <i className="rt-key-chosen" /> sent there (top {topK})
      </span>
      <span className="rt-key">
        <i className="rt-key-bar" /> share of choices
      </span>
    </div>
  );
}

/** For the info card: a prompt, the layer to look at, and the routing map. */
export function RoutingPreview({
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
  const { data, error, busy } = useRouting(docId, block, node, prompt, version, changedPasses(stack?.loops, passes));
  const [layer, setLayer] = useState<number | null>(null);
  const [wrap, width] = useWidth<HTMLElement>(340);
  const L = data ? Math.min(layer ?? 0, data.calls.length - 1) : 0;
  const call = data?.calls[L];
  return (
    <section className="attn" ref={wrap}>
      <h5>Which experts each token goes to</h5>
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
              prefix="Layer"
              titles={data.calls.map((c) => c.label)}
            />
          )}
          <p className="attn-pattern">
            <b>{call.label}</b> {call.summary}.
          </p>
          <div className={busy ? "attn-busy" : ""}>
            <RoutingMap tokens={data.tokens.map((t) => t.text)} call={call} topK={data.top_k} width={width} />
          </div>
          <RoutingLegend topK={data.top_k} />
          <p className="info-note">
            Each token runs only the {data.top_k} expert{data.top_k > 1 ? "s" : ""} outlined in its row; their outputs
            are added, weighted by the router.
            {!data.trained && " Untrained: random weights, so the routing means nothing yet."}
            {data.note && ` ${data.note}.`}
          </p>
        </>
      )}
    </section>
  );
}
