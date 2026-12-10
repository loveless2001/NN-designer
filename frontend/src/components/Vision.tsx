import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { fullCount } from "../format";
import { probeBody, probeKey, setProbe, useProbe, type Probe } from "../probe";
import type {
  ClassifyResult,
  Doc,
  EvalItem,
  EvalResult,
  FeatureResult,
  ImageDatasetInfo,
  ImageSamples,
  StackInfo,
  TrainPoint,
} from "../types";
import { Chips, pct, RAMP, rampColor, useWidth } from "./Attention";

// ---------------------------------------------------------------------------
// pictures

function bytesOf(b64: string): Uint8Array {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

function hex(c: string): [number, number, number] {
  return [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16)) as [number, number, number];
}

function lut(stops: string[]): Uint8Array {
  const rgb = stops.map(hex);
  const out = new Uint8Array(256 * 3);
  for (let v = 0; v < 256; v++) {
    const t = (v / 255) * (rgb.length - 1);
    const i = Math.min(rgb.length - 2, Math.floor(t));
    const f = t - i;
    for (let k = 0; k < 3; k++) out[v * 3 + k] = Math.round(rgb[i][k] * (1 - f) + rgb[i + 1][k] * f);
  }
  return out;
}

/** Negative blue, zero neutral gray, positive orange: for weights, where the sign matters. */
const DIVERGING = ["#1757ac", "#6aabf1", "#e5e7eb", "#f3a15f", "#c2410c"];
const LUTS = { diverging: lut(DIVERGING), ramp: lut(RAMP) };
export const divergingColor = (v: number) => {
  const i = Math.round(Math.max(0, Math.min(1, (v + 1) / 2)) * 255) * 3;
  const l = LUTS.diverging;
  return `rgb(${l[i]},${l[i + 1]},${l[i + 2]})`;
};

/** A picture sent as base64 bytes [C, H, W]: color when C is 3, else through a color map. */
export function Pixels({
  data,
  shape,
  size,
  map = "gray",
  title,
  className,
  onClick,
}: {
  data: string;
  shape: number[];
  size: number;
  map?: "gray" | "diverging" | "ramp";
  title?: string;
  className?: string;
  onClick?: () => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [c, h, w] = shape;
  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const bytes = bytesOf(data);
    cv.width = w;
    cv.height = h;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(w, h);
    const n = h * w;
    const table = map === "gray" ? null : LUTS[map];
    for (let i = 0; i < n; i++) {
      let r: number, g: number, b: number;
      if (c === 3) [r, g, b] = [bytes[i], bytes[n + i], bytes[2 * n + i]];
      else if (table) [r, g, b] = [table[bytes[i] * 3], table[bytes[i] * 3 + 1], table[bytes[i] * 3 + 2]];
      else r = g = b = bytes[i];
      img.data[i * 4] = r;
      img.data[i * 4 + 1] = g;
      img.data[i * 4 + 2] = b;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [data, c, h, w, map]);
  return (
    <canvas
      ref={ref}
      className={`px ${className ?? ""} ${onClick ? "clickable" : ""}`}
      style={{ width: size, height: (size * h) / w }}
      title={title}
      onClick={onClick}
    />
  );
}

const acc = (v: number) => `${(v * 100).toFixed(1)}%`;
const describeShape = (s: number[]) => `${s[1]}×${s[2]} ${s[0] === 1 ? "gray" : "color"}`;
const mb = (bytes: number) => `${Math.round(bytes / 1e6)} MB`;

/** The dataset this model trained on, else its training setting. */
export function imageDatasetOf(stack: StackInfo): string {
  return String(stack.weights?.dataset ?? stack.training?.dataset ?? "digits");
}

// ---------------------------------------------------------------------------
// the Data tab: what the pictures look like, and how they reach the model

export function DataPanel({ stack, onError }: { stack: StackInfo; onError: (m: string) => void }) {
  const list = stack.image_datasets ?? [];
  const [name, setName] = useState(imageDatasetOf(stack));
  const [samples, setSamples] = useState<ImageSamples | null>(null);
  const [downloading, setDownloading] = useState("");
  const [available, setAvailable] = useState<Record<string, boolean>>({});
  const ds = list.find((d) => d.name === name);
  const ready = ds && (ds.available || available[ds.name]);

  useEffect(() => {
    if (!ready) {
      setSamples(null);
      return;
    }
    let live = true;
    api<ImageSamples>(`/api/images/${name}/samples`)
      .then((r) => live && setSamples(r))
      .catch((e) => live && onError((e as Error).message));
    return () => {
      live = false;
    };
  }, [name, ready, onError]);

  useEffect(() => {
    const on = (e: Event) => {
      const ev = (e as CustomEvent).detail as { dataset: string; message: string; done?: boolean };
      if (ev.dataset === name && !ev.done) setDownloading(ev.message);
    };
    window.addEventListener("nnd-download", on);
    return () => window.removeEventListener("nnd-download", on);
  }, [name]);

  const download = async () => {
    if (!ds) return;
    setDownloading(`downloading ${ds.title} (${mb(ds.download)})`);
    try {
      await api(`/api/images/${ds.name}/download`, {});
      setAvailable((a) => ({ ...a, [ds.name]: true }));
    } catch (e) {
      onError((e as Error).message);
    } finally {
      setDownloading("");
    }
  };

  return (
    <div className="stack-body">
      <p className="lead">
        A classifier learns from labelled pictures. Each picture becomes a tensor of numbers, one per pixel and color
        channel; the label is the class it should pick.
      </p>
      <label className="field">
        <span className="field-name">dataset</span>
        <ImageDatasetSelect datasets={list} value={name} onChange={setName} />
      </label>
      {ds && (
        <>
          <p className="small">{ds.description}</p>
          <div className="ds-facts">
            <span>
              <b>{fullCount(ds.train)}</b> training
            </span>
            <span>
              <b>{fullCount(ds.val)}</b> validation
            </span>
            <span>{describeShape(ds.shape)}</span>
            <span>{ds.classes.length} classes</span>
          </div>
          {ds.note && <div className={`callout ${ds.fits ? "info" : "error"}`}>{sentence(ds.note)}</div>}
          {!ready && (
            <div className="download-box">
              <span className="muted small">
                Not downloaded yet: {mb(ds.download)}, once. Training on it downloads it too.
              </span>
              <button className="btn" disabled={Boolean(downloading)} onClick={download}>
                {downloading ? "Downloading…" : `Download ${mb(ds.download)}`}
              </button>
              {downloading && <div className="muted small">{downloading}</div>}
            </div>
          )}
          {samples && samples.name === name && (
            <>
              <div className="sample-grid">
                {samples.rows.map((row) => (
                  <div key={row.label} className="sample-row">
                    <span className="sample-label">{row.label}</span>
                    {row.images.map((img, i) => (
                      <Pixels key={i} data={img} shape={samples.shape} size={30} />
                    ))}
                  </div>
                ))}
              </div>
              <p className="muted small">
                Pixels are scaled to 0–1, then shifted and scaled so the training pictures have mean 0 and standard
                deviation 1: <code>(x − {samples.mean.toFixed(3)}) / {samples.std.toFixed(3)}</code>.
              </p>
            </>
          )}
          {ds.credit && <p className="muted small">By {ds.credit}.</p>}
        </>
      )}
    </div>
  );
}

const sentence = (s: string) => `${s[0].toUpperCase()}${s.slice(1)}.`;

export function ImageDatasetSelect({
  datasets,
  value,
  onChange,
  disabled,
  onlyAvailable,
}: {
  datasets: ImageDatasetInfo[];
  value: string;
  onChange: (v: string) => void;
  disabled?: boolean;
  onlyAvailable?: boolean;
}) {
  return (
    <select value={value} disabled={disabled} onChange={(e) => onChange(e.target.value)}>
      {datasets
        .filter((d) => !onlyAvailable || d.available || d.name === value)
        .map((d) => (
          <option key={d.name} value={d.name} disabled={d.fits === false}>
            {d.title} · {describeShape(d.shape)}
            {d.builtin ? "" : d.available ? "" : ` · download ${mb(d.download)}`}
            {d.fits === false ? " · doesn't fit" : ""}
          </option>
        ))}
    </select>
  );
}

// ---------------------------------------------------------------------------
// the Predict tab: accuracy, mix-ups, one picture at a time, your own drawing

export function PredictPanel({ doc, stack, onError }: { doc: Doc; stack: StackInfo; onError: (m: string) => void }) {
  const usable = (stack.image_datasets ?? []).filter((d) => d.fits !== false);
  const [dataset, setDataset] = useState(imageDatasetOf(stack));
  const [ev, setEv] = useState<EvalResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [show, setShow] = useState<"all" | "mistakes">("mistakes");
  const probe = useProbe();
  const [result, setResult] = useState<ClassifyResult | null>(null);
  const saved = stack.weights?.saved ?? 0;

  useEffect(() => {
    let live = true;
    setLoading(true);
    api<EvalResult>(`/api/graphs/${doc.id}/evaluate`, { dataset })
      .then((r) => {
        if (!live) return;
        setEv(r);
        if (!r.mistakes.length) setShow("all");
      })
      .catch((e) => live && (setEv(null), onError((e as Error).message)))
      .finally(() => live && setLoading(false));
    return () => {
      live = false;
    };
  }, [doc.id, dataset, saved, onError]);

  const key = probeKey(probe);
  useEffect(() => {
    if (!probe || probe.dataset !== dataset) {
      setResult(null);
      return;
    }
    let live = true;
    api<ClassifyResult>(`/api/graphs/${doc.id}/classify`, probeBody(probe))
      .then((r) => live && setResult(r))
      .catch((e) => live && onError((e as Error).message));
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [doc.id, key, dataset, saved, onError]);

  const shape = usable.find((d) => d.name === dataset)?.shape ?? ev?.shape ?? [1, 28, 28];
  const items = ev ? (show === "mistakes" ? ev.mistakes : ev.gallery) : [];
  return (
    <div className="stack-body">
      <p className="lead">
        For each picture the model gives one score per class; softmax turns the scores into probabilities and the
        highest one is its answer.
      </p>
      <label className="field">
        <span className="field-name">pictures from</span>
        <ImageDatasetSelect datasets={usable} value={dataset} onChange={setDataset} onlyAvailable />
      </label>
      {ev && !ev.trained && (
        <div className="callout info">Untrained: random weights, so the answers are guesses. Train it first.</div>
      )}
      {ev?.note && <div className="callout info">{sentence(ev.note)}</div>}

      <DrawPad shape={shape} dataset={dataset} active={Boolean(probe && "pixels" in probe)} />

      {result && <ResultCard result={result} />}

      {loading && !ev && <p className="muted small">Checking the validation pictures…</p>}
      {ev && (
        <>
          <div className="eval-head">
            <span className="hero-number">{(ev.accuracy * 100).toFixed(1)}%</span>
            <span className="muted small">
              right on {fullCount(ev.images)} validation pictures it never trained on
            </span>
          </div>
          <div className="seg" role="group" aria-label="Which pictures">
            <button className={show === "mistakes" ? "on" : ""} onClick={() => setShow("mistakes")}>
              Mistakes ({ev.mistakes.length})
            </button>
            <button className={show === "all" ? "on" : ""} onClick={() => setShow("all")}>
              All
            </button>
          </div>
          {items.length === 0 ? (
            <p className="muted small">No mistakes in these {fullCount(ev.images)} pictures.</p>
          ) : (
            <Gallery items={items} ev={ev} dataset={dataset} selected={probe} />
          )}
          <p className="muted small">
            {show === "mistakes" ? "The surest mistakes first. " : ""}Click a picture to see the model's probabilities,
            then click a layer on the canvas to see what it does with it.
          </p>
          <Confusion ev={ev} />
        </>
      )}
    </div>
  );
}

function Gallery({
  items,
  ev,
  dataset,
  selected,
}: {
  items: EvalItem[];
  ev: EvalResult;
  dataset: string;
  selected: Probe | null;
}) {
  return (
    <div className="gallery">
      {items.map((it) => {
        const wrong = it.predicted !== it.label;
        const on = selected && !("pixels" in selected) && selected.dataset === dataset && selected.index === it.index;
        return (
          <button
            key={it.index}
            className={`thumb ${wrong ? "wrong" : ""} ${on ? "on" : ""}`}
            title={`#${it.index}: true ${ev.classes[it.label]}, predicted ${ev.classes[it.predicted]} (${pct(it.prob)})`}
            onClick={() => setProbe({ dataset, index: it.index })}
          >
            <Pixels data={it.image} shape={ev.shape} size={40} />
            <span className="thumb-label">
              {wrong ? "✗ " : ""}
              {ev.classes[it.predicted]}
            </span>
          </button>
        );
      })}
    </div>
  );
}

function ResultCard({ result }: { result: ClassifyResult }) {
  const right = result.label == null ? null : result.label === result.predicted;
  return (
    <div className="result-card">
      <Pixels data={result.image} shape={result.shape} size={84} />
      <div className="result-body">
        <div>
          {result.index == null ? "Your drawing" : `Validation picture #${result.index}`}
          {result.label_name != null && (
            <span className="muted"> · true class {result.label_name}</span>
          )}
        </div>
        <div className="result-verdict">
          Predicted <b>{result.predicted_name}</b> ({pct(result.probs[result.predicted])})
          {right != null && <span className={right ? "ok-text" : "bad-text"}>{right ? " ✓ right" : " ✗ wrong"}</span>}
        </div>
        <ProbBars probs={result.probs} classes={result.classes} predicted={result.predicted} label={result.label} />
      </div>
    </div>
  );
}

function ProbBars({
  probs,
  classes,
  predicted,
  label,
}: {
  probs: number[];
  classes: string[];
  predicted: number;
  label: number | null;
}) {
  return (
    <div className="prob-bars" role="list">
      {probs.map((p, i) => (
        <div key={i} className="prob-row" role="listitem" title={`${classes[i]}: ${(p * 100).toFixed(2)}%`}>
          <span className="prob-name">
            {classes[i]}
            {i === label ? " ✓" : ""}
          </span>
          <span className="prob-track">
            <span className={`prob-fill ${i === predicted ? "top" : ""}`} style={{ width: `${Math.max(p * 100, 0.5)}%` }} />
          </span>
          <span className="prob-val">{pct(p)}</span>
        </div>
      ))}
    </div>
  );
}

/** A drawing pad: white ink on black, cropped to the ink and centered like the dataset's pictures. */
function DrawPad({ shape, dataset, active }: { shape: number[]; dataset: string; active: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const drawing = useRef(false);
  const last = useRef<[number, number] | null>(null);
  const [inked, setInked] = useState(false);
  const SIZE = 168;

  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, SIZE, SIZE);
  }, []);

  const point = (e: React.PointerEvent): [number, number] => {
    const r = ref.current!.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * SIZE, ((e.clientY - r.top) / r.height) * SIZE];
  };
  const stroke = (to: [number, number]) => {
    const ctx = ref.current!.getContext("2d")!;
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 13;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    const from = last.current ?? to;
    ctx.moveTo(from[0], from[1]);
    ctx.lineTo(to[0], to[1]);
    ctx.stroke();
    last.current = to;
  };

  const send = useCallback(() => {
    const cv = ref.current!;
    const ctx = cv.getContext("2d")!;
    const src = ctx.getImageData(0, 0, SIZE, SIZE).data;
    let [x0, y0, x1, y1] = [SIZE, SIZE, -1, -1];
    for (let y = 0; y < SIZE; y++)
      for (let x = 0; x < SIZE; x++)
        if (src[(y * SIZE + x) * 4] > 20) [x0, y0, x1, y1] = [Math.min(x0, x), Math.min(y0, y), Math.max(x1, x), Math.max(y1, y)];
    if (x1 < 0) return;
    const [, h, w] = shape;
    const out = document.createElement("canvas");
    out.width = w;
    out.height = h;
    const o = out.getContext("2d")!;
    o.fillStyle = "#000";
    o.fillRect(0, 0, w, h);
    // the ink's box, scaled to about two thirds of the picture and centered
    const bw = x1 - x0 + 1;
    const bh = y1 - y0 + 1;
    const scale = (0.68 * Math.min(w, h)) / Math.max(bw, bh);
    o.imageSmoothingEnabled = true;
    o.imageSmoothingQuality = "high";
    o.drawImage(cv, x0, y0, bw, bh, (w - bw * scale) / 2, (h - bh * scale) / 2, bw * scale, bh * scale);
    const px = o.getImageData(0, 0, w, h).data;
    const rows: number[][] = [];
    for (let y = 0; y < h; y++) {
      const row: number[] = [];
      for (let x = 0; x < w; x++) row.push(Math.round((px[(y * w + x) * 4] / 255) * 1000) / 1000);
      rows.push(row);
    }
    setProbe({ dataset, pixels: rows, drawn: true });
  }, [shape, dataset]);

  const clear = () => {
    const ctx = ref.current!.getContext("2d")!;
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, SIZE, SIZE);
    setInked(false);
    if (active) setProbe(null);
  };

  return (
    <div className="drawpad">
      <canvas
        ref={ref}
        width={SIZE}
        height={SIZE}
        aria-label="Drawing pad: draw a picture for the model to classify"
        onPointerDown={(e) => {
          drawing.current = true;
          last.current = null;
          (e.target as HTMLCanvasElement).setPointerCapture(e.pointerId);
          stroke(point(e));
          setInked(true);
        }}
        onPointerMove={(e) => drawing.current && stroke(point(e))}
        onPointerUp={() => {
          drawing.current = false;
          last.current = null;
          send();
        }}
      />
      <div className="drawpad-side">
        <b>Draw one</b>
        <span className="muted small">
          {inked ? "The model reads it at " : "Draw with the mouse; the model reads it at "}
          {shape[2]}×{shape[1]}, like its pictures.
        </span>
        <button className="btn" onClick={clear} disabled={!inked}>
          Clear
        </button>
      </div>
    </div>
  );
}

/** Rows: the true class; columns: what the model said. The diagonal is right. */
function Confusion({ ev }: { ev: EvalResult }) {
  const [wrap, width] = useWidth<HTMLDivElement>(300);
  const [tip, setTip] = useState<{ r: number; c: number } | null>(null);
  const k = ev.confusion.length;
  const cols = ev.confusion[0]?.length ?? k;
  const label = 54;
  const cell = Math.max(14, Math.min(30, Math.floor((width - label - 4) / cols)));
  const rowTotals = ev.confusion.map((row) => row.reduce((a, b) => a + b, 0));
  const maxOff = Math.max(1, ...ev.confusion.flatMap((row, r) => row.filter((_, c) => c !== r)));
  return (
    <figure className="confusion" ref={wrap}>
      <figcaption>
        <span className="chart-title">Which classes get mixed up</span>
        <span className="muted small">{ev.summary.split("; ")[1] ?? "no mix-ups"}</span>
      </figcaption>
      <div className="cm-axis-top" style={{ marginLeft: label }}>
        predicted →
      </div>
      <div className="cm-grid" style={{ gridTemplateColumns: `${label}px repeat(${cols}, ${cell}px)` }}>
        <span />
        {Array.from({ length: cols }, (_, c) => (
          <span key={c} className="cm-col" title={ev.classes[c]}>
            {ev.classes[c].slice(0, cell < 22 ? 2 : 4)}
          </span>
        ))}
        {ev.confusion.map((row, r) => (
          <FragmentRow key={r}>
            <span className="cm-row" title={`${ev.classes[r]}: ${ev.per_class[r] != null ? pct(ev.per_class[r]!) : "–"} right`}>
              {ev.classes[r]}
            </span>
            {row.map((v, c) => {
              const diag = r === c;
              const share = diag ? v / Math.max(1, rowTotals[r]) : v / maxOff;
              const bg = v === 0 ? "#fff" : diag ? rampColor(0.15 + 0.5 * share) : divergingColor(0.25 + 0.75 * share);
              const dark = !diag && share > 0.55;
              return (
                <span
                  key={c}
                  className={`cm-cell ${diag ? "diag" : ""} ${dark ? "dark" : ""}`}
                  style={{ background: bg, height: cell }}
                  onPointerEnter={() => setTip({ r, c })}
                  onPointerLeave={() => setTip(null)}
                >
                  {v > 0 && cell >= 20 ? v : ""}
                </span>
              );
            })}
          </FragmentRow>
        ))}
      </div>
      <div className="cm-tip">
        {tip
          ? `${ev.classes[tip.r]} → predicted ${ev.classes[tip.c]}: ${ev.confusion[tip.r][tip.c]} of ${rowTotals[tip.r]} (${pct(
              ev.confusion[tip.r][tip.c] / Math.max(1, rowTotals[tip.r]),
            )})${tip.r === tip.c ? ", right" : ""}`
          : "Rows: the true class. Blue diagonal: right answers. Orange: mistakes, darker for more."}
      </div>
    </figure>
  );
}

function FragmentRow({ children }: { children: React.ReactNode }) {
  return <>{children}</>;
}

// ---------------------------------------------------------------------------
// accuracy over training

export function AccuracyChart({ points }: { points: TrainPoint[] }) {
  const [wrap, width] = useWidth<HTMLDivElement>(290);
  const [hover, setHover] = useState<number | null>(null);
  const val = points.filter((p) => p.val_acc != null);
  const train = useMemo(() => {
    // the batch accuracy jumps around: a running average reads better
    let avg: number | null = null;
    return points
      .filter((p) => p.acc != null)
      .map((p) => {
        avg = avg == null ? p.acc! : avg * 0.9 + p.acc! * 0.1;
        return { step: p.step, v: avg };
      });
  }, [points]);
  if (val.length === 0 && train.length < 2) return null;
  const H = 130;
  const pad = { l: 34, r: 8, t: 8, b: 20 };
  const x0 = points[0].step;
  const x1 = Math.max(points[points.length - 1].step, x0 + 1);
  const X = (s: number) => pad.l + ((s - x0) / (x1 - x0)) * (width - pad.l - pad.r);
  const Y = (v: number) => pad.t + (1 - v) * (H - pad.t - pad.b);
  const thin = train.length > 400 ? train.filter((_, i) => i % Math.ceil(train.length / 400) === 0) : train;
  const path = (ps: { step: number; v: number }[]) =>
    ps.map((p, i) => `${i ? "L" : "M"}${X(p.step).toFixed(1)},${Y(p.v).toFixed(1)}`).join("");
  const lastVal = val[val.length - 1];
  const at = hover == null ? null : [...val].reverse().find((p) => p.step <= hover) ?? val[0];
  const trainAt = hover == null ? null : train.reduce((b, p) => (Math.abs(p.step - hover) < Math.abs(b.step - hover) ? p : b), train[0]);
  return (
    <figure className="loss-chart" ref={wrap}>
      <figcaption>
        <span className="chart-title">Accuracy</span>
        <span className="legend">
          {train.length > 1 && (
            <span>
              <i className="key k1" /> training (average) <b>{acc(train[train.length - 1].v)}</b>
            </span>
          )}
          {lastVal && (
            <span>
              <i className="key k2" /> validation <b>{acc(lastVal.val_acc!)}</b>
            </span>
          )}
        </span>
      </figcaption>
      <svg
        width={width}
        height={H}
        role="img"
        aria-label={`Validation accuracy ${lastVal ? acc(lastVal.val_acc!) : ""} at step ${lastVal?.step ?? ""}`}
        onPointerMove={(e) => {
          const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
          setHover(x0 + ((e.clientX - r.left - pad.l) / (width - pad.l - pad.r)) * (x1 - x0));
        }}
        onPointerLeave={() => setHover(null)}
      >
        {[0, 0.5, 1].map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={width - pad.r} y1={Y(t)} y2={Y(t)} className="grid" />
            <text x={pad.l - 5} y={Y(t) + 3} className="axis" textAnchor="end">
              {t * 100}%
            </text>
          </g>
        ))}
        <text x={pad.l} y={H - 5} className="axis">
          {fullCount(x0)}
        </text>
        <text x={width - pad.r} y={H - 5} className="axis" textAnchor="end">
          step {fullCount(points[points.length - 1].step)}
        </text>
        {thin.length > 1 && <path d={path(thin)} className="series s1" />}
        {val.length > 1 && <path d={path(val.map((p) => ({ step: p.step, v: p.val_acc! })))} className="series s2" />}
        {val.map((p) => (
          <circle key={p.step} cx={X(p.step)} cy={Y(p.val_acc!)} r={4} className="dot s2" />
        ))}
        {hover != null && (
          <line x1={X(Math.max(x0, Math.min(x1, hover)))} x2={X(Math.max(x0, Math.min(x1, hover)))} y1={pad.t} y2={H - pad.b} className="crosshair" />
        )}
      </svg>
      {hover != null && (at || trainAt) && (
        <div className="chart-tip" style={{ left: Math.min(width - 170, Math.max(0, X(hover) - 80)) }}>
          {trainAt && (
            <div>
              <i className="key k1" /> <b>{acc(trainAt.v)}</b> training · step {fullCount(trainAt.step)}
            </div>
          )}
          {at && (
            <div>
              <i className="key k2" /> <b>{acc(at.val_acc!)}</b> validation · step {fullCount(at.step)}
            </div>
          )}
        </div>
      )}
    </figure>
  );
}

// ---------------------------------------------------------------------------
// what a layer sees: its feature maps for the current picture

export function FeatureMapsPreview({
  docId,
  block,
  node,
  stack,
  version,
}: {
  docId: string;
  block: string | null;
  node: string;
  stack: StackInfo;
  version: string;
}) {
  const probe = useProbe();
  const dataset = probe?.dataset ?? imageDatasetOf(stack);
  const [data, setData] = useState<FeatureResult | null>(null);
  const [error, setError] = useState("");
  const [call, setCall] = useState(0);
  const [big, setBig] = useState<number | null>(null);
  const [wrap, width] = useWidth<HTMLDivElement>(300);
  const key = probeKey(probe);
  useEffect(() => {
    let live = true;
    api<FeatureResult>(`/api/graphs/${docId}/features`, { node, block, ...probeBody(probe, dataset) })
      .then((r) => {
        if (!live) return;
        setData(r);
        setError("");
        setCall((c) => Math.min(c, r.calls.length - 1));
      })
      .catch((e) => live && (setData(null), setError((e as Error).message)));
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [docId, block, node, key, dataset, version]);

  if (error || !data)
    return (
      <section className="fm-box" ref={wrap}>
        {error ? <div className="callout info small">{error}</div> : <span className="muted small">Running a picture through the model…</span>}
      </section>
    );
  const c = data.calls[Math.min(call, data.calls.length - 1)];
  const n = c.kind === "maps" ? c.shown! : 0;
  const per = n <= 4 ? 4 : n <= 16 ? 8 : 8;
  const tile = Math.max(18, Math.floor((width - (per - 1) * 3) / per));
  return (
    <section className="fm-box" ref={wrap}>
      <div className="fm-head">
        <Pixels data={data.image} shape={data.shape} size={40} />
        <div className="small">
          <div>
            {data.index == null ? "Your drawing" : `${data.dataset} #${data.index}`}
            {data.label_name != null && <span className="muted"> · true {data.label_name}</span>}
          </div>
          <div>
            predicted <b>{data.predicted_name}</b> ({pct(data.prob)}){!data.trained && <span className="muted"> · untrained</span>}
          </div>
        </div>
      </div>
      {data.calls.length > 1 && (
        <Chips n={data.calls.length} value={call} onChange={setCall} prefix="Call" titles={data.calls.map((k) => k.label)} />
      )}
      {c.kind === "maps" ? (
        <>
          <div className="fm-title">
            {c.channels} feature maps, {c.h}×{c.w}
            {c.shown! < c.channels! ? ` (first ${c.shown})` : ""}
            {data.calls.length > 1 ? ` · ${c.label}` : ""}
          </div>
          <div className="fm-grid" style={{ gridTemplateColumns: `repeat(${per}, ${tile}px)` }}>
            {c.maps!.map((m, i) => (
              <Pixels
                key={i}
                data={m}
                shape={[1, c.h!, c.w!]}
                size={tile}
                className={big === i ? "on" : ""}
                title={`channel ${i}: ${num((c.min as number[])[i])} to ${num((c.max as number[])[i])}, mean ${num(c.mean![i])}`}
                onClick={() => setBig(big === i ? null : i)}
              />
            ))}
          </div>
          {big != null && big < c.maps!.length && (
            <div className="fm-big">
              <Pixels data={c.maps![big]} shape={[1, c.h!, c.w!]} size={112} />
              <div className="small">
                <b>channel {big}</b>
                <div className="muted">
                  values {num((c.min as number[])[big])} to {num((c.max as number[])[big])}, mean {num(c.mean![big])}
                </div>
              </div>
            </div>
          )}
          <p className="info-note">
            Each map is one channel, scaled to its own range: brighter means a larger value. Click one to enlarge it.
            {c.dead ? ` ${c.dead} of ${c.channels} channels are all zero for this picture.` : ""} Pick another picture
            or draw one in the Predict tab.
          </p>
        </>
      ) : (
        <VectorStrip values={c.values!} total={c.features!} scores={node === stack.image?.output && !block ? classesOf(stack, data) : null} />
      )}
      {data.filters && <Filters f={data.filters} width={width} />}
      {data.note && <p className="info-note">{sentence(data.note)}</p>}
    </section>
  );
}

function classesOf(stack: StackInfo, data: FeatureResult): string[] {
  const names = stack.image_datasets?.find((d) => d.name === data.dataset)?.classes ?? [];
  return Array.from({ length: stack.image?.classes ?? names.length }, (_, i) => names[i] ?? `output ${i}`);
}

const num = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toFixed(3));

function VectorStrip({ values, total, scores }: { values: number[]; total: number; scores: string[] | null }) {
  const m = Math.max(1e-9, ...values.map(Math.abs));
  const top = values.indexOf(Math.max(...values));
  return (
    <>
      <div className="fm-title">
        {fullCount(total)} values{values.length < total ? ` (first ${values.length})` : ""}
        {scores ? `: one score per class, the largest for ${scores[top]}` : ""}
      </div>
      <div className="vec-strip">
        {values.map((v, i) => (
          <span key={i} style={{ background: divergingColor(v / m) }} title={`${scores ? scores[i] : `#${i}`}: ${num(v)}`} />
        ))}
      </div>
      <div className="fm-legend small muted">
        <span>
          <i style={{ background: divergingColor(-1) }} /> −{num(m)}
        </span>
        <span>
          <i style={{ background: divergingColor(0) }} /> 0
        </span>
        <span>
          <i style={{ background: divergingColor(1) }} /> +{num(m)}
        </span>
      </div>
    </>
  );
}

function Filters({ f, width }: { f: NonNullable<FeatureResult["filters"]>; width: number }) {
  const per = Math.min(16, Math.max(4, f.items.length <= 8 ? f.items.length : 8));
  const tile = Math.max(16, Math.min(40, Math.floor((width - (per - 1) * 3) / per)));
  return (
    <>
      <div className="fm-title">
        Learned filters: {f.items.length} of {f.k[0]}×{f.k[1]}
        {f.in === 3 ? " over red, green and blue" : ""}
      </div>
      <div className="fm-grid" style={{ gridTemplateColumns: `repeat(${per}, ${tile}px)` }}>
        {f.items.map((it, i) => (
          <Pixels key={i} data={it} shape={[f.in, f.k[0], f.k[1]]} size={tile} map="diverging" title={`filter ${i}`} />
        ))}
      </div>
      <p className="info-note">
        {f.in === 1 ? (
          <>
            Each filter slides over the picture: <span className="swatch neg" /> negative weights,{" "}
            <span className="swatch zero" /> zero, <span className="swatch pos" /> positive (up to ±{num(f.scale)}).
            Its feature map lights up where the picture looks like the filter.
          </>
        ) : (
          <>Each filter as a tiny color picture (gray is zero): its map lights up where the picture has that pattern.</>
        )}
      </p>
    </>
  );
}

// ---------------------------------------------------------------------------
// the stage cards' info: what happens before the input and after the scores

export function useImageSamples(name: string, enabled: boolean): ImageSamples | null {
  const [samples, setSamples] = useState<ImageSamples | null>(null);
  useEffect(() => {
    if (!enabled) return;
    let live = true;
    api<ImageSamples>(`/api/images/${name}/samples`)
      .then((r) => live && setSamples(r))
      .catch(() => live && setSamples(null));
    return () => {
      live = false;
    };
  }, [name, enabled]);
  return samples;
}

