import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { fullCount, humanCount, tokenText } from "../format";
import type {
  DatasetInfo,
  Doc,
  GenResult,
  GenToken,
  RunInfo,
  StackInfo,
  Token,
  TokenizeResult,
  TrainPoint,
  WeightsInfo,
} from "../types";
import type { Stage } from "./StageNode";
import { FlowButton } from "./Flow";
import { Modal } from "./Panels";
import { changedPasses, LoopPasses, type Passes } from "./LoopPasses";
import { AccuracyChart, DataPanel, ImageDatasetSelect, PredictPanel } from "./Vision";

/** Saved weights that this model will actually start from. */
export function usableWeights(w: WeightsInfo | null | undefined): w is WeightsInfo {
  return !!w && w.matches_tokenizer !== false && !w.unusable;
}
const sentence = (s: string) => `${s[0].toUpperCase()}${s.slice(1)}.`;

const ACTIVE = new Set(["starting", "preparing", "running"]);
export const runActive = (r: RunInfo | null | undefined) => Boolean(r && ACTIVE.has(r.status));

const KIND_DOCS: Record<string, string> = {
  byte: "Each UTF-8 byte is a token: 256 tokens, nothing to learn. Any text works.",
  char: "Each distinct character of the training text is a token. Tiny vocabulary; unseen characters can't be encoded.",
  bpe: "Byte-pair encoding: starts from the 256 bytes and learns to merge the most frequent neighbouring pairs into new tokens, as GPT and Llama do.",
  huggingface: "A pretrained model's own tokenizer, read from its tokenizer.json on the Hub.",
};

/** Inspector content for the language-model stack: one tab per stage. */
export function StackPanel(props: {
  doc: Doc;
  stack: StackInfo;
  run: RunInfo | null;
  tab: Stage;
  onTab: (t: Stage) => void;
  onStack: (s: StackInfo) => void;
  onDoc: (d: Doc) => void;
  onRun: (r: RunInfo | null) => void;
  onError: (m: string) => void;
  onInfo: (m: string) => void;
}) {
  const { tab, onTab, stack } = props;
  const tabs: [Stage, string][] = stack.image
    ? [
        ["data", "Data"],
        ["train", "Train"],
        ["predict", "Predict"],
      ]
    : [
        ["tokenizer", "Tokenizer"],
        ["train", "Train"],
        ["generate", "Generate"],
      ];
  return (
    <div className="stack-panel">
      <div className="tabs" role="tablist">
        {tabs.map(([t, label]) => (
          <button key={t} role="tab" aria-selected={tab === t} className={tab === t ? "on" : ""} onClick={() => onTab(t)}>
            {label}
          </button>
        ))}
      </div>
      {stack.warning && <div className="callout warn">{stack.warning}</div>}
      {tab === "tokenizer" && <TokenizerPanel {...props} />}
      {tab === "train" && <TrainPanel {...props} />}
      {tab === "generate" && <GeneratePanel {...props} />}
      {tab === "data" && <DataPanel stack={stack} onError={props.onError} />}
      {tab === "predict" && <PredictPanel doc={props.doc} stack={stack} onError={props.onError} />}
    </div>
  );
}

/** A short "this is a language model" card for the graph inspector. */
export function StackSummary({ stack, run, onOpen }: { stack: StackInfo; run: RunInfo | null; onOpen: (s: Stage) => void }) {
  if (stack.image) return <ImageSummary stack={stack} run={run} onOpen={onOpen} />;
  if (!stack.lm) return null;
  const w = stack.weights;
  const t = stack.tokenizer;
  return (
    <section className="stack-summary">
      <h3>Language model</h3>
      <p className="muted small">
        Text → tokenizer → this graph → logits over {fullCount(stack.lm.vocab)} tokens → softmax → next token.
      </p>
      {stack.warning && <div className="callout warn">{stack.warning}</div>}
      <div className="stack-links">
        <button onClick={() => onOpen("tokenizer")}>
          <b>Tokenizer</b>
          <span>{t?.describe ?? `${t?.kind} (not learned yet)`}</span>
        </button>
        <button onClick={() => onOpen("train")}>
          <b>Train</b>
          <span>
            {runActive(run) && run!.doc === stack.doc
              ? `step ${run!.step}/${run!.steps}`
              : usableWeights(w)
                ? `${fullCount(w.steps)} steps on ${w.dataset}`
                : "untrained"}
          </span>
        </button>
        <button onClick={() => onOpen("generate")}>
          <b>Generate</b>
          <span>sample text, see the softmax</span>
        </button>
        <FlowButton stack={stack}>
          <b>Flow · KV cache</b>
          <span>what a prediction depends on</span>
        </FlowButton>
      </div>
    </section>
  );
}

function ImageSummary({ stack, run, onOpen }: { stack: StackInfo; run: RunInfo | null; onOpen: (s: Stage) => void }) {
  const w = stack.weights;
  const img = stack.image!;
  return (
    <section className="stack-summary">
      <h3>Image classifier</h3>
      <p className="muted small">
        Pictures [B, {img.shape.join(", ")}] → this graph → {fullCount(img.classes)} class scores → softmax → the
        likeliest class.
      </p>
      {stack.warning && <div className="callout warn">{stack.warning}</div>}
      <div className="stack-links">
        <button onClick={() => onOpen("data")}>
          <b>Data</b>
          <span>{String(stack.weights?.dataset ?? stack.training?.dataset ?? "")} · see the pictures</span>
        </button>
        <button onClick={() => onOpen("train")}>
          <b>Train</b>
          <span>
            {runActive(run) && run!.doc === stack.doc
              ? `step ${run!.step}/${run!.steps}`
              : usableWeights(w)
                ? `${fullCount(w.steps)} steps on ${w.dataset}${w.val_acc != null ? ` · ${(w.val_acc * 100).toFixed(1)}%` : ""}`
                : "untrained"}
          </span>
        </button>
        <button onClick={() => onOpen("predict")}>
          <b>Predict</b>
          <span>mistakes, mix-ups, draw your own</span>
        </button>
      </div>
    </section>
  );
}

// ---------------------------------------------------------------------------
// tokenizer

function TokenizerPanel({ doc, stack, onStack, onDoc, onError, onInfo }: Parameters<typeof StackPanel>[0]) {
  const t = stack.tokenizer!;
  const lm = stack.lm!;
  const templated = Boolean(doc.graph?.meta?.template);
  const [kind, setKind] = useState(t.kind);
  const [dataset, setDataset] = useState(t.dataset ?? (stack.training?.dataset as string) ?? "sentences");
  const [vocab, setVocab] = useState(String(t.kind === "bpe" && t.vocab_size ? t.vocab_size : Math.max(lm.vocab, 512)));
  const [repo, setRepo] = useState(t.repo ?? doc.graph?.meta?.source?.repo ?? "");
  const [fitModel, setFitModel] = useState(templated);
  const [busy, setBusy] = useState(false);
  const [sample, setSample] = useState("");
  const [view, setView] = useState<TokenizeResult | null>(null);
  const [viewError, setViewError] = useState("");

  const ds = stack.datasets.find((d) => d.name === dataset);
  useEffect(() => {
    if (!sample) setSample(ds?.preview.split("\n").slice(0, 2).join("\n") ?? "Hello world");
  }, [ds, sample]);

  useEffect(() => {
    if (!t.fitted || !sample) {
      setView(null);
      return;
    }
    const timer = setTimeout(() => {
      api<TokenizeResult>(`/api/graphs/${doc.id}/tokenize`, { text: sample })
        .then((r) => (setView(r), setViewError("")))
        .catch((e) => (setView(null), setViewError((e as Error).message)));
    }, 200);
    return () => clearTimeout(timer);
  }, [sample, doc.id, t.fitted, t.describe]);

  const apply = async () => {
    setBusy(true);
    try {
      const body: Record<string, unknown> = { kind, fit_model: fitModel };
      if (kind === "char" || kind === "bpe") body.dataset = dataset;
      if (kind === "bpe") body.vocab_size = Number(vocab);
      if (kind === "huggingface") body.repo = repo.trim();
      const r = await api<{ stack: StackInfo; doc: Doc }>(`/api/graphs/${doc.id}/tokenizer`, body);
      onStack(r.stack);
      onDoc(r.doc);
      onInfo(`Tokenizer: ${r.stack.tokenizer?.describe ?? kind}`);
    } catch (e) {
      onError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack-body">
      <p className="lead">How text becomes the token ids the model reads, and how ids become text again.</p>
      <div className="current">
        <span className="muted">Now</span>
        <b>{t.describe ?? `${t.kind}: learns its vocabulary when training starts`}</b>
        {t.dataset && <span className="muted"> · learned from {t.dataset}</span>}
        {t.fits === false && <div className="callout error">Too many tokens for this model ({fullCount(lm.vocab)}).</div>}
        {t.error && <div className="callout error">{t.error}</div>}
      </div>

      <div className="kind-list" role="radiogroup" aria-label="Tokenizer kind">
        {stack.kinds.map((k) => (
          <label key={k} className={`kind ${kind === k ? "on" : ""}`}>
            <input type="radio" name="tok-kind" checked={kind === k} onChange={() => setKind(k)} />
            <span>
              <b>{k === "bpe" ? "BPE" : k === "huggingface" ? "Hugging Face" : k}</b>
              <small>{KIND_DOCS[k]}</small>
            </span>
          </label>
        ))}
      </div>

      {(kind === "char" || kind === "bpe") && (
        <label className="field">
          <span className="field-name">learn from</span>
          <DatasetSelect datasets={stack.datasets} value={dataset} onChange={setDataset} />
        </label>
      )}
      {kind === "bpe" && (
        <label className="field">
          <span className="field-name">vocab size</span>
          <input type="number" min={256} step={64} value={vocab} onChange={(e) => setVocab(e.target.value)} />
          <span className="field-doc">256 byte tokens + {Math.max(0, Number(vocab) - 256)} merges to learn</span>
        </label>
      )}
      {kind === "huggingface" && (
        <label className="field">
          <span className="field-name">model</span>
          <input value={repo} placeholder="HuggingFaceTB/SmolLM2-135M" onChange={(e) => setRepo(e.target.value)} />
        </label>
      )}
      {templated && (
        <label className="check">
          <input type="checkbox" checked={fitModel} onChange={(e) => setFitModel(e.target.checked)} />
          Resize the model's vocabulary to match (now {fullCount(lm.vocab)})
        </label>
      )}
      <button className="btn primary wide" disabled={busy} onClick={apply}>
        {busy ? "Working…" : kind === "char" || kind === "bpe" ? "Learn vocabulary" : "Use this tokenizer"}
      </button>

      <h4>Try it</h4>
      <textarea className="try" rows={3} value={sample} onChange={(e) => setSample(e.target.value)} />
      {!t.fitted && <p className="muted small">The tokenizer learns its vocabulary first; then you can try it here.</p>}
      {viewError && <div className="callout error">{viewError}</div>}
      {view && (
        <>
          <p className="muted small">
            {fullCount(view.chars)} characters → <b>{fullCount(view.count)} tokens</b>
            {view.count > 0 && ` (${(view.chars / view.count).toFixed(1)} characters per token)`}
          </p>
          <TokenChips tokens={view.tokens} showIds />
        </>
      )}
    </div>
  );
}

export function TokenChips({
  tokens,
  showIds,
  dim,
}: {
  tokens: Token[];
  showIds?: boolean;
  dim?: boolean;
}) {
  return (
    <div className={`chips ${dim ? "dim" : ""}`}>
      {tokens.map((t, i) => (
        <span key={i} className={`chip c${i % 4}`} title={`token ${t.id}: ${JSON.stringify(t.text)}`}>
          <span className="chip-text">{tokenText(t.text)}</span>
          {showIds && <span className="chip-id">{t.id}</span>}
        </span>
      ))}
    </div>
  );
}

function DatasetSelect({
  datasets,
  value,
  onChange,
}: {
  datasets: DatasetInfo[];
  value: string;
  onChange: (v: string) => void;
}) {
  return (
    <select value={value} onChange={(e) => onChange(e.target.value)}>
      {datasets.map((d) => (
        <option key={d.name} value={d.name}>
          {d.name} · {humanCount(d.chars)} chars{d.builtin ? "" : " · yours"}
        </option>
      ))}
    </select>
  );
}

// ---------------------------------------------------------------------------
// training

const MAIN_SETTINGS = ["steps", "batch_size", "block_size", "lr"] as const;
const MORE_SETTINGS = ["warmup", "weight_decay", "grad_clip", "eval_every", "seed"] as const;
const LABELS: Record<string, string> = {
  steps: "steps",
  batch_size: "batch size",
  block_size: "context",
  lr: "learning rate",
  warmup: "warmup",
  weight_decay: "weight decay",
  grad_clip: "grad clip",
  eval_every: "eval every",
  seed: "seed",
};

function TrainPanel({ doc, stack, run, onStack, onRun, onError }: Parameters<typeof StackPanel>[0]) {
  const saved = stack.training ?? stack.defaults;
  const [settings, setSettings] = useState<Record<string, string>>(() =>
    Object.fromEntries(Object.entries(saved).map(([k, v]) => [k, String(v)])),
  );
  const [more, setMore] = useState(false);
  const [adding, setAdding] = useState(false);
  const [datasets, setDatasets] = useState(stack.datasets);
  useEffect(() => setDatasets(stack.datasets), [stack.datasets]);
  const mine = run && run.doc === doc.id ? run : null;
  const active = runActive(mine);
  const w = stack.weights;
  const ds = datasets.find((d) => d.name === settings.dataset);
  const image = Boolean(stack.image);
  const ids = stack.image_datasets?.find((d) => d.name === settings.dataset);

  const send = async (fresh: boolean) => {
    const body: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(settings)) {
      if (k === "dataset" || k === "device") body[k] = v;
      else if (v.trim() !== "") body[k] = Number(v);
    }
    try {
      onStack(await api<StackInfo>(`/api/graphs/${doc.id}/train`, { settings: body, fresh }));
      const r = await api<{ run: RunInfo | null }>("/api/training");
      onRun(r.run);
    } catch (e) {
      onError((e as Error).message);
    }
  };
  const stop = async () => {
    try {
      onStack(await api<StackInfo>(`/api/graphs/${doc.id}/train`, { action: "stop" }));
    } catch (e) {
      onError((e as Error).message);
    }
  };

  const points = useMemo(() => {
    if (mine?.history?.length) {
      const first = mine.history[0].step;
      const before = (w?.history ?? []).filter((p) => p.step < first);
      return [...before, ...mine.history];
    }
    return w?.history ?? [];
  }, [mine, w]);

  const has = (k: string) => k in stack.defaults;
  const input = (k: string) => (
    <label key={k} className="field">
      <span className="field-name">{LABELS[k] ?? k}</span>
      <input
        value={settings[k] ?? ""}
        inputMode="decimal"
        disabled={active}
        onChange={(e) => setSettings({ ...settings, [k]: e.target.value })}
      />
      {stack.docs[k] && <span className="field-doc">{stack.docs[k]}</span>}
    </label>
  );

  return (
    <div className="stack-body">
      {image ? (
        <p className="lead">
          The model sees a batch of pictures and scores every class. The loss is the cross-entropy between those scores
          and the true labels; AdamW nudges every weight to lower it.
        </p>
      ) : (
        <p className="lead">
          The model reads text and learns to predict each next token. The loss is the cross-entropy of those
          predictions; AdamW nudges every weight to lower it.
        </p>
      )}
      {stack.busy && <div className="callout info">Training is running on {stack.busy}; one run at a time.</div>}

      {image ? (
        <label className="field">
          <span className="field-name">dataset</span>
          <ImageDatasetSelect
            datasets={stack.image_datasets ?? []}
            value={settings.dataset}
            disabled={active}
            onChange={(v) => setSettings({ ...settings, dataset: v })}
          />
          {ids && (
            <span className="field-doc">
              {ids.description}
              {!ids.available && ` Downloads ${Math.round(ids.download / 1e6)} MB when training starts.`}
            </span>
          )}
          {ids?.note && <span className="field-doc">{ids.note[0].toUpperCase() + ids.note.slice(1)}.</span>}
        </label>
      ) : (
        <>
          <label className="field">
            <span className="field-name">dataset</span>
            <DatasetSelect
              datasets={datasets}
              value={settings.dataset}
              onChange={(v) => setSettings({ ...settings, dataset: v })}
            />
            {ds && <span className="field-doc">{ds.description}</span>}
          </label>
          <button className="btn link-btn" onClick={() => setAdding(true)}>
            + Add your own text
          </button>
          {ds && <pre className="preview">{ds.preview.slice(0, 160)}</pre>}
        </>
      )}

      {MAIN_SETTINGS.filter(has).map(input)}
      <button className="btn link-btn" onClick={() => setMore(!more)} aria-expanded={more}>
        {more ? "▾" : "▸"} More settings
      </button>
      {more && (
        <>
          {MORE_SETTINGS.filter(has).map(input)}
          <label className="field">
            <span className="field-name">device</span>
            <select
              value={settings.device}
              disabled={active}
              onChange={(e) => setSettings({ ...settings, device: e.target.value })}
            >
              {["auto", "cpu", "cuda", "mps"].map((d) => (
                <option key={d}>{d}</option>
              ))}
            </select>
          </label>
        </>
      )}

      <div className="train-actions">
        {active ? (
          <button className="btn danger" onClick={stop}>
            ■ Stop
          </button>
        ) : (
          <>
            <button className="btn primary" disabled={Boolean(stack.busy)} onClick={() => send(false)}>
              ▶ {usableWeights(w) ? "Continue training" : "Train"}
            </button>
            {w && (
              <button className="btn" disabled={Boolean(stack.busy)} title="Move the saved weights to the trash and start from random ones" onClick={() => send(true)}>
                Start over
              </button>
            )}
          </>
        )}
      </div>

      {mine && <RunStatus run={mine} />}
      {points.length > 1 && <LossChart points={points} image={image} />}
      {image && points.length > 1 && <AccuracyChart points={points} />}
      {mine?.sample && (
        <div className="sample">
          <div className="muted small">Sample at step {fullCount(mine.sample.step)}</div>
          <pre>
            <span className="prompt-text">{mine.sample.prompt}</span>
            {mine.sample.text}
          </pre>
        </div>
      )}
      <div className="weights-note">
        {w ? (
          <>
            Saved weights: <b>{fullCount(w.steps)} steps</b> on {w.dataset}
            {w.val_acc != null ? (
              <>, {(w.val_acc * 100).toFixed(1)}% of validation pictures right</>
            ) : (
              w.val_loss != null && <>, validation loss {w.val_loss.toFixed(3)}</>
            )}
            .
            {w.unusable && <div className="callout info">{sentence(w.unusable)}</div>}
            {!w.unusable && w.matches_tokenizer === false && (
              <div className="callout info">The tokenizer changed. Training starts from random weights.</div>
            )}
            {usableWeights(w) && w.matches_graph === false && (
              <div className="callout info">The graph changed since: layers that changed start from random weights.</div>
            )}
          </>
        ) : (
          <span className="muted">No trained weights yet: the model starts from random numbers.</span>
        )}
      </div>
      {adding && (
        <AddDatasetModal
          onClose={() => setAdding(false)}
          onAdded={(name, list) => {
            setDatasets(list);
            setSettings({ ...settings, dataset: name });
          }}
          onError={onError}
        />
      )}
    </div>
  );
}

function RunStatus({ run }: { run: RunInfo }) {
  const pct = Math.min(100, (run.step / Math.max(1, run.steps)) * 100);
  const label: Record<string, string> = {
    starting: "Starting",
    preparing: "Preparing",
    running: "Training",
    done: "Done",
    stopped: "Stopped",
    failed: "Failed",
  };
  return (
    <div className={`run-status ${run.status}`}>
      <div className="run-line">
        <b>{label[run.status]}</b>
        <span>
          step {fullCount(run.step)} / {fullCount(run.steps)}
        </span>
        {run.tokens_per_sec > 0 && <span className="muted">{humanCount(run.tokens_per_sec)} tokens/s · {run.device}</span>}
        {run.images_per_sec > 0 && <span className="muted">{humanCount(run.images_per_sec)} images/s · {run.device}</span>}
        {run.accuracy != null && <span>{(run.accuracy * 100).toFixed(1)}% right</span>}
      </div>
      <div className="bar" role="progressbar" aria-valuenow={Math.round(pct)} aria-valuemin={0} aria-valuemax={100}>
        <span style={{ width: `${pct}%` }} />
      </div>
      {run.message && <div className="muted small">{run.message}</div>}
      {run.error && <div className="callout error">{run.error}</div>}
    </div>
  );
}

/** Training and validation loss per step: two lines, a legend with the latest
 * values, and a crosshair that reads out both at any step. */
export function LossChart({ points, image }: { points: TrainPoint[]; image?: boolean }) {
  const wrap = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(290);
  const [hover, setHover] = useState<number | null>(null);
  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(Math.max(200, el.clientWidth)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const H = 150;
  const pad = { l: 34, r: 8, t: 8, b: 20 };
  const val = points.filter((p) => p.val_loss != null);
  const x0 = points[0].step;
  const x1 = Math.max(points[points.length - 1].step, x0 + 1);
  const ymax = niceMax(Math.max(...points.map((p) => p.loss), ...val.map((p) => p.val_loss!)));
  const X = (s: number) => pad.l + ((s - x0) / (x1 - x0)) * (width - pad.l - pad.r);
  const Y = (v: number) => pad.t + (1 - v / ymax) * (H - pad.t - pad.b);
  const thin = points.length > 400 ? points.filter((_, i) => i % Math.ceil(points.length / 400) === 0) : points;
  const line = (ps: TrainPoint[], f: (p: TrainPoint) => number) =>
    ps.map((p, i) => `${i ? "L" : "M"}${X(p.step).toFixed(1)},${Y(f(p)).toFixed(1)}`).join("");
  const ticks = [0, ymax / 2, ymax];
  const last = points[points.length - 1];
  const lastVal = val[val.length - 1];

  const at = hover == null ? null : nearest(points, hover);
  const valAt = at ? [...val].reverse().find((p) => p.step <= at.step) : undefined;

  return (
    <figure className="loss-chart" ref={wrap}>
      <figcaption>
        <span className="chart-title">Loss per step</span>
        <span className="legend">
          <span>
            <i className="key k1" /> training <b>{last.loss.toFixed(3)}</b>
          </span>
          {lastVal && (
            <span>
              <i className="key k2" /> validation <b>{lastVal.val_loss!.toFixed(3)}</b>
            </span>
          )}
        </span>
      </figcaption>
      <svg
        width={width}
        height={H}
        role="img"
        aria-label={`Training loss from ${points[0].loss.toFixed(2)} to ${last.loss.toFixed(2)} over steps ${x0} to ${last.step}`}
        onPointerMove={(e) => {
          const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
          const s = x0 + ((e.clientX - r.left - pad.l) / (width - pad.l - pad.r)) * (x1 - x0);
          setHover(Math.min(x1, Math.max(x0, s)));
        }}
        onPointerLeave={() => setHover(null)}
      >
        {ticks.map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={width - pad.r} y1={Y(t)} y2={Y(t)} className="grid" />
            <text x={pad.l - 5} y={Y(t) + 3} className="axis" textAnchor="end">
              {t.toFixed(t < 1 && t > 0 ? 2 : 1)}
            </text>
          </g>
        ))}
        <text x={pad.l} y={H - 5} className="axis">
          {fullCount(x0)}
        </text>
        <text x={width - pad.r} y={H - 5} className="axis" textAnchor="end">
          step {fullCount(last.step)}
        </text>
        <path d={line(thin, (p) => p.loss)} className="series s1" />
        {val.length > 1 && <path d={line(val, (p) => p.val_loss!)} className="series s2" />}
        {val.map((p) => (
          <circle key={p.step} cx={X(p.step)} cy={Y(p.val_loss!)} r={4} className="dot s2" />
        ))}
        {at && (
          <g>
            <line x1={X(at.step)} x2={X(at.step)} y1={pad.t} y2={H - pad.b} className="crosshair" />
            <circle cx={X(at.step)} cy={Y(at.loss)} r={4} className="dot s1" />
          </g>
        )}
      </svg>
      {at && (
        <div className="chart-tip" style={{ left: Math.min(width - 170, Math.max(0, X(at.step) - 80)) }}>
          <div className="muted">step {fullCount(at.step)}</div>
          <div>
            <i className="key k1" /> <b>{at.loss.toFixed(3)}</b> training
          </div>
          {valAt && (
            <div>
              <i className="key k2" /> <b>{valAt.val_loss!.toFixed(3)}</b> validation
              {valAt.step !== at.step && <span className="muted"> · step {fullCount(valAt.step)}</span>}
            </div>
          )}
        </div>
      )}
      <p className="muted small chart-note">
        Lower is better. Validation is {image ? "pictures" : "text"} the model never trains on: if it rises while
        training falls, the model is memorizing.
      </p>
    </figure>
  );
}

function niceMax(v: number): number {
  if (!isFinite(v) || v <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  return [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10].map((m) => m * p).find((m) => m >= v) ?? v;
}

function nearest(points: TrainPoint[], step: number): TrainPoint {
  let best = points[0];
  for (const p of points) if (Math.abs(p.step - step) < Math.abs(best.step - step)) best = p;
  return best;
}

function AddDatasetModal({
  onClose,
  onAdded,
  onError,
}: {
  onClose: () => void;
  onAdded: (name: string, list: DatasetInfo[]) => void;
  onError: (m: string) => void;
}) {
  const [name, setName] = useState("");
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const file = useRef<HTMLInputElement>(null);
  const add = async () => {
    setBusy(true);
    try {
      const r = await api<{ name: string; datasets: DatasetInfo[] }>("/api/datasets", { name, text });
      onAdded(r.name, r.datasets);
      onClose();
    } catch (e) {
      onError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Modal title="Add training text" onClose={onClose}>
      <label className="field">
        <span className="field-name">name</span>
        <input autoFocus value={name} placeholder="my-notes" onChange={(e) => setName(e.target.value)} />
        <span className="field-doc">lowercase letters, digits, - and _</span>
      </label>
      <textarea
        className="dataset-text"
        rows={10}
        value={text}
        placeholder="Paste text here, or choose a .txt file. A few hundred KB is plenty for a small model."
        onChange={(e) => setText(e.target.value)}
      />
      <p className="muted small">
        {fullCount(text.length)} characters ·{" "}
        <button className="btn link-btn" onClick={() => file.current?.click()}>
          choose a text file
        </button>
      </p>
      <input
        ref={file}
        type="file"
        accept=".txt,text/plain"
        hidden
        onChange={async (e) => {
          const f = e.target.files?.[0];
          e.target.value = "";
          if (!f) return;
          if (f.size > 20 * 2 ** 20) return onError(`${f.name} is larger than 20 MB`);
          setText(await f.text());
          if (!name) setName(f.name.replace(/\.[^.]+$/, "").toLowerCase().replace(/[^a-z0-9_-]+/g, "-").slice(0, 60));
        }}
      />
      <footer>
        <button className="btn" onClick={onClose}>
          Cancel
        </button>
        <button className="btn primary" disabled={!name.trim() || !text.trim() || busy} onClick={add}>
          Add dataset
        </button>
      </footer>
    </Modal>
  );
}

// ---------------------------------------------------------------------------
// generation: logits -> softmax -> sample

function GeneratePanel({ doc, stack, onError }: Parameters<typeof StackPanel>[0]) {
  const w = stack.weights;
  const promptFor = (name?: string | number) => stack.datasets.find((d) => d.name === name)?.prompt ?? "";
  const [prompt, setPrompt] = useState(() => promptFor(w?.dataset ?? stack.training?.dataset));
  const [n, setN] = useState("60");
  const [temperature, setTemperature] = useState(0.8);
  const [topK, setTopK] = useState("");
  const [passes, setPasses] = useState<Passes>({});
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<GenResult | null>(null);
  const [used, setUsed] = useState<{ temperature: number; topK: number | null }>({ temperature: 0.8, topK: null });
  const [pick, setPick] = useState(0);

  const go = async () => {
    setBusy(true);
    try {
      const r = await api<GenResult>(`/api/graphs/${doc.id}/generate`, {
        prompt,
        max_new_tokens: Number(n) || 60,
        temperature,
        top_k: topK ? Number(topK) : null,
        passes: changedPasses(stack.loops, passes),
      });
      setResult(r);
      setUsed({ temperature, topK: topK ? Number(topK) : null });
      setPick(0);
    } catch (e) {
      onError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const chosen: GenToken | undefined = result?.tokens[pick];
  return (
    <div className="stack-body">
      <p className="lead">
        For the last position the model outputs a score (logit) per token. Softmax turns scores into probabilities, one
        token is sampled, appended, and the model runs again.
      </p>
      {!w && <div className="callout info">Untrained: with random weights every token is about equally likely, so the text is noise. Train first.</div>}
      {w?.unusable && <div className="callout info">{sentence(w.unusable)}</div>}
      {!w?.unusable && w?.matches_tokenizer === false && (
        <div className="callout info">The tokenizer changed. Generation uses random weights until you train it.</div>
      )}
      <label className="field">
        <span className="field-name">prompt</span>
        <textarea rows={2} value={prompt} onChange={(e) => setPrompt(e.target.value)} />
      </label>
      <label className="field">
        <span className="field-name">new tokens</span>
        <input value={n} inputMode="numeric" onChange={(e) => setN(e.target.value)} />
      </label>
      <label className="field">
        <span className="field-name">temperature {temperature.toFixed(1)}</span>
        <input
          type="range"
          min={0}
          max={2}
          step={0.1}
          value={temperature}
          onChange={(e) => setTemperature(Number(e.target.value))}
        />
        <span className="field-doc">
          {temperature === 0
            ? "0: always the likeliest token (greedy)"
            : temperature < 1
              ? "below 1: sharper, safer choices"
              : temperature > 1
                ? "above 1: flatter, more surprising choices"
                : "1: the model's own probabilities"}
        </span>
      </label>
      <label className="field">
        <span className="field-name">top-k</span>
        <input value={topK} placeholder="off" inputMode="numeric" onChange={(e) => setTopK(e.target.value)} />
        <span className="field-doc">only sample among the k likeliest tokens</span>
      </label>
      <LoopPasses loops={stack.loops} value={passes} onChange={setPasses} />
      <button className="btn primary wide" disabled={busy} onClick={go}>
        {busy ? "Generating…" : "Generate"}
      </button>
      <FlowButton stack={stack} prompt={prompt} className="btn wide">
        See how this prompt flows · KV cache
      </FlowButton>

      {result && (
        <>
          {result.note && <div className="callout info">{result.note}</div>}
          <h4>Output</h4>
          <div className="gen-out">
            <TokenChips tokens={result.prompt} dim />
            <div className="chips">
              {result.tokens.map((t, i) => (
                <button
                  key={i}
                  className={`chip gen ${i === pick ? "picked" : ""}`}
                  title={`${(t.prob * 100).toFixed(1)}% likely`}
                  onClick={() => setPick(i)}
                >
                  <span className="chip-text">{tokenText(t.text)}</span>
                  <span className="conf" style={{ width: `${Math.max(4, t.prob * 100)}%` }} />
                </button>
              ))}
            </div>
          </div>
          <p className="muted small">The bar under each token is how likely it was. Click a token to see the choice.</p>
          {chosen && <SoftmaxBars step={pick + 1} token={chosen} temperature={used.temperature} topK={used.topK} />}
        </>
      )}
    </div>
  );
}

function SoftmaxBars({
  step,
  token,
  temperature,
  topK,
}: {
  step: number;
  token: GenToken;
  temperature: number;
  topK: number | null;
}) {
  const max = Math.max(...token.top.map((t) => t.prob), token.prob);
  const rows = token.top.some((t) => t.id === token.id) ? token.top : [...token.top, token];
  return (
    <section className="softmax">
      <h4>
        Token {step}:{" "}
        {temperature === 0
          ? "softmax, likeliest token taken"
          : `softmax${temperature !== 1 ? ` at temperature ${temperature.toFixed(1)}` : ""}${topK ? `, top ${topK}` : ""}`}
      </h4>
      {rows.map((t) => (
        <div key={t.id} className={`sm-row ${t.id === token.id ? "picked" : ""}`}>
          <span className="sm-label">{tokenText(t.text)}</span>
          <span className="sm-track">
            <span className="sm-bar" style={{ width: `${(t.prob / max) * 100}%` }} />
          </span>
          <span className="sm-val">{(t.prob * 100).toFixed(t.prob < 0.1 ? 1 : 0)}%</span>
        </div>
      ))}
      <p className="muted small">Highlighted: the token that was sampled. The rest of the vocabulary shares what's left.</p>
    </section>
  );
}
