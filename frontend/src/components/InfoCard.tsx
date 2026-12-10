import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { useInternalNode, useViewport } from "@xyflow/react";
import { api } from "../api";
import { CATEGORY_COLORS, CATEGORY_LABELS, fullCount, safeUrl, shapeText } from "../format";
import type { GNode, NodeInfo, OpSpec, RunInfo, StackInfo, TokenizeResult } from "../types";
import type { Stage } from "./StageNode";
import { AttentionPreview } from "./Attention";
import { RoutingPreview } from "./Routing";
import { FeatureMapsPreview, imageDatasetOf, Pixels, useImageSamples } from "./Vision";

const CARD_W = 384;
const GAP = 12;

/** A card beside a node on the canvas. It follows pans and zooms, flips to
 * whichever side has room, and stays inside the canvas. */
export function InfoOverlay({
  id,
  container,
  onClose,
  children,
}: {
  id: string;
  container: HTMLElement | null;
  onClose: () => void;
  children: ReactNode;
}) {
  const node = useInternalNode(id);
  const { x: vx, y: vy, zoom } = useViewport();
  const card = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState({ w: container?.clientWidth ?? 800, h: container?.clientHeight ?? 600 });
  const [cardH, setCardH] = useState(240);

  useEffect(() => {
    if (!container) return;
    const ro = new ResizeObserver(() => setBox({ w: container.clientWidth, h: container.clientHeight }));
    ro.observe(container);
    return () => ro.disconnect();
  }, [container]);
  useLayoutEffect(() => {
    const el = card.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setCardH(el.offsetHeight));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  useEffect(() => {
    // Escape closes the card, unless it is closing a dialog opened from it
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && !document.querySelector(".modal-backdrop") && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  if (!node) return null;
  const nx = node.internals.positionAbsolute.x * zoom + vx;
  const ny = node.internals.positionAbsolute.y * zoom + vy;
  const nw = (node.measured.width ?? 220) * zoom;
  const nh = (node.measured.height ?? 84) * zoom;
  const w = Math.min(CARD_W, box.w - 16);
  const clampX = (v: number) => Math.max(8, Math.min(box.w - w - 8, v));
  const clampY = (v: number) => Math.max(8, Math.min(box.h - cardH - 8, v));
  let left: number;
  let top: number;
  let maxHeight = box.h - 16;
  if (box.w - (nx + nw) >= w + GAP + 8) [left, top] = [nx + nw + GAP, clampY(ny)];
  else if (nx >= w + GAP + 8) [left, top] = [nx - w - GAP, clampY(ny)];
  else {
    // No room at either side: below or above the node, whichever has more space,
    // scrolling inside that space (or overlapping the node when both are tiny).
    left = clampX(nx + nw / 2 - w / 2);
    const below = box.h - (ny + nh) - GAP - 8;
    const above = ny - GAP - 8;
    if (Math.max(below, above) < 160) top = clampY(ny);
    else if (below >= above) [top, maxHeight] = [ny + nh + GAP, below];
    else [maxHeight, top] = [above, Math.max(8, ny - GAP - Math.min(cardH, above))];
  }
  return (
    <div
      ref={card}
      className="info-card nowheel nodrag nopan"
      style={{ left, top, width: w, maxHeight }}
      onPointerDown={(e) => e.stopPropagation()}
      role="dialog"
      aria-label="About this layer"
    >
      <button className="info-close" aria-label="Close" onClick={onClose}>
        ×
      </button>
      {children}
    </div>
  );
}

// ---------------------------------------------------------------------------

type Explain = {
  code: string;
  helper: { name: string; doc: string; source: string } | null;
  weights: { name: string; shape: number[]; count: number }[];
  params: number;
  tied_to: string | null;
  inputs: string[];
  out: string | null;
  error: string | null;
  repeat: number | null;
  shared: boolean | null;
  block_params: number | null;
  experts: number | null;
  top_k: number | null;
};

/** What a layer is: description, shapes, its PyTorch code, its weights, its paper. */
export function LayerInfo({
  docId,
  block,
  node,
  info,
  spec,
  stack,
}: {
  docId: string;
  block: string | null;
  node: GNode;
  info?: NodeInfo;
  spec?: OpSpec;
  stack?: StackInfo | null;
}) {
  const [ex, setEx] = useState<Explain | null>(null);
  const [error, setError] = useState("");
  const version = `${JSON.stringify(node.params)}|${info?.out?.join(",")}|${info?.inputs.join(";")}|${info?.error}`;
  useEffect(() => {
    let live = true;
    api<Explain>(`/api/graphs/${docId}/explain`, { node: node.id, block })
      .then((r) => live && (setEx(r), setError("")))
      .catch((e) => live && setError((e as Error).message));
    return () => {
      live = false;
    };
  }, [docId, block, node.id, version]);

  const color = CATEGORY_COLORS[spec?.category ?? "shape"] ?? "#64748b";
  const paper = spec?.paper && safeUrl(spec.paper.url) ? spec.paper : null;
  const isBlock = node.op === "Block";
  const isExperts = node.op === "Experts";
  return (
    <>
      <header className="info-head">
        <span className="info-op" style={{ color }}>
          <i style={{ background: color }} />
          {isBlock ? `Block · ${node.params.block}` : isExperts ? `Experts · ${node.params.block}` : node.op}
        </span>
        {(() => {
          const kind = CATEGORY_LABELS[spec?.category ?? ""] ?? spec?.category;
          return kind && kind !== node.op ? <span className="info-kind">{kind}</span> : null;
        })()}
      </header>
      <div className="info-id">{node.id}</div>
      <p className="info-summary">
        {isBlock ? "A reusable group of layers, like an nn.Module class." : spec?.summary}
      </p>
      {info?.out && (
        <div className="info-shapes">
          {info.inputs.map((s, i) => (
            <span key={i}>{s}</span>
          ))}
          {info.inputs.length > 0 && <b>→</b>}
          <span>{shapeText(info.out, info.dtype)}</span>
        </div>
      )}
      {error && <div className="callout error">{error}</div>}
      {ex?.error && <div className="callout error">{ex.error}</div>}
      {stack?.lm && !info?.error && isAttentionMap(node, info) && (
        <AttentionPreview
          docId={docId}
          block={block}
          node={node.id}
          stack={stack}
          version={`${stack.weights?.saved ?? 0}|${version}`}
        />
      )}
      {stack?.lm && isExperts && info?.out && !info.error && (
        <RoutingPreview
          docId={docId}
          block={block}
          node={node.id}
          stack={stack}
          version={`${stack.weights?.saved ?? 0}|${version}`}
        />
      )}
      {stack?.image && info?.out && !info.error && (info.out.length === 4 || info.out.length === 2) && (
        <FeatureMapsPreview
          docId={docId}
          block={block}
          node={node.id}
          stack={stack}
          version={`${stack.weights?.saved ?? 0}|${version}`}
        />
      )}
      {stack?.lm && node.op === "SelfAttention" && (
        <p className="info-note">
          Its attention weights stay inside this fused layer. To see them as a heatmap, set <code>attention</code> to{" "}
          <code>explicit</code> under Size in the model's settings (click an empty spot on the top-level canvas) and
          rebuild.
        </p>
      )}
      {ex?.code && <CodeBlock code={ex.code} title="PyTorch" />}
      {ex?.helper && (
        <details className="info-helper" open={ex.code.split("\n").length < 8}>
          <summary>What {ex.helper.name} computes</summary>
          {ex.helper.doc && <p>{ex.helper.doc}</p>}
          <CodeBlock code={ex.helper.source} />
        </details>
      )}
      {ex && isExperts && ex.block_params != null && ex.experts && ex.top_k && (
        <p className="info-note">
          {ex.experts} experts × {fullCount(ex.block_params)} parameters = {fullCount(ex.experts * ex.block_params)}.
          Each token runs {ex.top_k} of them: {fullCount(ex.top_k * ex.block_params)} parameters per token. The
          router's scores (the second input) pick which. Double-click to open the expert.
        </p>
      )}
      {ex && isBlock && ex.block_params != null && (
        <p className="info-note">
          {ex.shared
            ? `One set of ${fullCount(ex.block_params)} parameters, run ${ex.repeat} times: depth without extra weights. `
            : ex.repeat && ex.repeat > 1
              ? `${ex.repeat} copies × ${fullCount(ex.block_params)} parameters = ${fullCount(ex.repeat * ex.block_params)}. `
              : `${fullCount(ex.block_params)} parameters. `}
          {(ex.shared || (ex.repeat ?? 1) > 1) &&
            ex.inputs.length > 1 &&
            `Its first input is carried from pass to pass; the other${ex.inputs.length > 2 ? "s are" : " is"} fed in again on every pass. `}
          Double-click to open it.
        </p>
      )}
      {ex && ex.weights.length > 0 && (
        <section className="info-weights">
          <h5>
            Weights <span>{fullCount(ex.weights.reduce((a, w) => a + w.count, 0))}</span>
          </h5>
          {ex.weights.map((w) => (
            <div key={w.name} className="info-weight">
              <code>{w.name}</code>
              <span>[{w.shape.join(" × ")}]</span>
              <span>{fullCount(w.count)}</span>
            </div>
          ))}
          {ex.tied_to && (
            <p className="info-note">
              The weight is shared with <code>{ex.tied_to}</code>: one tensor, counted there.
            </p>
          )}
        </section>
      )}
      {paper && (
        <a className="info-paper" href={paper.url} target="_blank" rel="noreferrer">
          📄 {paper.title} ↗
        </a>
      )}
    </>
  );
}

// ---------------------------------------------------------------------------

/** A Softmax over [batch, heads, query, key]: attention probabilities. */
function isAttentionMap(node: GNode, info?: NodeInfo): boolean {
  const out = info?.out;
  return node.op === "Softmax" && !!out && out.length === 4 && String(out[2]) === String(out[3]);
}

/** The stack around a model: what each stage does, in PyTorch, with this model's numbers. */
export function StageInfo(props: { stage: Stage; docId: string; stack: StackInfo; run: RunInfo | null }) {
  return props.stack.image ? <ImageStageInfo {...props} /> : <TextStageInfo {...props} />;
}

function ImageStageInfo({ stage, docId, stack, run }: { stage: Stage; docId: string; stack: StackInfo; run: RunInfo | null }) {
  const img = stack.image!;
  const K = img.classes;
  const name = imageDatasetOf(stack);
  const ds = stack.image_datasets?.find((d) => d.name === name);
  const samples = useImageSamples(name, stage === "data" && Boolean(ds?.available));
  const cfg = { ...stack.defaults, ...(stack.training ?? {}) } as Record<string, number | string>;
  const params = run?.doc === docId && run.params ? run.params : stack.weights?.params;
  const kind = "image classifier";
  if (stage === "data") {
    const [c, h, w] = ds?.shape ?? [1, 28, 28];
    const note = ds?.note ?? "";
    const size = note.match(/resized to (\d+)x(\d+)/);
    const flat = note.match(/flattened to (\d+)/);
    return (
      <>
        <StageHead title="Images" kicker="pictures → tensor" kind={kind} />
        <p className="info-summary">
          The model only reads numbers. A picture is a grid of pixels from 0 (dark) to 255 (bright), one grid per color
          channel. They are scaled, fitted to the input's shape [B, {img.shape.join(", ")}], and normalized.
        </p>
        {samples && samples.name === name && (
          <div className="stage-samples">
            {samples.rows.map((r) => (
              <span key={r.label} title={r.label}>
                <Pixels data={r.images[0]} shape={samples.shape} size={30} />
                <small>{r.label}</small>
              </span>
            ))}
          </div>
        )}
        <CodeBlock
          title="PyTorch"
          code={[
            `# ${ds?.title ?? name}: ${ds ? fullCount(ds.train) : "?"} training pictures in ${ds?.classes.length ?? K} classes`,
            `x = images.float() / 255  # [B, ${c}, ${h}, ${w}], 0 to 1`,
            ...(note.includes("repeated over 3") ? [`x = x.repeat(1, 3, 1, 1)  # gray into 3 color channels`] : []),
            ...(note.includes("turned gray") ? [`x = (x * torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)`] : []),
            ...(size ? [`x = F.interpolate(x, size=(${size[1]}, ${size[2]}), mode="bilinear")`] : []),
            samples ? `x = (x - ${samples.mean.toFixed(3)}) / ${samples.std.toFixed(3)}  # mean 0, std 1` : `x = (x - mean) / std  # mean 0, std 1`,
            ...(flat ? [`x = x.flatten(1)  # [B, ${flat[1]}]`] : []),
            `scores = model(x)  # [B, ${K}]: the input "${img.input}"`,
          ].join("\n")}
        />
        <p className="info-note">Each picture also has a label: the number of its class, 0 to {(ds?.classes.length ?? K) - 1}.</p>
      </>
    );
  }
  if (stage === "predict") {
    return (
      <>
        <StageHead title="Softmax · prediction" kicker="scores → class" kind={kind} />
        <p className="info-summary">
          The last layer gives one score (a logit) per class. Softmax turns the scores into probabilities that add up
          to 1; the answer is the class with the highest one.
        </p>
        <CodeBlock
          title="PyTorch"
          code={[
            `scores = model(x)  # [B, ${K}]`,
            `probs = scores.softmax(dim=-1)  # each row sums to 1`,
            `pred = probs.argmax(dim=-1)  # [B]: the predicted class`,
          ].join("\n")}
        />
        <p className="info-note">The Predict tab shows the mistakes, which classes get mixed up, and your own drawings.</p>
      </>
    );
  }
  return (
    <>
      <StageHead title="Cross-entropy · AdamW" kicker="scores vs true label" kind={kind} />
      <p className="info-summary">
        Training shows the model a batch of pictures and scores how much probability it gave to each true class.
        Backpropagation finds how every weight affected that score, and AdamW nudges them all to do better.
      </p>
      <CodeBlock
        title="PyTorch"
        code={[
          `# a batch of ${cfg.batch_size} pictures and their labels`,
          `scores = model(x)  # [${cfg.batch_size}, ${K}]`,
          `loss = F.cross_entropy(scores, labels)  # labels: [${cfg.batch_size}] long`,
          `# a gradient for each ${params ? `of the ${fullCount(params)} weights` : "weight"}`,
          `loss.backward()`,
          `nn.utils.clip_grad_norm_(model.parameters(), ${cfg.grad_clip})`,
          `# AdamW, peak lr ${cfg.lr}, warmup then cosine decay`,
          `optimizer.step()`,
          `optimizer.zero_grad()`,
        ].join("\n")}
      />
      <p className="info-note">
        A model that guesses uniformly scores ln {K} ≈ {Math.log(K).toFixed(2)}; lower means better predictions.
      </p>
    </>
  );
}

function TextStageInfo({
  stage,
  docId,
  stack,
  run,
}: {
  stage: Stage;
  docId: string;
  stack: StackInfo;
  run: RunInfo | null;
}) {
  const lm = stack.lm!;
  const V = lm.vocab;
  const cfg = { ...stack.defaults, ...(stack.training ?? {}) } as Record<string, number | string>;
  const prompt =
    stack.datasets.find((d) => d.name === (stack.weights?.dataset ?? cfg.dataset))?.prompt ?? "Hello world";
  const [tok, setTok] = useState<TokenizeResult | null>(null);
  useEffect(() => {
    if (stage !== "tokenizer" || !stack.tokenizer?.fitted) return;
    api<TokenizeResult>(`/api/graphs/${docId}/tokenize`, { text: prompt })
      .then(setTok)
      .catch(() => setTok(null));
  }, [stage, docId, prompt, stack.tokenizer?.fitted, stack.tokenizer?.describe]);

  const params = run?.doc === docId && run.params ? run.params : stack.weights?.params;
  if (stage === "tokenizer") {
    const ids = tok ? tok.tokens.map((t) => t.id) : null;
    const shown = ids ? `[${ids.slice(0, 12).join(", ")}${ids.length > 12 ? ", ..." : ""}]` : "[...]";
    return (
      <>
        <StageHead title="Tokenizer" kicker="text → token ids" />
        <p className="info-summary">
          The model only reads integers. The tokenizer splits text into pieces from a fixed vocabulary and gives each
          piece its id; decoding maps ids back to text. Now: <b>{stack.tokenizer?.describe ?? stack.tokenizer?.kind}</b>.
        </p>
        <CodeBlock
          title="Python"
          code={[
            `# ${ids ? `${ids.length} tokens: ` : ""}${shown}`,
            `ids = tokenizer.encode(${JSON.stringify(prompt)})`,
            `# [1, ${ids ? ids.length : "T"}] long: the model's input "${lm.input}"`,
            `x = torch.tensor([ids])`,
            `# back to ${JSON.stringify(prompt)}`,
            `text = tokenizer.decode(ids)`,
          ].join("\n")}
        />
        <p className="info-note">Ids must be below the model's vocabulary size, {fullCount(V)}.</p>
      </>
    );
  }
  if (stage === "generate") {
    return (
      <>
        <StageHead title="Softmax · sampling" kicker="logits → next token" />
        <p className="info-summary">
          At the last position the model gives one score (logit) per token in the vocabulary. Softmax turns the
          scores into probabilities; one token is picked, appended, and the model runs again on the longer text.
        </p>
        <CodeBlock
          title="PyTorch"
          code={[
            `# [1, ${V}]: a score for every token, at the last position`,
            `logits = model(x)[:, -1, :]`,
            `# temperature 0.8; the probabilities sum to 1`,
            `probs = torch.softmax(logits / 0.8, dim=-1)`,
            `# draw one token (temperature 0 takes probs.argmax())`,
            `next_id = torch.multinomial(probs, 1)`,
            `# append it and run the model again`,
            `x = torch.cat([x, next_id], dim=1)`,
          ].join("\n")}
        />
        <p className="info-note">
          Lower temperature sharpens the distribution toward the likeliest token; higher flattens it.
        </p>
      </>
    );
  }
  const B = cfg.batch_size;
  const T = cfg.block_size;
  return (
    <>
      <StageHead title="Cross-entropy · AdamW" kicker="logits vs actual next token" />
      <p className="info-summary">
        Training shows the model real text and scores how much probability it gave to each actual next token.
        Backpropagation finds how every weight affected that score, and AdamW nudges them all to do better.
      </p>
      <CodeBlock
        title="PyTorch"
        code={[
          `# [${B}, ${T}] each: y is x shifted by one token`,
          `x, y = chunk[:, :-1], chunk[:, 1:]`,
          `logits = model(x)  # [${B}, ${T}, ${V}]`,
          `loss = F.cross_entropy(logits.reshape(-1, ${V}), y.reshape(-1))`,
          `# a gradient for each ${params ? `of the ${fullCount(params)} weights` : "weight"}`,
          `loss.backward()`,
          `nn.utils.clip_grad_norm_(model.parameters(), ${cfg.grad_clip})`,
          `# AdamW, peak lr ${cfg.lr}, warmup then cosine decay`,
          `optimizer.step()`,
          `optimizer.zero_grad()`,
        ].join("\n")}
      />
      <p className="info-note">
        A model that guesses uniformly scores ln {V} ≈ {Math.log(V).toFixed(2)}; lower means better predictions.
      </p>
    </>
  );
}

function StageHead({ title, kicker, kind = "language-model stack" }: { title: string; kicker: string; kind?: string }) {
  return (
    <>
      <header className="info-head">
        <span className="info-op stage">
          <i />
          {title}
        </span>
        <span className="info-kind">{kind}</span>
      </header>
      <div className="info-id">{kicker}</div>
    </>
  );
}

// ---------------------------------------------------------------------------

const TOKEN = /(#.*$)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|\b(def|return|for|in|if|else|with|import|from|not|and|or|None|True|False|self)\b|(\b\d+(?:\.\d+)?(?:e-?\d+)?\b)/gm;

/** Python with comments, strings, keywords and numbers told apart, and a copy button. */
export function CodeBlock({ code, title }: { code: string; title?: string }) {
  const [copied, setCopied] = useState(false);
  const parts: ReactNode[] = [];
  let last = 0;
  let i = 0;
  for (const m of code.matchAll(TOKEN)) {
    if (m.index > last) parts.push(code.slice(last, m.index));
    const cls = m[1] ? "c" : m[2] ? "s" : m[3] ? "k" : "n";
    parts.push(
      <span key={i++} className={`tk-${cls}`}>
        {m[0]}
      </span>,
    );
    last = m.index + m[0].length;
  }
  parts.push(code.slice(last));
  return (
    <div className="code-block">
      <div className="code-bar">
        <span>{title ?? "Python"}</span>
        <button
          onClick={() =>
            navigator.clipboard
              .writeText(code)
              .then(() => (setCopied(true), setTimeout(() => setCopied(false), 1200)))
              .catch(() => undefined)
          }
        >
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre>{parts}</pre>
    </div>
  );
}
