import type { Dim, GNode } from "./types";

export const CATEGORY_COLORS: Record<string, string> = {
  io: "#64748b",
  linear: "#6366f1",
  conv: "#0284c7",
  pool: "#0891b2",
  norm: "#0d9488",
  activation: "#d97706",
  regularization: "#94a3b8",
  embedding: "#7c3aed",
  attention: "#db2777",
  merge: "#059669",
  shape: "#78716c",
  structure: "#ea580c",
};

export const CATEGORY_LABELS: Record<string, string> = {
  io: "Input / output",
  linear: "Linear",
  conv: "Convolution",
  pool: "Pooling",
  norm: "Normalization",
  activation: "Activation",
  regularization: "Regularization",
  embedding: "Embedding",
  attention: "Attention",
  merge: "Merge",
  shape: "Reshape",
  structure: "Blocks",
};

export function humanCount(n: number): string {
  for (const [unit, size] of [["B", 1e9], ["M", 1e6], ["K", 1e3]] as const) {
    if (n >= size) {
      const v = n / size;
      return `${v < 10 ? v.toFixed(1).replace(/\.0$/, "") : Math.round(v)}${unit}`;
    }
  }
  return String(n);
}

export const fullCount = (n: number) => n.toLocaleString("en-US");

export function shapeText(shape: Dim[] | null | undefined, dtype?: string | null): string {
  if (!shape) return "?";
  return `[${shape.join(", ")}]${dtype === "long" ? " ids" : ""}`;
}

const pair = (v: unknown) => (Array.isArray(v) ? `${v[0]}×${v[1]}` : `${v}×${v}`);

/** One-line description of a layer's key settings, shown on its card. */
export function paramSummary(node: GNode): string {
  const p = node.params;
  switch (node.op) {
    case "Input":
      return p.shape ? shapeText(p.shape as Dim[], p.dtype as string) : `block input ${p.index ?? 0}`;
    case "Linear":
      return [`→ ${p.out_features}`, p.bias === false ? "no bias" : "", p.tie_weight ? `tied to ${p.tie_weight}` : ""]
        .filter(Boolean)
        .join(" · ");
    case "Conv2d":
      return [
        `${p.out_channels} filters`,
        p.kernel_size !== undefined ? pair(p.kernel_size) : "",
        p.stride && p.stride !== 1 ? `stride ${p.stride}` : "",
        p.padding ? `pad ${p.padding}` : "",
      ]
        .filter(Boolean)
        .join(" · ");
    case "MaxPool2d":
    case "AvgPool2d":
      return [pair(p.kernel_size), p.stride ? `stride ${p.stride}` : ""].filter(Boolean).join(" · ");
    case "Embedding":
      return `${p.num_embeddings} × ${p.embedding_dim}`;
    case "PositionalEmbedding":
      return `max ${p.max_len}`;
    case "SelfAttention":
      return [
        `${p.n_heads} heads`,
        p.n_kv_heads ? `${p.n_kv_heads} kv` : "",
        p.causal === false ? "bidirectional" : "causal",
        p.rope ? "RoPE" : "",
      ]
        .filter(Boolean)
        .join(" · ");
    case "SplitHeads":
      return `into ${p.n_heads} heads`;
    case "MergeHeads":
      return "heads → features";
    case "RoPE":
      return p.theta ? `rotate by position · θ ${p.theta}` : "rotate by position";
    case "RepeatKV":
      return `each kv head × ${p.repeats}`;
    case "MatMul":
      return p.transpose_b ? (p.scale ? "in0 · in1ᵀ / √d" : "in0 · in1ᵀ") : p.scale ? "in0 · in1 / √d" : "in0 · in1";
    case "CausalMask":
      return "future → −∞";
    case "Softmax":
      return `sums to 1 over dim ${p.dim ?? -1}`;
    case "Dropout":
      return `p = ${p.p ?? 0.1}`;
    case "Experts":
      return `${p.block ?? "?"} × ${p.num_experts ?? 8}, top ${p.top_k ?? 2} per token`;
    case "Block":
      if (p.shared === true) return `${p.block} looped, shared weights`;
      return `${p.block}${p.repeat && Number(p.repeat) > 1 ? ` × ${p.repeat}` : ""}`;
    default: {
      const entries = Object.entries(p).filter(([k]) => k !== "eps");
      return entries.map(([k, v]) => `${k}=${Array.isArray(v) ? v.join("×") : v}`).join(" · ");
    }
  }
}

/** Sensible values for required parameters, so a layer can be dropped in and tuned after. */
export const QUICK_PARAMS: Record<string, Record<string, unknown>> = {
  Input: { shape: ["B", 3, 32, 32] },
  Linear: { out_features: 64 },
  Conv2d: { out_channels: 16, kernel_size: 3, padding: 1 },
  MaxPool2d: { kernel_size: 2 },
  AvgPool2d: { kernel_size: 2 },
  Embedding: { num_embeddings: 1000, embedding_dim: 64 },
  PositionalEmbedding: { max_len: 512 },
  SelfAttention: { n_heads: 4 },
  SplitHeads: { n_heads: 4 },
  RepeatKV: { repeats: 2 },
  MatMul: { transpose_b: true, scale: true },
};

/** Token text with its whitespace made visible. */
export function tokenText(t: string): string {
  return t.replace(/ /g, "·").replace(/\n/g, "↵").replace(/\t/g, "→") || "∅";
}

export function timeText(ts: number): string {
  return new Date(ts * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

/** Only http(s) links: names and URLs can come from a shared design file. */
export function safeUrl(url: unknown): string | undefined {
  return typeof url === "string" && /^https?:\/\//i.test(url) ? url : undefined;
}
