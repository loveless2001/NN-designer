export type Dim = number | string;

export interface Paper {
  title: string;
  url: string;
}

export interface GNode {
  id: string;
  op: string;
  params: Record<string, unknown>;
  label?: string;
  pos?: [number, number] | null;
}

export interface GEdge {
  src: string;
  dst: string;
  port: number;
}

export interface Meta {
  source?: { template?: string; preset?: string | null; type?: string; repo?: string; url?: string; resized?: boolean };
  template?: { id: string; options: Record<string, unknown> };
  papers?: Paper[];
}

export interface Graph {
  name: string;
  nodes: GNode[];
  edges: GEdge[];
  blocks?: Record<string, Graph>;
  meta?: Meta;
}

export interface NodeInfo {
  out: Dim[] | null;
  dtype: string | null;
  inputs: string[];
  params: number;
  error: string | null;
  tied_to: string | null;
  torch: string | null;
}

export interface Inference {
  total_params: number;
  outputs: string[];
  errors: string[];
  warnings: string[];
  nodes: Record<string, NodeInfo>;
}

export interface Card {
  repo_id: string;
  url: string;
  license?: string | null;
  pipeline_tag?: string | null;
  library?: string | null;
  papers: string[];
  gated?: boolean | string;
}

export interface DocInfo {
  card?: Card;
  template?: string | null;
  checkpoint_params?: number | null;
  graph_params?: number | null;
  verified?: boolean | null;
  notes?: string[];
}

export interface TreeNode {
  name: string;
  kind?: string;
  params: number;
  params_each?: number;
  repeat?: number;
  children?: TreeNode[];
  tensors?: Record<string, { shape: number[]; dtype: string }>;
}

export interface LogEntry {
  author: string;
  summary: string;
  ts: number;
}

export interface Doc {
  id: string;
  editable: boolean;
  active: boolean;
  can_undo: boolean;
  can_redo: boolean;
  log: LogEntry[];
  info: DocInfo;
  graph?: Graph;
  structure?: TreeNode;
  inference?: Inference;
  blocks_inference?: Record<string, Inference & { callers: string[] }>;
}

export interface OpParam {
  name: string;
  kind: string;
  doc: string;
  choices: unknown[];
  required: boolean;
  default: unknown;
}

export interface OpSpec {
  name: string;
  category: string;
  summary: string;
  kind: string;
  inputs: [number, number | null];
  paper: Paper | null;
  params: OpParam[];
}

export interface Template {
  id: string;
  name: string;
  task: string;
  description: string;
  defaults: Record<string, unknown>;
  option_docs: Record<string, string>;
  presets: string[];
  papers: Paper[];
}

export interface Catalog {
  categories: string[];
  ops: OpSpec[];
  templates: Template[];
  featured: { repo: string; note: string }[];
}

export interface GraphEntry {
  id: string;
  editable: boolean;
  name: string;
  params: number;
  errors: number;
}

export interface State {
  active: string | null;
  graphs: GraphEntry[];
  workspace: string | null;
}

export interface WsEvent {
  type: "created" | "changed" | "layout" | "activated" | "renamed" | "deleted" | "training" | "weights" | "download";
  run?: RunInfo; // training: progress, with the new points since the last event
  doc: string;
  new?: string; // renamed: the new id
  trash?: string | null; // deleted: the trash file, for restoring
  author?: string;
  summary?: string;
  block?: string | null;
}

export interface ForwardResult {
  inputs: number[][];
  outputs: number[][];
  ms: number;
  params: number;
  designer_params: number;
  /** layers whose real output was compared with the predicted shape */
  checked: number;
  mismatches: ShapeMismatch[];
}

export interface ShapeMismatch {
  block: string | null;
  node: string;
  op: string;
  predicted: string;
  real: string;
  problem: string;
  text: string;
}

// ----- the language-model stack: tokenizer, training, generation ---------

export interface DatasetInfo {
  name: string;
  builtin: boolean;
  description: string;
  prompt: string;
  chars: number;
  distinct_chars: number;
  preview: string;
}

export interface TrainPoint {
  step: number;
  loss: number;
  lr: number;
  val_loss?: number;
  /** Image classifiers: the batch's accuracy, and validation accuracy at checks. */
  acc?: number;
  val_acc?: number;
}

export interface Sample {
  step: number;
  prompt: string;
  text: string;
}

export interface RunInfo {
  id: number;
  doc: string;
  kind: "text" | "image";
  status: "starting" | "preparing" | "running" | "done" | "stopped" | "failed";
  step: number;
  steps: number;
  dataset: string;
  config: Record<string, number | string>;
  loss: number | null;
  val_loss: number | null;
  lr: number | null;
  message: string;
  error: string | null;
  device: string;
  params: number;
  tokenizer: string;
  tokens_per_sec: number;
  images_per_sec: number;
  accuracy: number | null;
  elapsed: number;
  sample: Sample | null;
  history?: TrainPoint[];
  samples?: Sample[];
  points?: TrainPoint[];
}

export interface WeightsInfo {
  steps: number;
  dataset: string;
  loss: number;
  val_loss: number | null;
  val_acc?: number | null;
  classes?: string[] | null;
  block_size: number;
  params: number;
  saved: number;
  history: TrainPoint[];
  matches_graph?: boolean;
  matches_tokenizer?: boolean;
  /** Why these weights cannot be loaded here (old .pt format on an unpatched PyTorch). */
  unusable?: string;
}

export interface TokenizerInfo {
  kind: string;
  fitted: boolean;
  set: boolean;
  dataset?: string | null;
  repo?: string | null;
  vocab_size?: number | null;
  describe?: string;
  fits?: boolean;
  error?: string;
}

/** A looped Block (shared weights): its id as "node" or "Block/node", and the passes it trains with. */
export interface LoopInfo {
  id: string;
  block: string;
  passes: number;
}

export interface StackInfo {
  doc: string;
  datasets: DatasetInfo[];
  defaults: Record<string, number | string>;
  docs: Record<string, string>;
  kinds: string[];
  lm: { input: string; output: string; vocab: number; max_len: number | null; context: number } | null;
  /** An image classifier: its input shape (without the batch) and number of classes. */
  image?: { input: string; output: string; shape: number[]; classes: number } | null;
  image_datasets?: ImageDatasetInfo[];
  reason?: string;
  /** A problem training will not fix, e.g. a final Softmax (also among the graph's warnings). */
  warning?: string | null;
  tokenizer?: TokenizerInfo;
  training?: Record<string, number | string>;
  weights?: WeightsInfo | null;
  loops?: LoopInfo[];
  run?: RunInfo | null;
  busy?: string | null;
}

export interface Token {
  id: number;
  text: string;
}

export interface GenToken extends Token {
  prob: number;
  top: (Token & { prob: number })[];
}

export interface GenResult {
  prompt: Token[];
  tokens: GenToken[];
  text: string;
  trained: boolean;
  note: string;
  tokenizer: string;
  block_size: number;
  weights: WeightsInfo | null;
  passes: Record<string, number>;
}

export interface TokenizeResult {
  tokens: Token[];
  count: number;
  chars: number;
  tokenizer: string;
  vocab_size: number;
  model_vocab: number;
}

// ----- image classifiers ---------------------------------------------------

export interface ImageDatasetInfo {
  name: string;
  title: string;
  description: string;
  classes: string[];
  shape: number[]; // channels, height, width
  kind: string;
  train: number;
  val: number;
  builtin: boolean;
  download: number; // bytes, 0 when drawn here
  available: boolean;
  credit: string;
  fits?: boolean; // can this model train on it
  note?: string; // how its pictures are fitted to the model's input, or why they can't be
}

export interface ImageSamples extends ImageDatasetInfo {
  mean: number;
  std: number;
  rows: { label: string; images: string[] }[];
}

/** A picture as base64 bytes, uint8 [C, H, W]. */
export type Picture = string;

export interface WeightsBrief {
  steps: number;
  dataset: string;
  val_acc?: number | null;
}

export interface ClassifyResult {
  dataset: string;
  index: number | null;
  label: number | null;
  label_name: string | null;
  predicted: number;
  predicted_name: string;
  probs: number[];
  classes: string[];
  image: Picture;
  shape: number[];
  trained: boolean;
  note: string;
  weights: WeightsBrief | null;
}

export interface EvalItem {
  index: number;
  label: number;
  predicted: number;
  prob: number;
  p_true: number;
  image: Picture;
}

export interface EvalResult {
  dataset: string;
  images: number;
  accuracy: number;
  classes: string[];
  confusion: number[][];
  per_class: (number | null)[];
  summary: string;
  shape: number[];
  gallery: EvalItem[];
  mistakes: EvalItem[];
  trained: boolean;
  note: string;
  weights: WeightsBrief | null;
}

export interface FeatureCall {
  path: string;
  label: string;
  kind: "maps" | "vector";
  channels?: number;
  shown?: number;
  h?: number;
  w?: number;
  maps?: Picture[];
  min: number[] | number;
  max: number[] | number;
  mean?: number[];
  strongest?: number[];
  dead?: number;
  features?: number;
  values?: number[];
}

export interface FeatureResult {
  node: string;
  block: string | null;
  op: string;
  dataset: string;
  index: number | null;
  label: number | null;
  label_name: string | null;
  predicted: number;
  predicted_name: string;
  prob: number;
  image: Picture;
  shape: number[];
  calls: FeatureCall[];
  filters: { in: number; k: number[]; scale: number; items: Picture[] } | null;
  trained: boolean;
  note: string;
}

/** Advice about one layer, from /api/graphs/<id>/suggest. */
export interface Hint {
  level: "tip" | "note";
  text: string;
}

/** A ready edit, already tried against the shapes: what it gives and what it costs. */
export interface Suggestion {
  kind: "after" | "before" | "input" | "change";
  label: string;
  why: string;
  edit: Record<string, unknown>;
  out: Dim[] | null;
  dtype: string | null;
  params: number;
  fix: boolean;
}

export interface Suggestions {
  node: string;
  op: string;
  block: string | null;
  out: Dim[] | null;
  dtype: string | null;
  hints: Hint[];
  suggestions: Suggestion[];
}
