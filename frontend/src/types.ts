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
  type: "created" | "changed" | "layout" | "activated" | "renamed" | "deleted";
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
}
