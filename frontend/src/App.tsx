import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ReactFlowProvider } from "@xyflow/react";
import { api, subscribe } from "./api";
import { Canvas, type StageSpec } from "./components/Canvas";
import { GraphInspector, NodeInspector } from "./components/Inspector";
import { Palette } from "./components/Palette";
import { runActive, StackPanel, StackSummary, usableWeights } from "./components/Stack";
import type { Stage } from "./components/StageNode";
import {
  Activity,
  ExportModal,
  ImportModal,
  Menu,
  NewBlockModal,
  NewGraphModal,
  PromptModal,
  StructureView,
} from "./components/Panels";
import { fullCount, humanCount, QUICK_PARAMS, shapeText } from "./format";
import { layoutPositions } from "./layout";
import type { Catalog, Doc, ForwardResult, Graph, Inference, RunInfo, StackInfo, State } from "./types";

type ToastAction = { label: string; run: () => void };
type Toast = { id: number; kind: "info" | "error" | "agent" | "python" | "ok"; text: string; action?: ToastAction };
/** Changes that arrive from elsewhere: a coding agent (MCP) or a Python script (nndesigner.connect). */
const REMOTE: Record<string, { kind: "agent" | "python"; name: string }> = {
  agent: { kind: "agent", name: "Agent" },
  python: { kind: "python", name: "Python" },
};

const viewGraph = (d: Doc | null, block: string | null): Graph | undefined =>
  block ? d?.graph?.blocks?.[block] : d?.graph;
const viewInference = (d: Doc | null, block: string | null): Inference | undefined =>
  block ? d?.blocks_inference?.[block] : d?.inference;

/** Layers the agent just added or changed, so the canvas can highlight them. */
function changedNodes(a: Graph | undefined, b: Graph | undefined): Set<string> {
  const out = new Set<string>();
  if (!b) return out;
  const sig = (g: Graph | undefined, id: string) => {
    const n = g?.nodes.find((x) => x.id === id);
    if (!n) return "";
    const ins = g!.edges.filter((e) => e.dst === id).map((e) => `${e.src}:${e.port}`).sort();
    return `${n.op}|${JSON.stringify(n.params)}|${ins.join(",")}`;
  };
  for (const n of b.nodes) if (sig(a, n.id) !== sig(b, n.id)) out.add(n.id);
  return out;
}

export default function App() {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [state, setState] = useState<State | null>(null);
  const [doc, setDoc] = useState<Doc | null>(null);
  const [path, setPath] = useState<string[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [flash, setFlash] = useState<Set<string>>(new Set());
  const [toasts, setToasts] = useState<Toast[]>([]);
  const [modal, setModal] = useState<"new" | "import" | "export" | "block" | null>(null);
  const [renameTarget, setRenameTarget] = useState<{ id: string; name: string } | null>(null);
  const [fileDrag, setFileDrag] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const [follow, setFollow] = useState(true);
  const [live, setLive] = useState(false);
  const [loading, setLoading] = useState(true);
  const [tidyCount, setTidyCount] = useState(0);
  const [stack, setStack] = useState<StackInfo | null>(null);
  const [run, setRun] = useState<RunInfo | null>(null);
  const runRef = useRef(run);
  runRef.current = run;

  const block = path.length ? path[path.length - 1] : null;
  const docRef = useRef(doc);
  const blockRef = useRef(block);
  const followRef = useRef(follow);
  docRef.current = doc;
  blockRef.current = block;
  followRef.current = follow;

  const toast = useCallback((kind: Toast["kind"], text: string, action?: ToastAction) => {
    const id = Date.now() + Math.random();
    setToasts((t) => [...t.slice(-3), { id, kind, text, action }]);
    const ms = action ? 9000 : kind === "error" ? 6500 : 3800;
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), ms);
  }, []);
  const dismiss = (id: number) => setToasts((t) => t.filter((x) => x.id !== id));

  const refreshState = useCallback(async () => {
    const s = await api<State>("/api/state");
    setState(s);
    return s;
  }, []);

  const showDoc = useCallback((d: Doc) => {
    setDoc(d);
    setPath([]);
    setSelected(null);
  }, []);

  const openDoc = useCallback(
    async (id: string, activate = true) => {
      showDoc(await api<Doc>(`/api/graphs/${id}`));
      if (activate) api(`/api/graphs/${id}/activate`, {}).catch(() => undefined);
    },
    [showDoc],
  );

  // Initial load.
  useEffect(() => {
    (async () => {
      try {
        const [c, s] = await Promise.all([api<Catalog>("/api/catalog"), refreshState()]);
        setCatalog(c);
        if (s.active) await openDoc(s.active, false);
      } catch (e) {
        toast("error", `Could not reach the server: ${(e as Error).message}`);
      } finally {
        setLoading(false);
      }
    })();
  }, [refreshState, openDoc, toast]);

  // The language-model stack around the open graph: tokenizer, training, weights.
  const acceptStack = useCallback((s: StackInfo) => {
    setStack((current) => (docRef.current?.id === s.doc ? s : current));
  }, []);
  const refreshStack = useCallback(async (id: string) => {
    try {
      acceptStack(await api<StackInfo>(`/api/graphs/${id}/stack`));
    } catch {
      /* not fatal: the stack panels just stay hidden */
    }
  }, [acceptStack]);
  useEffect(() => {
    if (doc?.editable) refreshStack(doc.id);
    else setStack(null);
  }, [doc, refreshStack]);
  useEffect(() => {
    api<{ run: RunInfo | null }>("/api/training")
      .then((r) => setRun(r.run))
      .catch(() => undefined);
  }, []);

  // Live updates from the agent (and other tabs).
  useEffect(
    () =>
      subscribe(async (ev) => {
        try {
          if (ev.type === "training" && ev.run) {
            const r = ev.run;
            const prev = runRef.current;
            if (prev && prev.id === r.id) {
              setRun({ ...r, history: [...(prev.history ?? []), ...(r.points ?? [])] });
            } else {
              setRun((await api<{ run: RunInfo | null }>("/api/training")).run);
            }
            if (r.status === "failed" && r.error) toast("error", `Training failed: ${r.error}`);
            return;
          }
          if (ev.type === "download") {
            window.dispatchEvent(new CustomEvent("nnd-download", { detail: ev }));
            return;
          }
          if (ev.type === "weights") {
            if (ev.doc === docRef.current?.id) refreshStack(ev.doc);
            return;
          }
          if (ev.type === "created" || ev.type === "activated") {
            await refreshState();
            const from = REMOTE[ev.author ?? ""];
            // Follow the agent when asked to; a script's show() always switches
            const go = from && (followRef.current || (from.kind === "python" && ev.type === "activated"));
            if (go && ev.doc !== docRef.current?.id) {
              await openDoc(ev.doc, false);
              toast(from.kind, `${from.name} ${ev.type === "created" ? "created" : "switched to"} ${ev.doc}`);
            }
            return;
          }
          if (ev.type === "renamed") {
            await refreshState();
            if (ev.doc === docRef.current?.id && ev.new) {
              const renamed = await api<Doc>(`/api/graphs/${ev.new}`);
              setDoc((current) => (current?.id === ev.doc ? renamed : current));
            }
            const from = REMOTE[ev.author ?? ""];
            if (from) toast(from.kind, `${from.name} renamed ${ev.doc} to ${ev.new}`);
            return;
          }
          if (ev.type === "deleted") {
            const s = await refreshState();
            if (ev.doc === docRef.current?.id) {
              if (s.active) await openDoc(s.active, false);
              else setDoc(null);
            }
            const from = REMOTE[ev.author ?? ""];
            if (from) {
              const trash = ev.trash;
              toast(from.kind, `${from.name} moved ${ev.doc} to the trash`, trash ? { label: "Undo", run: () => restoreRef.current(trash) } : undefined);
            }
            return;
          }
          const cur = docRef.current;
          if (ev.type === "changed") refreshState();
          if (!cur || ev.doc !== cur.id) return;
          const next = await api<Doc>(`/api/graphs/${cur.id}`);
          if (docRef.current?.id !== cur.id) return;
          const from = REMOTE[ev.author ?? ""];
          if (ev.type === "changed" && from) {
            const changed = changedNodes(viewGraph(cur, blockRef.current), viewGraph(next, blockRef.current));
            if (changed.size) {
              setFlash(changed);
              setTimeout(() => setFlash(new Set()), 2600);
            }
            toast(from.kind, ev.summary ?? "changed the graph");
          }
          setDoc((current) => (current?.id === next.id ? next : current));
        } catch {
          /* the next event will resync */
        }
      }, setLive),
    [refreshState, openDoc, toast, refreshStack],
  );

  // Leave blocks that no longer exist, drop selections that no longer exist.
  useEffect(() => {
    if (!doc?.graph) return;
    if (path.some((b) => !doc.graph!.blocks?.[b])) setPath([]);
    const g = viewGraph(doc, block);
    if (selected?.startsWith("@")) {
      if (block || (stack && stack.doc === doc.id && !stack.lm && !stack.image)) setSelected(null);
    } else if (selected && !g?.nodes.some((n) => n.id === selected)) setSelected(null);
  }, [doc, path, block, selected, stack]);

  const edit = useCallback(
    async (action: Record<string, unknown>): Promise<unknown> => {
      const cur = docRef.current;
      if (!cur) return undefined;
      try {
        const r = await api<{ result: unknown; doc: Doc }>(`/api/graphs/${cur.id}/edit`, {
          block: blockRef.current,
          ...action,
        });
        setDoc(r.doc);
        refreshState().catch(() => undefined);
        return r.result;
      } catch (e) {
        toast("error", (e as Error).message);
        return undefined;
      }
    },
    [refreshState, toast],
  );

  const graph = viewGraph(doc, block);
  const inference = viewInference(doc, block);
  // The model's structure without positions: suggestions are fetched again when it changes.
  const graphVersion = useMemo(() => {
    const shape = (g: Graph) => [g.nodes.map((n) => [n.id, n.op, n.params]), g.edges];
    const g = doc?.graph;
    return g ? JSON.stringify([shape(g), Object.entries(g.blocks ?? {}).map(([k, b]) => [k, shape(b)])]) : "";
  }, [doc?.graph]);
  const stages = useMemo<StageSpec | null>(() => {
    if (block || !doc || !stack || stack.doc !== doc.id) return null;
    const t = stack.tokenizer;
    const mine = run && run.doc === doc.id ? run : null;
    const w = stack.weights;
    const training = runActive(mine);
    if (stack.image) {
      const img = stack.image;
      const name = String(w?.dataset ?? stack.training?.dataset ?? "");
      const ds = stack.image_datasets?.find((d) => d.name === name);
      return {
        input: img.input,
        output: img.output,
        labels: ["pixels", "scores", "scores vs label"],
        before: {
          stage: "data",
          kicker: "pictures → tensor",
          title: "Images",
          sub: ds ? `${ds.title} · ${ds.kind}` : name,
          tone: ds && ds.fits === false ? "warn" : undefined,
        },
        predict: {
          stage: "predict",
          kicker: "scores → class",
          title: "Softmax · prediction",
          sub: `probabilities over ${fullCount(img.classes)} classes`,
        },
        train: {
          stage: "train",
          kicker: "scores vs true label",
          title: "Cross-entropy · AdamW",
          sub: training
            ? `step ${fullCount(mine!.step)} / ${fullCount(mine!.steps)}${mine!.accuracy != null ? ` · ${(mine!.accuracy * 100).toFixed(1)}% right` : ""}`
            : usableWeights(w)
              ? `${fullCount(w.steps)} steps on ${w.dataset}${w.val_acc != null ? ` · ${(w.val_acc * 100).toFixed(1)}% right` : ""}`
              : "untrained",
          tone: training ? "busy" : usableWeights(w) ? "ok" : undefined,
        },
      };
    }
    if (!stack.lm) return null;
    return {
      input: stack.lm.input,
      output: stack.lm.output,
      labels: ["token ids", "logits", "logits vs next token"],
      before: {
        stage: "tokenizer",
        kicker: "text → token ids",
        title: "Tokenizer",
        sub: t?.describe ?? `${t?.kind ?? "byte"} · learns from the training text`,
        tone: t?.fits === false || t?.error ? "warn" : undefined,
      },
      predict: {
        stage: "generate",
        kicker: "logits → next token",
        title: "Softmax · sampling",
        sub: `probabilities over ${fullCount(stack.lm.vocab)} tokens`,
      },
      train: {
        stage: "train",
        kicker: "logits vs actual next token",
        title: "Cross-entropy · AdamW",
        sub: training
          ? `step ${fullCount(mine!.step)} / ${fullCount(mine!.steps)}${mine!.loss != null ? ` · loss ${mine!.loss.toFixed(2)}` : ""}`
          : usableWeights(w)
            ? `${fullCount(w.steps)} steps on ${w.dataset} · loss ${(w.val_loss ?? w.loss).toFixed(2)}`
            : "untrained",
        tone: training ? "busy" : usableWeights(w) ? "ok" : undefined,
      },
    };
  }, [block, doc, stack, run]);
  const stageTab = selected?.startsWith("@") ? (selected.slice(1) as Stage) : null;
  const blockNames = Object.keys(doc?.graph?.blocks ?? {});
  const selectedNode = graph?.nodes.find((n) => n.id === selected);
  const specFor = useCallback((op: string) => catalog?.ops.find((o) => o.name === op), [catalog]);

  const addLayer = async (op: string, extra?: Record<string, unknown>, pos?: [number, number]) => {
    if (!graph) return;
    let params: Record<string, unknown> = { ...(QUICK_PARAMS[op] ?? {}), ...(extra ?? {}) };
    if (op === "Input" && block) params = { index: graph.nodes.filter((n) => n.op === "Input").length };
    const after = !pos && selectedNode && op !== "Input" ? [selectedNode.id] : [];
    if (pos && graph.nodes.length && graph.nodes.some((n) => !n.pos)) {
      // Pin the current layout first, so dropping one layer doesn't rearrange the rest.
      const current = layoutPositions(graph);
      await edit({
        action: "layout",
        positions: Object.fromEntries(Object.entries(current).map(([id, p]) => [id, [p.x, p.y]])),
      });
    }
    const id = await edit({ action: "add_layer", op, params, inputs: after, pos, insert: after.length === 1 });
    if (typeof id === "string") setSelected(id);
  };

  const newBlock = async (name: string, inputs: number) => {
    const ok = await edit({ action: "create_block", name, inputs, block: null });
    if (!ok) return false;
    setPath([name]);
    setSelected(null);
    toast("info", `Inside ${name}: add layers after its input, then call it from the graph with a Block layer.`);
    return true;
  };

  const runForward = async () => {
    if (!doc) return;
    try {
      const r = await api<ForwardResult>(`/api/graphs/${doc.id}/forward`, {});
      const ran = `Ran in ${r.ms.toFixed(1)} ms: ${r.inputs.map((s) => `(${s.join(", ")})`).join(", ")} → ${r.outputs
        .map((s) => `(${s.join(", ")})`)
        .join(", ")} · ${fullCount(r.params)} params`;
      if (r.mismatches.length) {
        const more = r.mismatches.length > 1 ? ` (and ${r.mismatches.length - 1} more)` : "";
        toast("error", `${ran}, but the canvas shows a wrong shape: ${r.mismatches[0].text}${more}. This is a bug in NN Designer's shape rules.`);
      } else {
        toast("ok", `${ran} · all ${r.checked} layers match their shapes on the canvas`);
      }
    } catch (e) {
      toast("error", (e as Error).message);
    }
  };

  const tidy = async () => {
    if (!graph) return;
    await edit({ action: "layout", positions: Object.fromEntries(graph.nodes.map((n) => [n.id, null])) });
    setTidyCount((c) => c + 1);
  };

  // ----- graphs as files ---------------------------------------------------
  const restore = async (trash: string) => {
    try {
      showDoc(await api<Doc>("/api/trash/restore", { trash }));
      await refreshState();
      toast("ok", "Restored from the trash");
    } catch (e) {
      toast("error", (e as Error).message);
    }
  };
  const restoreRef = useRef(restore);
  restoreRef.current = restore;

  const renameGraph = async (id: string, name: string) => {
    try {
      const renamed = await api<Doc>(`/api/graphs/${id}/rename`, { name });
      setDoc((current) => (current?.id === id ? renamed : current));
      await refreshState();
      return true;
    } catch (e) {
      toast("error", (e as Error).message);
      return false;
    }
  };

  const duplicateGraph = async () => {
    if (!doc) return;
    try {
      const copy = await api<Doc>(`/api/graphs/${doc.id}/duplicate`, {});
      showDoc(copy);
      await refreshState();
      toast("ok", `Copied to ${copy.id}`);
    } catch (e) {
      toast("error", (e as Error).message);
    }
  };

  const downloadGraph = async () => {
    if (!doc) return;
    try {
      const design = await api<unknown>(`/api/graphs/${doc.id}/file`);
      const blob = new Blob([JSON.stringify(design, null, 1)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      Object.assign(document.createElement("a"), { href: url, download: `${doc.id}.json` }).click();
      URL.revokeObjectURL(url);
    } catch (e) {
      toast("error", (e as Error).message);
    }
  };

  const deleteGraph = async () => {
    if (!doc) return;
    const id = doc.id;
    try {
      const r = await api<{ trash: string | null; state: State }>(`/api/graphs/${id}/delete`, {});
      setState(r.state);
      if (r.state.active) await openDoc(r.state.active, false);
      else setDoc(null);
      const trash = r.trash;
      toast("info", `Moved ${id} to the trash`, trash ? { label: "Undo", run: () => restore(trash) } : undefined);
    } catch (e) {
      toast("error", (e as Error).message);
    }
  };

  const openFile = async (file: File) => {
    if (file.size > 50 * 2 ** 20) {
      toast("error", `${file.name} is too large to be a design file`);
      return;
    }
    let design: unknown;
    try {
      design = JSON.parse(await file.text());
    } catch {
      toast("error", `${file.name} is not a JSON file`);
      return;
    }
    try {
      showDoc(await api<Doc>("/api/open", { design, filename: file.name }));
      await refreshState();
      toast("ok", `Opened ${file.name}`);
    } catch (e) {
      toast("error", `${file.name}: ${(e as Error).message}`);
    }
  };

  const hasFiles = (e: React.DragEvent) => Array.from(e.dataTransfer.types).includes("Files");

  // Keyboard: undo / redo.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const typing = (e.target as HTMLElement)?.closest("input, textarea, select");
      if (typing || !(e.ctrlKey || e.metaKey)) return;
      const k = e.key.toLowerCase();
      if (k === "z" && !e.shiftKey) {
        e.preventDefault();
        edit({ action: "undo" });
      } else if (k === "y" || (k === "z" && e.shiftKey)) {
        e.preventDefault();
        edit({ action: "redo" });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [edit]);

  const viewKey = `${doc?.id}/${block ?? ""}/${tidyCount}`;
  const outputs = useMemo(
    () =>
      inference?.outputs.map((o) => shapeText(inference.nodes[o]?.out, inference.nodes[o]?.dtype)).join(", ") ?? "",
    [inference],
  );

  if (loading || !catalog) {
    return <div className="splash">Loading NN Designer…</div>;
  }

  return (
    <div
      className="app"
      onDragOver={(e) => {
        if (!hasFiles(e)) return;
        e.preventDefault();
        setFileDrag(true);
      }}
      onDragLeave={(e) => {
        if (!e.relatedTarget) setFileDrag(false);
      }}
      onDrop={(e) => {
        setFileDrag(false);
        const f = e.dataTransfer.files?.[0];
        if (!f) return;
        e.preventDefault();
        openFile(f);
      }}
    >
      {fileDrag && <div className="drop-overlay">Drop a design file to open it</div>}
      <header className="topbar">
        <div className="brand">
          <img src="/favicon.svg" alt="NN Designer" />
          <span className="brand-name">NN Designer</span>
        </div>
        {state && state.graphs.length > 0 && (
          <select className="graph-select" value={doc?.id ?? ""} onChange={(e) => openDoc(e.target.value)}>
            {state.graphs.map((g) => (
              <option key={g.id} value={g.id}>
                {g.id} · {humanCount(g.params)}
                {g.editable ? "" : " · read-only"}
              </option>
            ))}
          </select>
        )}
        {doc && (
          <Menu
            title="Graph actions"
            items={[
              { label: "Rename…", run: () => setRenameTarget({ id: doc.id, name: doc.graph?.name ?? doc.id }) },
              { label: "Duplicate", run: duplicateGraph },
              { label: "Download design file", run: downloadGraph },
              { label: "Move to trash", run: deleteGraph, danger: true },
            ]}
            note={state?.workspace ? `Saved automatically in ${state.workspace}` : undefined}
          />
        )}
        <button className="btn" onClick={() => setModal("new")}>
          New
        </button>
        <button className="btn" title="Open a design file (.json)" onClick={() => fileInput.current?.click()}>
          Open
        </button>
        <button className="btn" onClick={() => setModal("import")}>
          Import
        </button>
        <input
          ref={fileInput}
          type="file"
          accept=".json,application/json"
          hidden
          onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = "";
            if (f) openFile(f);
          }}
        />
        <div className="spacer" />
        {doc?.editable && (
          <>
            <button className="btn icon" title="Undo (Ctrl+Z)" disabled={!doc.can_undo} onClick={() => edit({ action: "undo" })}>
              ↶
            </button>
            <button className="btn icon" title="Redo (Ctrl+Y)" disabled={!doc.can_redo} onClick={() => edit({ action: "redo" })}>
              ↷
            </button>
            <button className="btn" title="Lay the graph out automatically" onClick={tidy}>
              Tidy
            </button>
            <button className="btn" title="Build the model in PyTorch and run random inputs through it" onClick={runForward}>
              ▶ Run
            </button>
            <button className="btn primary" onClick={() => setModal("export")}>
              Export code
            </button>
          </>
        )}
        <label className="follow" title="Switch to graphs the agent creates or opens">
          <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} />
          Follow<span className="wide-only"> agent</span>
        </label>
        <span className={`live ${live ? "on" : ""}`} title={live ? "Receiving live updates" : "Not connected"}>
          {live ? "live" : "offline"}
        </span>
      </header>

      {!doc && (
        <Welcome
          onNew={() => setModal("new")}
          onImport={() => setModal("import")}
          onOpen={() => fileInput.current?.click()}
          workspace={state?.workspace ?? null}
        />
      )}

      {doc && !doc.editable && <StructureView doc={doc} />}

      {doc?.editable && graph && (
        <main className="workspace">
          <Palette
            catalog={catalog}
            blocks={blockNames}
            currentBlock={block}
            hasSelection={Boolean(selectedNode)}
            onAdd={(op, params) => addLayer(op, params)}
            onNewBlock={() => setModal("block")}
            onOpenBlock={(b) => {
              setPath(block ? [...path, b] : [b]);
              setSelected(null);
            }}
          />
          <section className="stage">
            <nav className="crumbs">
              <button className={block ? "link" : "current"} onClick={() => (setPath([]), setSelected(null))}>
                {doc.graph!.name}
              </button>
              {path.map((b, i) => (
                <span key={`${b}-${i}`}>
                  <span className="sep">›</span>
                  <button
                    className={i === path.length - 1 ? "current" : "link"}
                    onClick={() => (setPath(path.slice(0, i + 1)), setSelected(null))}
                  >
                    {b}
                  </button>
                </span>
              ))}
            </nav>
            {graph.nodes.length === 0 && (
              <div className="empty-hint">
                <b>Empty graph.</b> Add an <i>Input</i> from the left, then layers after it. Or ask your agent:
                <code>build a small CNN for CIFAR-10</code>
              </div>
            )}
            <ReactFlowProvider>
              <Canvas
                graph={graph}
                inference={inference}
                catalog={catalog}
                selected={selected}
                flash={flash}
                viewKey={viewKey}
                stages={stages}
                docId={doc.id}
                block={block}
                stack={stack}
                run={run}
                onSelect={setSelected}
                onConnect={(src, dst, replace) => edit({ action: "connect", src, dst, replace })}
                onDelete={(targets) => edit({ action: "remove", targets })}
                onLayout={(positions) => edit({ action: "layout", positions })}
                onOpenBlock={(b) => {
                  setPath([...path, b]);
                  setSelected(null);
                }}
                onDropOp={(op, pos) =>
                  op.startsWith("Block:") ? addLayer("Block", { block: op.slice(6) }, pos) : addLayer(op, undefined, pos)
                }
              />
            </ReactFlowProvider>
          </section>
          <aside className="side">
            <div className="inspector">
              {stageTab && stages && stack ? (
                <StackPanel
                  key={doc.id}
                  doc={doc}
                  stack={stack}
                  run={run}
                  tab={stageTab}
                  onTab={(t) => setSelected(`@${t}`)}
                  onStack={acceptStack}
                  onDoc={(d) => {
                    setDoc((current) => (current?.id === d.id ? d : current));
                    refreshState().catch(() => undefined);
                  }}
                  onRun={setRun}
                  onError={(m) => toast("error", m)}
                  onInfo={(m) => toast("ok", m)}
                />
              ) : selectedNode ? (
                <NodeInspector
                  key={`${doc.id}/${block}/${selectedNode.id}`}
                  node={selectedNode}
                  info={inference?.nodes[selectedNode.id]}
                  spec={specFor(selectedNode.op)}
                  graph={graph}
                  docId={doc.id}
                  block={block}
                  version={graphVersion}
                  blockNames={blockNames.filter((b) => b !== block)}
                  inBlock={Boolean(block)}
                  onApply={async (s) => {
                    const id = await edit(s.edit);
                    if (typeof id === "string") setSelected(id); // the new layer: its own suggestions come next
                  }}
                  onSetParams={(params) => edit({ action: "set_params", node: selectedNode.id, params })}
                  onRename={async (newId) => {
                    const before = selectedNode.id;
                    await edit({ action: "rename", node: before, new_id: newId });
                    setSelected(newId);
                  }}
                  onDelete={() => edit({ action: "remove", targets: [selectedNode.id] })}
                  onOpenBlock={(b) => {
                    setPath([...path, b]);
                    setSelected(null);
                  }}
                  onError={(m) => toast("error", m)}
                />
              ) : (
                <>
                {stages && stack && <StackSummary stack={stack} run={run} onOpen={(t) => setSelected(`@${t}`)} />}
                <GraphInspector
                  doc={doc}
                  graph={graph}
                  inference={inference}
                  catalog={catalog}
                  block={block}
                  onResize={(options) => edit({ action: "resize", options, block: null })}
                  onSelect={setSelected}
                />
                </>
              )}
            </div>
            <Activity log={doc.log} />
          </aside>
        </main>
      )}

      {doc?.editable && inference && (
        <footer className="statusbar">
          <span>
            <b>{fullCount(doc.inference?.total_params ?? 0)}</b> parameters
          </span>
          {block && <span>block {block}: {fullCount(inference.total_params)} per copy</span>}
          <span>output {outputs || "—"}</span>
          <span className={inference.errors.length ? "bad" : "good"}>
            {inference.errors.length ? `${inference.errors.length} problem(s)` : "shapes check out"}
          </span>
          <span className="spacer" />
          {run && runActive(run) ? (
            <button
              className="status-run"
              onClick={async () => {
                if (run.doc !== doc.id) await openDoc(run.doc);
                setSelected("@train");
              }}
            >
              Training {run.doc}: step {fullCount(run.step)}/{fullCount(run.steps)}
              {run.loss != null && ` · loss ${run.loss.toFixed(3)}`}
            </button>
          ) : (
            <span className="muted">B = batch · T = sequence length · double-click a block to open it</span>
          )}
        </footer>
      )}

      {modal === "new" && (
        <NewGraphModal
          catalog={catalog}
          onClose={() => setModal(null)}
          onCreate={async (body) => {
            try {
              showDoc(await api<Doc>("/api/graphs", body));
              await refreshState();
              setModal(null);
            } catch (e) {
              toast("error", (e as Error).message);
            }
          }}
        />
      )}
      {modal === "import" && (
        <ImportModal
          catalog={catalog}
          onClose={() => setModal(null)}
          onImport={async (source) => {
            showDoc(await api<Doc>("/api/import", { source }));
            await refreshState();
            setModal(null);
          }}
        />
      )}
      {modal === "export" && doc && <ExportModal doc={doc} onClose={() => setModal(null)} />}
      {modal === "block" && <NewBlockModal onCreate={newBlock} onClose={() => setModal(null)} />}
      {renameTarget && (
        <PromptModal
          title={`Rename ${renameTarget.id}`}
          label="name"
          initial={renameTarget.name}
          help="Also renames its file in the workspace."
          submit="Rename"
          onSubmit={(name) => renameGraph(renameTarget.id, name)}
          onClose={() => setRenameTarget(null)}
        />
      )}

      <div className="toasts">
        {toasts.map((t) => (
          <div key={t.id} className={`toast ${t.kind}`}>
            {t.kind === "agent" && <span className="who who-agent">AI</span>}
            {t.kind === "python" && <span className="who who-python">Python</span>}
            {t.text}
            {t.action && (
              <button
                className="toast-action"
                onClick={() => {
                  dismiss(t.id);
                  t.action!.run();
                }}
              >
                {t.action.label}
              </button>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

function Welcome({
  onNew,
  onImport,
  onOpen,
  workspace,
}: {
  onNew: () => void;
  onImport: () => void;
  onOpen: () => void;
  workspace: string | null;
}) {
  return (
    <div className="welcome">
      <h1>Design a neural network</h1>
      <p className="muted">Build it layer by layer, start from a classic architecture, or bring one from Hugging Face.</p>
      <div className="welcome-actions">
        <button className="welcome-card" onClick={onNew}>
          <b>Start from a template</b>
          <span>MLP, LeNet-5, ResNet, GPT, Llama… or a blank canvas</span>
        </button>
        <button className="welcome-card" onClick={onImport}>
          <b>Import from Hugging Face</b>
          <span>Paste a model link; only metadata is read</span>
        </button>
        <button className="welcome-card" onClick={onOpen}>
          <b>Open a design file</b>
          <span>A .json saved from NN Designer, or drop one anywhere</span>
        </button>
      </div>
      {workspace && <p className="muted small">Graphs are saved automatically in {workspace}</p>}
      <p className="muted small">
        Working with a coding agent? Connect it with{" "}
        <code>claude mcp add --transport http nn-designer {window.location.origin}/mcp</code> and its edits appear here
        live.
      </p>
    </div>
  );
}
