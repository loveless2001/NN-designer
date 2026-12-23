import { useEffect, useRef, useState, type ReactNode } from "react";
import { api } from "../api";
import { humanCount, timeText } from "../format";
import type { Catalog, Doc, LogEntry, TreeNode } from "../types";

export function Activity({ log }: { log: LogEntry[] }) {
  return (
    <div className="activity">
      <h4>Activity</h4>
      <ol>
        {[...log].reverse().slice(0, 60).map((c, i) => (
          <li key={`${c.ts}-${i}`}>
            <span className={`who who-${c.author}`}>{c.author === "agent" ? "AI" : c.author === "python" ? "Python" : c.author}</span>
            <span className="what">{c.summary}</span>
            <span className="when">{timeText(c.ts)}</span>
          </li>
        ))}
      </ol>
    </div>
  );
}

export function Modal({ title, onClose, children, wide }: { title: string; onClose: () => void; children: ReactNode; wide?: boolean | "full" }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div className="modal-backdrop" onMouseDown={onClose}>
      <div className={`modal ${wide ? "wide" : ""} ${wide === "full" ? "full" : ""}`} onMouseDown={(e) => e.stopPropagation()}>
        <header>
          <h3>{title}</h3>
          <button className="icon-btn" onClick={onClose} aria-label="Close">
            ✕
          </button>
        </header>
        {children}
      </div>
    </div>
  );
}

export function NewGraphModal({
  catalog,
  onCreate,
  onClose,
}: {
  catalog: Catalog;
  onCreate: (body: { template?: string; preset?: string; name?: string }) => Promise<void>;
  onClose: () => void;
}) {
  const [choice, setChoice] = useState<string>("");
  const [presets, setPresets] = useState<Record<string, string>>({});
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const create = async () => {
    setBusy(true);
    try {
      await onCreate({
        template: choice || undefined,
        preset: choice ? presets[choice] || undefined : undefined,
        name: name.trim() || undefined,
      });
    } finally {
      setBusy(false);
    }
  };
  return (
    <Modal title="New graph" onClose={onClose} wide>
      <div className="template-grid">
        <button className={`template-card ${choice === "" ? "chosen" : ""}`} onClick={() => setChoice("")}>
          <b>Blank</b>
          <span className="muted">Start from an empty canvas.</span>
        </button>
        {catalog.templates.map((t) => (
          <button
            key={t.id}
            className={`template-card ${choice === t.id ? "chosen" : ""}`}
            onClick={() => setChoice(t.id)}
          >
            <b>{t.name}</b>
            <span className="task">{t.task}</span>
            <span className="muted">{t.description}</span>
            {t.presets.length > 0 && (
              <select
                value={presets[t.id] ?? t.presets[0]}
                onClick={(e) => e.stopPropagation()}
                onChange={(e) => {
                  setPresets({ ...presets, [t.id]: e.target.value });
                  setChoice(t.id);
                }}
              >
                {t.presets.map((p) => (
                  <option key={p}>{p}</option>
                ))}
              </select>
            )}
          </button>
        ))}
      </div>
      <footer>
        <input placeholder="Name (optional)" value={name} onChange={(e) => setName(e.target.value)} />
        <button className="btn primary" disabled={busy} onClick={create}>
          Create
        </button>
      </footer>
    </Modal>
  );
}

export function ImportModal({
  catalog,
  onImport,
  onClose,
}: {
  catalog: Catalog;
  onImport: (source: string) => Promise<void>;
  onClose: () => void;
}) {
  const [source, setSource] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const run = async (s = source) => {
    if (!s.trim()) return;
    setBusy(true);
    setError(null);
    try {
      await onImport(s.trim());
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Modal title="Import from Hugging Face" onClose={onClose}>
      <p className="muted">
        Paste a model link or repo id. Only the model card, config and weight headers are read; no weights are
        downloaded.
      </p>
      <div className="row">
        <input
          autoFocus
          placeholder="https://huggingface.co/HuggingFaceTB/SmolLM2-135M"
          value={source}
          onChange={(e) => setSource(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && run()}
        />
        <button className="btn primary" disabled={busy || !source.trim()} onClick={() => run()}>
          {busy ? "Reading…" : "Import"}
        </button>
      </div>
      {error && <div className="callout error">{error}</div>}
      <h4>Known to work well</h4>
      <ul className="featured">
        {catalog.featured.map((f) => (
          <li key={f.repo}>
            <button className="link" disabled={busy} onClick={() => (setSource(f.repo), run(f.repo))}>
              {f.repo}
            </button>
            <span className="muted"> {f.note}</span>
          </li>
        ))}
      </ul>
    </Modal>
  );
}

export function ExportModal({ doc, onClose }: { doc: Doc; onClose: () => void }) {
  const [code, setCode] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    api<{ code: string }>(`/api/graphs/${doc.id}/code`)
      .then((r) => setCode(r.code))
      .catch((e: Error) => setError(e.message));
  }, [doc.id]);
  const filename = `${doc.id.replace(/-/g, "_")}.py`;
  const download = () => {
    const url = URL.createObjectURL(new Blob([code ?? ""], { type: "text/x-python" }));
    const a = Object.assign(document.createElement("a"), { href: url, download: filename });
    a.click();
    URL.revokeObjectURL(url);
  };
  return (
    <Modal title={`PyTorch code: ${filename}`} onClose={onClose} wide>
      {error && <div className="callout error">{error}</div>}
      {code && <pre className="code">{code}</pre>}
      <footer>
        <span className="muted small">Self-contained: needs only torch.</span>
        <button
          className="btn"
          disabled={!code}
          onClick={() => {
            navigator.clipboard.writeText(code ?? "");
            setCopied(true);
          }}
        >
          {copied ? "Copied" : "Copy"}
        </button>
        <button className="btn primary" disabled={!code} onClick={download}>
          Download
        </button>
      </footer>
    </Modal>
  );
}

function TreeRow({ node, depth }: { node: TreeNode; depth: number }) {
  const [open, setOpen] = useState(depth < 3);
  const kids = node.children ?? [];
  const repeat = node.repeat ?? 1;
  return (
    <li>
      <div className="tree-row" style={{ paddingLeft: depth * 16 }}>
        <button className="tree-toggle" disabled={!kids.length} onClick={() => setOpen(!open)}>
          {kids.length ? (open ? "▾" : "▸") : "·"}
        </button>
        <span className="tree-name">{node.name}</span>
        {repeat > 1 && <span className="repeat-chip">×{repeat}</span>}
        {node.kind && <span className="tree-kind">{node.kind}</span>}
        <span className="tree-count">
          {humanCount(node.params_each ?? node.params)}
          {repeat > 1 ? " each" : ""}
        </span>
      </div>
      {open && kids.length > 0 && (
        <ul>
          {kids.map((k) => (
            <TreeRow key={k.name} node={k} depth={depth + 1} />
          ))}
        </ul>
      )}
    </li>
  );
}

export function StructureView({ doc }: { doc: Doc }) {
  const card = doc.info.card;
  return (
    <div className="structure">
      <div className="structure-head">
        <h2>{card?.repo_id ?? doc.id}</h2>
        <p className="muted">
          Read-only module tree from the checkpoint's tensor names. This architecture isn't mapped to editable layers
          yet.
        </p>
        {doc.info.notes?.map((n) => (
          <div key={n} className="callout info">
            {n}
          </div>
        ))}
      </div>
      {doc.structure && (
        <ul className="tree">
          <TreeRow node={doc.structure} depth={0} />
        </ul>
      )}
    </div>
  );
}

export function NewBlockModal({
  onCreate,
  onClose,
}: {
  onCreate: (name: string, inputs: number) => Promise<boolean>;
  onClose: () => void;
}) {
  const [name, setName] = useState("");
  const [inputs, setInputs] = useState(1);
  const valid = /^[A-Za-z_][A-Za-z0-9_]*$/.test(name.trim());
  const create = async () => {
    if (valid && (await onCreate(name.trim(), inputs))) onClose();
  };
  return (
    <Modal title="New block" onClose={onClose}>
      <p className="muted">
        A block is a reusable sub-graph, like an nn.Module class. Build it once, then call it from the graph as many
        times as you like (a repeat count stacks copies, as in a Transformer).
      </p>
      <label className="field">
        <span className="field-name">name</span>
        <input
          autoFocus
          placeholder="ResidualBlock"
          value={name}
          onChange={(e) => setName(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && create()}
        />
        <span className="field-doc">Letters, digits and underscores; becomes the class name.</span>
      </label>
      <label className="field">
        <span className="field-name">inputs</span>
        <select value={inputs} onChange={(e) => setInputs(Number(e.target.value))}>
          {[1, 2, 3, 4].map((n) => (
            <option key={n} value={n}>
              {n}
            </option>
          ))}
        </select>
        <span className="field-doc">How many tensors the block takes.</span>
      </label>
      <footer>
        <button className="btn" onClick={onClose}>
          Cancel
        </button>
        <button className="btn primary" disabled={!valid} onClick={create}>
          Create and open
        </button>
      </footer>
    </Modal>
  );
}

export function PromptModal({
  title,
  label,
  initial,
  help,
  submit,
  onSubmit,
  onClose,
}: {
  title: string;
  label: string;
  initial: string;
  help?: string;
  submit: string;
  onSubmit: (value: string) => Promise<boolean>;
  onClose: () => void;
}) {
  const [value, setValue] = useState(initial);
  const [busy, setBusy] = useState(false);
  const go = async () => {
    if (!value.trim() || busy) return;
    setBusy(true);
    try {
      if (await onSubmit(value.trim())) onClose();
    } finally {
      setBusy(false);
    }
  };
  return (
    <Modal title={title} onClose={onClose}>
      <label className="field">
        <span className="field-name">{label}</span>
        <input
          autoFocus
          value={value}
          onFocus={(e) => e.target.select()}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && go()}
        />
        {help && <span className="field-doc">{help}</span>}
      </label>
      <footer>
        <button className="btn" onClick={onClose}>
          Cancel
        </button>
        <button className="btn primary" disabled={!value.trim() || busy} onClick={go}>
          {submit}
        </button>
      </footer>
    </Modal>
  );
}

export interface MenuItem {
  label: string;
  run: () => void;
  danger?: boolean;
}

/** A small dropdown that closes on outside clicks and Escape. */
export function Menu({ items, note, title }: { items: MenuItem[]; note?: string; title: string }) {
  const [open, setOpen] = useState(false);
  const wrap = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const away = (e: MouseEvent) => !wrap.current?.contains(e.target as Node) && setOpen(false);
    const esc = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("mousedown", away);
    window.addEventListener("keydown", esc);
    return () => {
      window.removeEventListener("mousedown", away);
      window.removeEventListener("keydown", esc);
    };
  }, [open]);
  return (
    <div className="menu-wrap" ref={wrap}>
      <button className="btn icon" title={title} aria-label={title} aria-expanded={open} onClick={() => setOpen(!open)}>
        ⋯
      </button>
      {open && (
        <div className="menu" role="menu">
          {items.map((it) => (
            <button
              key={it.label}
              role="menuitem"
              className={it.danger ? "danger" : ""}
              onClick={() => {
                setOpen(false);
                it.run();
              }}
            >
              {it.label}
            </button>
          ))}
          {note && <div className="menu-note">{note}</div>}
        </div>
      )}
    </div>
  );
}
