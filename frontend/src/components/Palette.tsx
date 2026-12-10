import { useMemo, useState, type CSSProperties } from "react";
import { CATEGORY_COLORS, CATEGORY_LABELS } from "../format";
import type { Catalog } from "../types";

interface Props {
  catalog: Catalog;
  blocks: string[];
  currentBlock: string | null;
  hasSelection: boolean;
  onAdd: (op: string, params?: Record<string, unknown>) => void;
  onNewBlock: () => void;
  onOpenBlock: (name: string) => void;
}

export function Palette({ catalog, blocks, currentBlock, hasSelection, onAdd, onNewBlock, onOpenBlock }: Props) {
  const [query, setQuery] = useState("");
  const groups = useMemo(() => {
    const q = query.trim().toLowerCase();
    return catalog.categories
      .map((cat) => ({
        cat,
        ops: catalog.ops.filter(
          (o) =>
            o.category === cat &&
            cat !== "structure" &&
            (!q || o.name.toLowerCase().includes(q) || o.summary.toLowerCase().includes(q)),
        ),
      }))
      .filter((g) => g.ops.length);
  }, [catalog, query]);

  return (
    <aside className="palette">
      <input
        className="search"
        placeholder="Search layers…"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
      />
      <div className="palette-scroll">
        {groups.map(({ cat, ops }) => (
          <section key={cat}>
            <h4>{CATEGORY_LABELS[cat] ?? cat}</h4>
            <div className="op-grid">
              {ops.map((o) => (
                <button
                  key={o.name}
                  className="op"
                  style={{ "--c": CATEGORY_COLORS[cat] } as CSSProperties}
                  title={o.summary}
                  draggable
                  onDragStart={(e) => e.dataTransfer.setData("application/nnd-op", o.name)}
                  onClick={() => onAdd(o.name)}
                >
                  <span className="dot" />
                  {o.name}
                </button>
              ))}
            </div>
          </section>
        ))}
        <section>
          <h4>Blocks</h4>
          {blocks.length === 0 && <p className="muted small">Reusable sub-graphs, like an nn.Module.</p>}
          {blocks.map((b) => (
            <div key={b} className="block-row">
              <button
                className="op"
                style={{ "--c": CATEGORY_COLORS.structure } as CSSProperties}
                disabled={b === currentBlock}
                title={`Add a layer that calls ${b}`}
                draggable
                onDragStart={(e) => e.dataTransfer.setData("application/nnd-op", `Block:${b}`)}
                onClick={() => onAdd("Block", { block: b })}
              >
                <span className="dot" />
                {b}
              </button>
              <button className="icon-btn" title={`Open ${b}`} onClick={() => onOpenBlock(b)}>
                ↗
              </button>
            </div>
          ))}
          <button className="op new-block" onClick={onNewBlock}>
            + New block
          </button>
          {catalog.ops
            .filter((o) => o.category === "structure" && o.name !== "Block")
            .map((o) => {
              const expert = blocks.find((b) => b !== currentBlock);
              return (
                <button
                  key={o.name}
                  className="op"
                  style={{ "--c": CATEGORY_COLORS.structure } as CSSProperties}
                  disabled={!expert}
                  title={expert ? o.summary : "Make a block first: each expert is a copy of a block"}
                  onClick={() => expert && onAdd(o.name, { block: expert })}
                >
                  <span className="dot" />
                  {o.name === "Experts" ? "Experts (mixture)" : o.name}
                </button>
              );
            })}
        </section>
      </div>
      <p className="hint">
        {hasSelection ? "Click adds after the selected layer." : "Click to add, or drag onto the canvas."}
      </p>
    </aside>
  );
}
