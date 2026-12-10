import type { LoopInfo } from "../types";

export type Passes = Record<string, number>;

/** Only the loops set away from their training pass count: what the server needs. */
export function changedPasses(loops: LoopInfo[] | undefined, passes: Passes): Passes | null {
  const out: Passes = {};
  for (const l of loops ?? []) if (passes[l.id] && passes[l.id] !== l.passes) out[l.id] = passes[l.id];
  return Object.keys(out).length ? out : null;
}

/** A slider per looped block: run it more or fewer times than it trained with. */
export function LoopPasses({
  loops,
  value,
  onChange,
}: {
  loops: LoopInfo[] | undefined;
  value: Passes;
  onChange: (v: Passes) => void;
}) {
  if (!loops?.length) return null;
  return (
    <>
      {loops.map((l) => {
        const n = value[l.id] ?? l.passes;
        const max = Math.min(64, Math.max(16, l.passes * 3));
        return (
          <label className="field" key={l.id}>
            <span className="field-name">
              ↻ {l.id} passes {n}
            </span>
            <input
              type="range"
              min={1}
              max={max}
              step={1}
              value={n}
              onChange={(e) => onChange({ ...value, [l.id]: Number(e.target.value) })}
            />
            <span className="field-doc">
              {n === l.passes
                ? `as in training: the shared ${l.block} runs ${l.passes} times`
                : n > l.passes
                  ? `${n - l.passes} more than in training: more compute for every token`
                  : `${l.passes - n} fewer than in training`}
            </span>
          </label>
        );
      })}
    </>
  );
}
