import { useEffect, useState } from "react";
import type { OpParam } from "../types";

function toText(v: unknown): string {
  if (v === undefined || v === null) return "";
  if (Array.isArray(v)) return v.join(", ");
  return String(v);
}

/** Parse what the user typed; null resets the parameter to its default. */
function parse(p: OpParam, text: string): unknown {
  const t = text.trim();
  if (t === "") return null;
  const int = (s: string) => {
    if (!/^-?\d+$/.test(s)) throw new Error(`${p.name} must be a whole number`);
    return Number(s);
  };
  switch (p.kind) {
    case "int":
      return int(t);
    case "float": {
      const n = Number(t);
      if (!Number.isFinite(n)) throw new Error(`${p.name} must be a number`);
      return n;
    }
    case "padding":
      if (t === "same") return "same";
    // falls through
    case "pair": {
      const parts = t.split(/[,x×\s]+/).filter(Boolean);
      if (parts.length === 1) return int(parts[0]);
      if (parts.length === 2) return parts.map(int);
      throw new Error(`${p.name} is one number or two, like 3 or 3, 5`);
    }
    case "shape":
      return t
        .replace(/^\[|\]$/g, "")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean)
        .map((s) => (/^\d+$/.test(s) ? Number(s) : s));
    default:
      return t;
  }
}

interface Props {
  param: OpParam;
  value: unknown;
  names?: string[]; // choices for name-valued params (blocks, embeddings)
  onCommit: (v: unknown) => void;
  onError: (msg: string) => void;
}

export function ParamField({ param, value, names, onCommit, onError }: Props) {
  const shown = toText(value);
  const [text, setText] = useState(shown);
  useEffect(() => setText(shown), [shown]);
  const effective = value ?? param.default;

  const commit = () => {
    if (text === shown) return;
    try {
      onCommit(parse(param, text));
    } catch (e) {
      onError((e as Error).message);
      setText(shown);
    }
  };

  let control;
  if (param.kind === "bool") {
    control = <input type="checkbox" checked={Boolean(effective)} onChange={(e) => onCommit(e.target.checked)} />;
  } else if (param.kind === "choice") {
    control = (
      <select value={String(effective)} onChange={(e) => onCommit(e.target.value)}>
        {param.choices.map((c) => (
          <option key={String(c)} value={String(c)}>
            {String(c)}
          </option>
        ))}
      </select>
    );
  } else if (param.kind === "name" && names) {
    control = (
      <select value={value ? String(value) : ""} onChange={(e) => onCommit(e.target.value || null)}>
        {!param.required && <option value="">none</option>}
        {param.required && !value && <option value="">choose…</option>}
        {names.map((n) => (
          <option key={n} value={n}>
            {n}
          </option>
        ))}
      </select>
    );
  } else {
    control = (
      <input
        value={text}
        placeholder={param.required ? "required" : toText(param.default) || "none"}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === "Enter") (e.target as HTMLInputElement).blur();
          if (e.key === "Escape") setText(shown);
        }}
      />
    );
  }

  return (
    <label className={`field ${param.kind === "bool" ? "field-inline" : ""}`} title={param.doc}>
      <span className="field-name">
        {param.name}
        {param.required && <span className="req">*</span>}
      </span>
      {control}
      <span className="field-doc">{param.doc}</span>
    </label>
  );
}
