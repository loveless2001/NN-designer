import { BaseEdge, getBezierPath, type Edge, type EdgeProps } from "@xyflow/react";
import { NODE_W } from "../layout";

const NODE_TALL = 72; // a layer card's usual height on the canvas
const GAP = 6;

type Box = { x: number; y: number; w: number; h: number };
const hits = (a: Box, b: Box) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

/**
 * How far to move an edge's label sideways so it does not sit on a layer.
 * An edge that skips layers (a residual, what a loop carries) runs past them,
 * and its label, at the middle of the line, would land on one of them.
 * Returns 0 when the middle is clear, or when no side is.
 */
export function labelShift(
  pos: Record<string, { x: number; y: number }>,
  src: string,
  dst: string,
  label: string,
): number {
  const s = pos[src];
  const t = pos[dst];
  if (!s || !t) return 0;
  const w = label.length * 6.1 + 12; // 10px monospace, plus the background's padding
  const h = 16;
  const mx = (s.x + t.x) / 2 + NODE_W / 2;
  const my = (s.y + NODE_TALL + t.y) / 2;
  const others = Object.entries(pos)
    .filter(([id]) => id !== src && id !== dst)
    .map(([, p]) => ({ x: p.x, y: p.y, w: NODE_W, h: NODE_TALL }));
  const at = (cx: number): Box => ({ x: cx - w / 2, y: my - h / 2, w, h });
  const blocked = others.filter((o) => hits(at(mx), o));
  if (!blocked.length) return 0;
  // Just clear of what is in the way, on whichever side is nearer and free
  const left = Math.min(...blocked.map((o) => o.x)) - GAP - w / 2;
  const right = Math.max(...blocked.map((o) => o.x + o.w)) + GAP + w / 2;
  const free = [left, right].filter((cx) => !others.some((o) => hits(at(cx), o)));
  if (!free.length) return 0;
  const best = free.reduce((a, b) => (Math.abs(a - mx) <= Math.abs(b - mx) ? a : b));
  return best - mx;
}

export type SideLabelEdgeType = Edge<{ src: string; dst: string; shift: number }, "side">;

/** The usual curved edge, with its label moved sideways by data.shift. */
export function SideLabelEdge(props: EdgeProps<SideLabelEdgeType>) {
  const [path, labelX, labelY] = getBezierPath(props);
  return (
    <BaseEdge
      id={props.id}
      path={path}
      labelX={labelX + (props.data?.shift ?? 0)}
      labelY={labelY}
      label={props.label}
      labelStyle={props.labelStyle}
      labelShowBg={props.labelShowBg}
      labelBgStyle={props.labelBgStyle}
      labelBgPadding={props.labelBgPadding}
      labelBgBorderRadius={props.labelBgBorderRadius}
      style={props.style}
      markerStart={props.markerStart}
      markerEnd={props.markerEnd}
      interactionWidth={props.interactionWidth}
    />
  );
}
