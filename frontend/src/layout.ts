import dagre from "@dagrejs/dagre";
import type { Graph } from "./types";

export const NODE_W = 220;
export const NODE_H = 84;

export type Positions = Record<string, { x: number; y: number }>;

/**
 * Where each layer goes on the canvas. Until the user drags something, the
 * whole graph is laid out automatically top to bottom. Once positions are
 * pinned, layers added later (for example by the agent) are placed under
 * the layers that feed them.
 */
export function layoutPositions(g: Graph): Positions {
  if (!g.nodes.some((n) => n.pos)) return autoLayout(g);
  const pos: Positions = {};
  for (const n of g.nodes) if (n.pos) pos[n.id] = { x: n.pos[0], y: n.pos[1] };
  const inputsOf = (id: string) => g.edges.filter((e) => e.dst === id).map((e) => e.src);

  let remaining = g.nodes.filter((n) => !n.pos);
  for (let pass = 0; pass < 3 && remaining.length; pass++) {
    remaining = remaining.filter((n) => {
      const all = inputsOf(n.id);
      const placed = all.filter((s) => pos[s]);
      if (placed.length < all.length && pass < 2) return true; // wait for its inputs
      let x: number;
      let y: number;
      const taken = Object.values(pos);
      if (placed.length) {
        x = placed.reduce((s, id) => s + pos[id].x, 0) / placed.length;
        y = Math.max(...placed.map((id) => pos[id].y)) + NODE_H + 56;
      } else {
        x = taken.length ? Math.min(...taken.map((p) => p.x)) - NODE_W - 60 : 0;
        y = taken.length ? Math.min(...taken.map((p) => p.y)) : 0;
      }
      while (taken.some((p) => Math.abs(p.x - x) < NODE_W && Math.abs(p.y - y) < NODE_H)) x += NODE_W + 30;
      pos[n.id] = { x, y };
      return false;
    });
  }
  return pos;
}

function autoLayout(g: Graph): Positions {
  const dg = new dagre.graphlib.Graph();
  dg.setGraph({ rankdir: "TB", nodesep: 40, ranksep: 58, marginx: 20, marginy: 20 });
  dg.setDefaultEdgeLabel(() => ({}));
  for (const n of g.nodes) dg.setNode(n.id, { width: NODE_W, height: NODE_H });
  for (const e of g.edges) dg.setEdge(e.src, e.dst);
  dagre.layout(dg);
  const pos: Positions = {};
  for (const n of g.nodes) {
    const p = dg.node(n.id) as { x: number; y: number };
    pos[n.id] = { x: p.x - NODE_W / 2, y: p.y - NODE_H / 2 };
  }
  return pos;
}
