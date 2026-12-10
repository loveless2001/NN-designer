import { useCallback, useEffect, useMemo, useRef, type DragEvent } from "react";
import {
  Background,
  BackgroundVariant,
  Controls,
  MiniMap,
  ReactFlow,
  useEdgesState,
  useNodesState,
  useReactFlow,
  type Connection,
  type Edge,
} from "@xyflow/react";
import { CATEGORY_COLORS, shapeText } from "../format";
import { layoutPositions, NODE_W } from "../layout";
import type { Catalog, Graph, Inference } from "../types";
import { LayerNode, type LayerNodeType } from "./LayerNode";

const nodeTypes = { layer: LayerNode };

export interface CanvasProps {
  graph: Graph;
  inference?: Inference;
  catalog: Catalog;
  selected: string | null;
  flash: Set<string>;
  viewKey: string;
  onSelect: (id: string | null) => void;
  onConnect: (src: string, dst: string, replace: boolean) => void;
  onDelete: (targets: string[]) => void;
  onLayout: (positions: Record<string, [number, number]>) => void;
  onOpenBlock: (name: string) => void;
  onDropOp: (op: string, pos: [number, number]) => void;
}

export function Canvas(props: CanvasProps) {
  const { graph, inference, catalog, selected, flash, viewKey } = props;
  const rf = useReactFlow<LayerNodeType, Edge>();
  const [nodes, setNodes, onNodesChange] = useNodesState<LayerNodeType>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([]);
  const specs = useMemo(() => Object.fromEntries(catalog.ops.map((o) => [o.name, o])), [catalog]);
  const opOf = useCallback((id: string) => graph.nodes.find((n) => n.id === id)?.op ?? "", [graph]);

  // Rebuild the flow whenever the design changes.
  useEffect(() => {
    const pos = layoutPositions(graph);
    const outputs = new Set(inference?.outputs ?? []);
    setNodes(
      graph.nodes.map((n) => ({
        id: n.id,
        type: "layer" as const,
        position: pos[n.id],
        selected: n.id === selected,
        data: {
          node: n,
          info: inference?.nodes[n.id],
          spec: specs[n.op],
          isOutput: outputs.has(n.id),
          flash: flash.has(n.id),
        },
      })),
    );
    setEdges(
      graph.edges.map((e) => {
        const info = inference?.nodes[e.src];
        const shape = info?.out ? shapeText(info.out, info.dtype) : undefined;
        const multi = (specs[opOf(e.dst)]?.inputs[1] ?? 1) !== 1;
        const color = CATEGORY_COLORS[specs[opOf(e.src)]?.category ?? "shape"];
        return {
          id: `${e.src}->${e.dst}#${e.port}`,
          source: e.src,
          target: e.dst,
          data: { src: e.src, dst: e.dst },
          label: shape && multi ? `in ${e.port} · ${shape}` : shape,
          labelStyle: { fontFamily: "var(--mono)", fontSize: 10, fill: "#475569" },
          labelBgStyle: { fill: "#fff", fillOpacity: 0.92 },
          labelBgPadding: [5, 2] as [number, number],
          labelBgBorderRadius: 4,
          style: { stroke: info?.out ? color : "#cbd5e1", strokeWidth: 1.6, strokeOpacity: 0.7,
                   strokeDasharray: info?.out ? undefined : "4 4" },
        };
      }),
    );
  }, [graph, inference, flash, specs, opOf, setNodes, setEdges]);

  // Keep the canvas selection in step with the app's.
  useEffect(() => {
    setNodes((ns) => ns.map((n) => (n.selected === (n.id === selected) ? n : { ...n, selected: n.id === selected })));
  }, [selected, setNodes]);

  // Frame the graph when switching graphs or entering a block. A tall graph is shown
  // from the top at a readable zoom rather than shrunk until nothing can be read.
  const wrap = useRef<HTMLDivElement>(null);
  const empty = graph.nodes.length === 0; // re-frame when the first layer arrives
  useEffect(() => {
    const t = setTimeout(() => {
      const el = wrap.current;
      const all = rf.getNodes();
      if (!el) return;
      if (!all.length) {
        rf.setViewport({ x: el.clientWidth / 2 - NODE_W / 2, y: 60, zoom: 1 });
        return;
      }
      const b = rf.getNodesBounds(all);
      const w = el.clientWidth;
      const h = el.clientHeight;
      const pad = 56;
      const fit = Math.min((w - 2 * pad) / b.width, (h - 2 * pad) / b.height);
      const zoom = Math.max(0.8, Math.min(1, fit));
      const x = (w - b.width * zoom) / 2 - b.x * zoom;
      const y = b.height * zoom <= h - 2 * pad ? (h - b.height * zoom) / 2 - b.y * zoom : pad - b.y * zoom;
      rf.setViewport({ x, y, zoom }, { duration: 250 });
    }, 80);
    return () => clearTimeout(t);
  }, [viewKey, empty, rf]);

  const isValidConnection = useCallback(
    (c: Edge | Connection) => c.source !== c.target && opOf(c.target) !== "Input",
    [opOf],
  );

  const onConnect = useCallback(
    (c: Connection) => {
      const max = specs[opOf(c.target)]?.inputs[1];
      props.onConnect(c.source, c.target, max === 1);
    },
    [specs, opOf, props],
  );

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    const op = e.dataTransfer.getData("application/nnd-op");
    if (!op) return;
    const p = rf.screenToFlowPosition({ x: e.clientX, y: e.clientY });
    props.onDropOp(op, [p.x - NODE_W / 2, p.y - 24]);
  };

  return (
    <div className="flow" ref={wrap}>
    <ReactFlow<LayerNodeType, Edge>
      nodes={nodes}
      edges={edges}
      nodeTypes={nodeTypes}
      onNodesChange={onNodesChange}
      onEdgesChange={onEdgesChange}
      onConnect={onConnect}
      isValidConnection={isValidConnection}
      // The app owns the selection: React Flow's own selection callback lags behind the
      // nodes we pass in, and echoing it back ping-pongs between old and new selections.
      onNodeClick={(_, n) => props.onSelect(n.id)}
      onNodeDragStart={(_, n) => props.onSelect(n.id)}
      onPaneClick={() => props.onSelect(null)}
      onNodeDoubleClick={(_, n) => {
        if (n.data.node.op === "Block") props.onOpenBlock(String(n.data.node.params.block));
      }}
      onNodeDragStop={() => {
        const all = rf.getNodes();
        props.onLayout(Object.fromEntries(all.map((n) => [n.id, [Math.round(n.position.x), Math.round(n.position.y)]])));
      }}
      onDelete={({ nodes: ns, edges: es }) => {
        const gone = new Set(ns.map((n) => n.id));
        const targets = [
          ...ns.map((n) => n.id),
          ...es
            .filter((e) => !gone.has(e.source) && !gone.has(e.target))
            .map((e) => `${e.source}->${e.target}`),
        ];
        if (targets.length) props.onDelete([...new Set(targets)]);
      }}
      onDrop={onDrop}
      onDragOver={(e) => {
        e.preventDefault();
        e.dataTransfer.dropEffect = "copy";
      }}
      deleteKeyCode={["Backspace", "Delete"]}
      minZoom={0.1}
      maxZoom={2}
      proOptions={{ hideAttribution: true }}
      forceColorMode="light"
    >
      <Background variant={BackgroundVariant.Dots} gap={18} size={1.2} color="#cbd5e1" />
      <Controls showInteractive={false} position="bottom-left" />
      <MiniMap
        pannable
        zoomable
        position="bottom-right"
        nodeColor={(n) => CATEGORY_COLORS[(n as LayerNodeType).data.spec?.category ?? "shape"] ?? "#94a3b8"}
        maskColor="rgba(241,245,249,0.7)"
      />
    </ReactFlow>
    </div>
  );
}
