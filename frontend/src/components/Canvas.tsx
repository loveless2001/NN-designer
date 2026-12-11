import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from "react";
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
import type { Catalog, Graph, Inference, RunInfo, StackInfo } from "../types";
import { LayerNode, type LayerNodeType } from "./LayerNode";
import { StageNode, type Stage, type StageData, type StageNodeType } from "./StageNode";
import { InfoOverlay, LayerInfo, StageInfo } from "./InfoCard";
import { labelShift, SideLabelEdge } from "./SideLabelEdge";

const nodeTypes = { layer: LayerNode, stage: StageNode };
const edgeTypes = { side: SideLabelEdge };
type AnyNode = LayerNodeType | StageNodeType;
const isStage = (id: string) => id.startsWith("@");

/** The stack around a model: a card above its input (tokenizer, pictures) and
 * two below its output (generate or predict, and train), with edge labels. */
export interface StageSpec {
  input: string;
  output: string;
  before: StageData;
  predict: StageData;
  train: StageData;
  labels: [string, string, string];
}

const cardOf = (s: StageSpec, stage: Stage) => [s.before, s.predict, s.train].find((c) => c.stage === stage);

export interface CanvasProps {
  graph: Graph;
  inference?: Inference;
  catalog: Catalog;
  selected: string | null;
  flash: Set<string>;
  viewKey: string;
  stages?: StageSpec | null;
  docId: string;
  block: string | null;
  stack?: StackInfo | null;
  run?: RunInfo | null;
  onSelect: (id: string | null) => void;
  onConnect: (src: string, dst: string, replace: boolean) => void;
  onDelete: (targets: string[]) => void;
  onLayout: (positions: Record<string, [number, number]>) => void;
  onOpenBlock: (name: string) => void;
  onDropOp: (op: string, pos: [number, number]) => void;
}

export function Canvas(props: CanvasProps) {
  const { graph, inference, catalog, selected, flash, viewKey, stages } = props;
  const rf = useReactFlow<AnyNode, Edge>();
  const [nodes, setNodes, onNodesChange] = useNodesState<AnyNode>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([]);
  const specs = useMemo(() => Object.fromEntries(catalog.ops.map((o) => [o.name, o])), [catalog]);
  // Stage cards move with the input/output layers; their text updates on its own (training ticks often).
  const stagesRef = useRef(stages);
  stagesRef.current = stages;
  const stageKey = stages ? `${stages.input}|${stages.output}|${stages.before.stage}` : "";
  const opOf = useCallback((id: string) => graph.nodes.find((n) => n.id === id)?.op ?? "", [graph]);

  // Rebuild the flow whenever the design changes.
  useEffect(() => {
    const pos = layoutPositions(graph);
    const outputs = new Set(inference?.outputs ?? []);
    const extra: StageNodeType[] = [];
    const extraEdges: Edge[] = [];
    const stages = stagesRef.current;
    if (stages && pos[stages.input] && pos[stages.output]) {
      const inp = pos[stages.input];
      const out = pos[stages.output];
      const stageNode = (id: string, data: StageData, x: number, y: number): StageNodeType => ({
        id,
        type: "stage",
        position: { x, y },
        data,
        draggable: false,
        deletable: false,
        connectable: false,
        selected: id === selected,
      });
      const [b, p, t] = [stages.before, stages.predict, stages.train].map((c) => `@${c.stage}`);
      extra.push(
        stageNode(b, stages.before, inp.x, inp.y - 128),
        stageNode(p, stages.predict, out.x - NODE_W / 2 - 16, out.y + 140),
        stageNode(t, stages.train, out.x + NODE_W / 2 + 16, out.y + 140),
      );
      const dashed = (id: string, source: string, target: string, label: string): Edge => ({
        id,
        source,
        target,
        label,
        selectable: false,
        deletable: false,
        labelStyle: { fontSize: 10, fill: "#64748b" },
        labelBgStyle: { fill: "#fff", fillOpacity: 0.92 },
        labelBgPadding: [5, 2] as [number, number],
        labelBgBorderRadius: 4,
        style: { stroke: "#94a3b8", strokeWidth: 1.4, strokeDasharray: "5 4" },
      });
      extraEdges.push(
        dashed("@e-before", b, stages.input, stages.labels[0]),
        dashed("@e-predict", stages.output, p, stages.labels[1]),
        dashed("@e-train", stages.output, t, stages.labels[2]),
      );
    }
    setNodes([
      ...extra,
      ...graph.nodes.map((n) => ({
        id: n.id,
        type: "layer" as const,
        position: pos[n.id],
        selected: n.id === selected,
        data: {
          node: n,
          info: inference?.nodes[n.id],
          warning: inference?.warnings.find((w) => w.startsWith(`${n.id}: `))?.slice(n.id.length + 2),
          spec: specs[n.op],
          isOutput: outputs.has(n.id),
          flash: flash.has(n.id),
        },
      })),
    ]);
    setEdges([
      ...extraEdges,
      ...graph.edges.map((e) => {
        const info = inference?.nodes[e.src];
        const shape = info?.out ? shapeText(info.out, info.dtype) : undefined;
        const multi = (specs[opOf(e.dst)]?.inputs[1] ?? 1) !== 1;
        const dst = graph.nodes.find((n) => n.id === e.dst);
        const passes =
          dst?.op === "Block" &&
          (dst.params.shared === true || Number(dst.params.repeat ?? 1) > 1) &&
          graph.edges.some((o) => o.dst === e.dst && o.port > 0);
        // Into a repeated block, the first input is the state each pass hands on; the rest are re-read every pass
        const role =
          dst?.op === "Experts"
            ? e.port === 0
              ? "tokens"
              : "router scores"
            : passes
              ? e.port === 0
                ? "carried"
                : "every pass"
              : multi
                ? `in ${e.port}`
                : null;
        const color = CATEGORY_COLORS[specs[opOf(e.src)]?.category ?? "shape"];
        const label = shape && role ? `${role} · ${shape}` : shape;
        const shift = label ? labelShift(pos, e.src, e.dst, label) : 0;
        return {
          id: `${e.src}->${e.dst}#${e.port}`,
          type: shift ? "side" : undefined,
          source: e.src,
          target: e.dst,
          data: { src: e.src, dst: e.dst, shift },
          label,
          labelStyle: { fontFamily: "var(--mono)", fontSize: 10, fill: "#475569" },
          labelBgStyle: { fill: "#fff", fillOpacity: 0.92 },
          labelBgPadding: [5, 2] as [number, number],
          labelBgBorderRadius: 4,
          style: { stroke: info?.out ? color : "#cbd5e1", strokeWidth: 1.6, strokeOpacity: 0.7,
                   strokeDasharray: info?.out ? undefined : "4 4" },
        };
      }),
    ]);
  }, [graph, inference, flash, specs, opOf, setNodes, setEdges, stageKey]);

  useEffect(() => {
    if (!stages) return;
    setNodes((ns) => ns.map((n) => (n.type === "stage" ? { ...n, data: cardOf(stages, n.data.stage) ?? n.data } : n)));
  }, [stages, setNodes]);

  // The info card: opened by a click on a node, never by a drag.
  const [infoId, setInfoId] = useState<string | null>(null);
  const dragEnded = useRef(0);
  const closeInfo = useCallback(() => setInfoId(null), []);
  useEffect(() => setInfoId(null), [viewKey]);
  useEffect(() => {
    if (infoId && selected !== infoId) setInfoId(null);
  }, [selected, infoId]);
  const infoContent = (() => {
    if (!infoId) return null;
    if (isStage(infoId)) {
      return (props.stack?.lm || props.stack?.image) && stages ? (
        <StageInfo stage={infoId.slice(1) as Stage} docId={props.docId} stack={props.stack} run={props.run ?? null} />
      ) : null;
    }
    const node = graph.nodes.find((n) => n.id === infoId);
    if (!node) return null;
    return (
      <LayerInfo
        key={`${props.docId}/${props.block}/${infoId}`}
        docId={props.docId}
        block={props.block}
        node={node}
        info={inference?.nodes[infoId]}
        spec={specs[node.op]}
        stack={props.stack}
      />
    );
  })();

  // Keep the canvas selection in step with the app's.
  useEffect(() => {
    setNodes((ns) => ns.map((n) => (n.selected === (n.id === selected) ? n : { ...n, selected: n.id === selected })));
  }, [selected, setNodes]);

  // Frame the graph when switching graphs or entering a block. A tall graph is shown
  // from the top at a readable zoom rather than shrunk until nothing can be read.
  const wrap = useRef<HTMLDivElement>(null);
  const empty = graph.nodes.length === 0; // re-frame when the first layer arrives
  const hasStages = stageKey !== ""; // ... and when the stack's cards appear around the graph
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
  }, [viewKey, empty, hasStages, rf]);

  const isValidConnection = useCallback(
    (c: Edge | Connection) =>
      c.source !== c.target && !isStage(c.source) && !isStage(c.target) && opOf(c.target) !== "Input",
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
    <ReactFlow<AnyNode, Edge>
      nodes={nodes}
      edges={edges}
      nodeTypes={nodeTypes}
      edgeTypes={edgeTypes}
      onNodesChange={onNodesChange}
      onEdgesChange={onEdgesChange}
      onConnect={onConnect}
      isValidConnection={isValidConnection}
      // The app owns the selection: React Flow's own selection callback lags behind the
      // nodes we pass in, and echoing it back ping-pongs between old and new selections.
      onNodeClick={(_, n) => {
        props.onSelect(n.id);
        if (Date.now() - dragEnded.current < 250) return; // the click that ends a drag
        setInfoId((cur) => (cur === n.id ? null : n.id));
      }}
      onNodeDragStart={(_, n) => {
        setInfoId(null);
        props.onSelect(n.id);
      }}
      onPaneClick={() => {
        setInfoId(null);
        props.onSelect(null);
      }}
      onNodeDoubleClick={(_, n) => {
        setInfoId(null);
        if (n.type === "layer" && (n.data.node.op === "Block" || n.data.node.op === "Experts") && n.data.node.params.block)
          props.onOpenBlock(String(n.data.node.params.block));
      }}
      onNodeDragStop={() => {
        dragEnded.current = Date.now();
        const all = rf.getNodes().filter((n) => !isStage(n.id));
        props.onLayout(Object.fromEntries(all.map((n) => [n.id, [Math.round(n.position.x), Math.round(n.position.y)]])));
      }}
      onDelete={({ nodes: ns, edges: es }) => {
        const layers = ns.filter((n) => !isStage(n.id));
        const gone = new Set(layers.map((n) => n.id));
        const targets = [
          ...layers.map((n) => n.id),
          ...es
            .filter((e) => !isStage(e.id) && !gone.has(e.source) && !gone.has(e.target))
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
        nodeColor={(n) =>
          n.type === "stage" ? "#cbd5e1" : (CATEGORY_COLORS[(n as LayerNodeType).data.spec?.category ?? "shape"] ?? "#94a3b8")
        }
        maskColor="rgba(241,245,249,0.7)"
      />
      {infoId && infoContent && (
        <InfoOverlay id={infoId} container={wrap.current} onClose={closeInfo}>
          {infoContent}
        </InfoOverlay>
      )}
    </ReactFlow>
    </div>
  );
}
