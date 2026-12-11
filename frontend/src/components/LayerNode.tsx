import { memo, type CSSProperties } from "react";
import { Handle, Position, type Node, type NodeProps } from "@xyflow/react";
import { CATEGORY_COLORS, fullCount, humanCount, paramSummary, shapeText } from "../format";
import type { GNode, NodeInfo, OpSpec } from "../types";

export type LayerData = {
  node: GNode;
  info?: NodeInfo;
  spec?: OpSpec;
  isOutput: boolean;
  flash: boolean;
  /** the graph's warning about this layer, without the "id: " prefix */
  warning?: string;
};
export type LayerNodeType = Node<LayerData, "layer">;

function LayerNodeView({ data, selected }: NodeProps<LayerNodeType>) {
  const { node, info, spec, isOutput, flash, warning } = data;
  const color = CATEGORY_COLORS[spec?.category ?? "shape"] ?? "#64748b";
  const isInput = node.op === "Input";
  const isExperts = node.op === "Experts";
  const isBlock = node.op === "Block" || isExperts;
  const experts = Number(node.params.num_experts ?? 8);
  const topK = Number(node.params.top_k ?? 2);
  const repeat = Number(node.params.repeat ?? 1);
  const looped = isBlock && node.params.shared === true;
  const classes = ["layer", selected && "selected", info?.error ? "has-error" : warning && "has-warning", flash && "flash", isBlock && "is-block", looped && "is-loop"]
    .filter(Boolean)
    .join(" ");

  return (
    <div className={classes} style={{ "--c": color } as CSSProperties}>
      {isInput ? (
        // Only the tokenizer's dashed edge arrives here; nothing can be connected into an Input.
        <Handle type="target" position={Position.Top} isConnectable={false} className="hidden-handle" />
      ) : (
        <Handle type="target" position={Position.Top} />
      )}
      <div className="layer-head">
        <span className="layer-op">{node.op}</span>
        {info && info.params > 0 && (
          <span className="layer-count" title={`${fullCount(info.params)} parameters`}>
            {humanCount(info.params)}
          </span>
        )}
        {info?.tied_to && <span className="layer-count" title={`weights shared with ${info.tied_to}`}>tied</span>}
      </div>
      <div className="layer-id">{node.id}</div>
      <div className="layer-sub">{paramSummary(node) || spec?.summary}</div>
      {isOutput && info?.out && <div className="layer-out">output {shapeText(info.out, info.dtype)}</div>}
      {info?.error ? (
        <div className="layer-error" title={info.error}>
          {info.error}
        </div>
      ) : (
        warning && (
          <div className="layer-warning" title={warning}>
            {warning}
          </div>
        )
      )}
      {isExperts ? (
        <div className="repeat-badge" title={`${experts} experts, each with its own weights; each token runs ${topK}`}>
          {topK} of {experts}
        </div>
      ) : looped ? (
        <div className="repeat-badge loop" title={`one set of weights, run ${repeat} times`}>
          ↻ {repeat}
        </div>
      ) : (
        isBlock && repeat > 1 && (
          <div className="repeat-badge" title={`${repeat} copies, each with its own weights`}>
            ×{repeat}
          </div>
        )
      )}
      <Handle type="source" position={Position.Bottom} />
    </div>
  );
}

export const LayerNode = memo(LayerNodeView);
