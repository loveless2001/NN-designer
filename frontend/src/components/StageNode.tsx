import { memo } from "react";
import { Handle, Position, type Node, type NodeProps } from "@xyflow/react";

/** The parts of a model's stack that are not layers: the tokenizer (or the
 * pictures) before the input, sampling (or prediction) and training after the
 * output. */
export type Stage = "tokenizer" | "generate" | "train" | "data" | "predict";

export type StageData = {
  stage: Stage;
  kicker: string;
  title: string;
  sub: string;
  tone?: "ok" | "warn" | "busy";
};
export type StageNodeType = Node<StageData, "stage">;

function StageNodeView({ data, selected }: NodeProps<StageNodeType>) {
  const top = data.stage !== "tokenizer" && data.stage !== "data";
  return (
    <div className={`stage-card ${data.stage} ${selected ? "selected" : ""} ${data.tone ?? ""}`}>
      {top && <Handle type="target" position={Position.Top} isConnectable={false} />}
      <div className="stage-kicker">{data.kicker}</div>
      <div className="stage-title">{data.title}</div>
      <div className="stage-sub">{data.sub}</div>
      {!top && <Handle type="source" position={Position.Bottom} isConnectable={false} />}
    </div>
  );
}

export const StageNode = memo(StageNodeView);
