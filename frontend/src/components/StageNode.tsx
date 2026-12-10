import { memo } from "react";
import { Handle, Position, type Node, type NodeProps } from "@xyflow/react";

/** The parts of a language model's stack that are not layers: the tokenizer
 * before the input, sampling and training after the logits. */
export type Stage = "tokenizer" | "generate" | "train";

export type StageData = {
  stage: Stage;
  kicker: string;
  title: string;
  sub: string;
  tone?: "ok" | "warn" | "busy";
};
export type StageNodeType = Node<StageData, "stage">;

function StageNodeView({ data, selected }: NodeProps<StageNodeType>) {
  const top = data.stage !== "tokenizer";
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
