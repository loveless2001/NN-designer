"""Shape inference: walks the graph in order, works out every layer's output
shape, inferred constructor arguments and parameter count, and collects
errors in plain language. Counting is analytic, so it is instant even for an
imported 70B-parameter model."""
from __future__ import annotations

from dataclasses import dataclass, field

from .graph import Graph, GraphError
from .ops import ModuleCall, ParamError, ShapeError, TensorSpec, get_op, validate_params

MAX_BLOCK_DEPTH = 16


@dataclass
class NodeInfo:
    id: str
    op: str
    params: dict = field(default_factory=dict)
    inputs: list[TensorSpec] = field(default_factory=list)
    out: TensorSpec | None = None
    n_params: int = 0
    module: ModuleCall | None = None
    error: str | None = None
    inner: "Inference | None" = None  # Block nodes: the block inferred at these inputs
    tied_to: str | None = None


@dataclass
class Inference:
    graph_name: str
    order: list[str]
    nodes: dict[str, NodeInfo]
    outputs: list[str]
    errors: list[str]
    warnings: list[str]
    total_params: int

    @property
    def ok(self) -> bool:
        return not self.errors

    def output_specs(self) -> list[TensorSpec | None]:
        return [self.nodes[o].out for o in self.outputs]


def infer(graph: Graph, root: Graph | None = None, input_specs: list[TensorSpec] | None = None,
          _stack: tuple[str, ...] = ()) -> Inference:
    """Infer shapes for ``graph``. For a block definition pass the caller's
    ``input_specs`` and the ``root`` graph that holds the block definitions."""
    root = root or graph
    try:
        order = graph.topo_order()
    except GraphError as e:
        return Inference(graph.name, [], {}, [], [str(e)], [], 0)

    nodes: dict[str, NodeInfo] = {}
    errors: list[str] = []
    for nid in order:
        node = graph.nodes[nid]
        info = NodeInfo(nid, node.op)
        nodes[nid] = info
        try:
            spec = get_op(node.op)
            info.params = validate_params(spec, node.params)
            edges = graph.input_edges(nid)
            ports = [e.port for e in edges]
            if ports != list(range(len(edges))):
                raise ShapeError(f"inputs should be on ports 0..{len(edges) - 1}, found ports {ports}")
            lo, hi = spec.inputs
            if len(edges) < lo:
                need = "an input" if lo == 1 else f"at least {lo} inputs"
                raise ShapeError(f"{node.op} needs {need}; connect a layer into it")
            if hi is not None and len(edges) > hi:
                raise ShapeError(f"{node.op} takes {hi} input(s) but {len(edges)} are connected")
            sources = [nodes[e.src] for e in edges]
            if any(s.out is None for s in sources):
                continue  # the upstream layer already reported its problem
            info.inputs = [s.out for s in sources]
            if spec.kind == "input":
                info.out = _input_spec(info, input_specs)
            elif spec.kind == "block":
                _infer_block(info, root, _stack)
            else:
                r = spec.infer(info.params, info.inputs)
                info.out, info.n_params, info.module = r.out, r.params, r.module
        except (ShapeError, ParamError, GraphError) as e:
            info.error, info.out = str(e), None
            errors.append(f"{nid}: {e}")

    for info in nodes.values():
        if info.op == "Linear" and info.params.get("tie_weight") and info.out is not None:
            err = _tie(info, nodes, graph)
            if err:
                info.error = err
                errors.append(f"{info.id}: {err}")

    explicit = [n for n in order if graph.nodes[n].op == "Output"]
    if explicit:
        outputs = explicit
    else:
        outputs = [n for n in order if not graph.consumers(n) and graph.nodes[n].op != "Input"]

    warnings: list[str] = []
    live = _ancestors(graph, outputs)
    for n in order:
        if n not in live:
            what = "input is never used" if graph.nodes[n].op == "Input" else "does not reach any output"
            warnings.append(f"{n}: {what}")

    total = sum(i.n_params for i in nodes.values())
    return Inference(graph.name, order, nodes, outputs, errors, warnings, total)


def _input_spec(info: NodeInfo, input_specs: list[TensorSpec] | None) -> TensorSpec:
    if input_specs is not None:
        idx = info.params["index"]
        if idx >= len(input_specs):
            raise ShapeError(f"block input index {idx} has no matching input from the caller")
        return input_specs[idx]
    if info.params["shape"] is None:
        raise ShapeError("Input needs a shape, e.g. ['B', 3, 32, 32] for images or ['B', 'T'] for tokens")
    return TensorSpec(info.params["shape"], info.params["dtype"])


def _infer_block(info: NodeInfo, root: Graph, stack: tuple[str, ...]) -> None:
    name = info.params["block"]
    bdef = root.blocks.get(name)
    if bdef is None:
        known = ", ".join(root.blocks) or "none yet"
        raise ShapeError(f"no block named {name!r} (defined blocks: {known})")
    if name in stack:
        raise ShapeError(f"block {name!r} calls itself")
    if len(stack) >= MAX_BLOCK_DEPTH:
        raise ShapeError("blocks are nested too deeply")
    indexes = sorted(
        validate_params(get_op("Input"), n.params)["index"] for n in bdef.nodes.values() if n.op == "Input"
    )
    if indexes != list(range(len(indexes))):
        raise ShapeError(f"block {name!r} inputs must have index 0..{len(indexes) - 1}, found {indexes}")
    if len(info.inputs) != len(indexes):
        raise ShapeError(f"block {name!r} takes {len(indexes)} input(s), {len(info.inputs)} connected")
    inner = infer(bdef, root, info.inputs, stack + (name,))
    info.inner = inner  # kept even when it fails, so the block's own view can show where
    if inner.errors:
        more = f" (and {len(inner.errors) - 1} more)" if len(inner.errors) > 1 else ""
        raise ShapeError(f"inside block {name!r}: {inner.errors[0]}{more}")
    if len(inner.outputs) != 1:
        raise ShapeError(f"block {name!r} must have exactly one output, found {inner.outputs or 'none'}")
    out = inner.nodes[inner.outputs[0]].out
    repeat, shared = info.params["repeat"], info.params["shared"]
    if (repeat > 1 or shared) and out != info.inputs[0]:
        # each pass's output is the next pass's first input
        what = "a looped" if shared else "a repeated"
        raise ShapeError(f"{what} block must keep the shape of its first input, but {name!r} maps "
                         f"{info.inputs[0]} to {out}")
    copies = 1 if shared else repeat  # a loop runs one set of weights again and again
    info.out, info.n_params, info.inner = out, inner.total_params * copies, inner


def _tie(info: NodeInfo, nodes: dict[str, NodeInfo], graph: Graph) -> str | None:
    tie = info.params["tie_weight"]
    target = nodes.get(tie)
    if target is None or graph.nodes[tie].op != "Embedding":
        return f"tie_weight must name an Embedding in the same graph, got {tie!r}"
    if target.error:
        return None
    d_in, d_out = info.inputs[0].shape[-1], info.params["out_features"]
    v, d = target.params["num_embeddings"], target.params["embedding_dim"]
    if (d_out, d_in) != (v, d):
        return f"cannot share weights with {tie}: Linear {d_in}->{d_out} needs an Embedding of {d_out}x{d_in}, {tie} is {v}x{d}"
    info.n_params -= d_in * d_out
    info.tied_to = tie
    return None


def _ancestors(graph: Graph, outputs: list[str]) -> set[str]:
    seen: set[str] = set()
    stack = list(outputs)
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        stack.extend(graph.inputs_of(n))
    return seen
