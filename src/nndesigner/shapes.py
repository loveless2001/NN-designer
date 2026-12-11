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
    softmax_output: str | None = None  # the warning when the model outputs probabilities (see _softmax_end)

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
            elif spec.kind == "experts":
                _infer_experts(info, root, _stack)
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

    softmax = None
    if input_specs is None:  # the model itself, not a block inside it
        for o in outputs:
            found = _softmax_end(graph, nodes, o, root)
            if found:
                at, sid, blocks = found
                what = f"the Softmax {sid} at the end of block {blocks[-1]}" if blocks else "this Softmax"
                softmax = (f"{at}: {what} turns the model's output into probabilities, but the app applies "
                           "softmax itself, in training's cross-entropy and when predicting; remove it so the "
                           "model outputs raw scores (logits), or it trains poorly")
                warnings.append(softmax)
                break

    total = sum(i.n_params for i in nodes.values())
    return Inference(graph.name, order, nodes, outputs, errors, warnings, total, softmax)


def _softmax_end(graph: Graph, nodes: dict[str, NodeInfo], nid: str, root: Graph,
                 depth: int = 0) -> tuple[str, str, list[str]] | None:
    """When output ``nid`` is a Softmax's result, passing through Output layers
    and into blocks: the node in this graph to put the warning on, the Softmax's
    id, and the blocks it sits in, outermost first."""
    node = graph.nodes[nid]
    if node.op == "Softmax":
        return nid, nid, []
    if node.op == "Output":
        srcs = graph.inputs_of(nid)
        return _softmax_end(graph, nodes, srcs[0], root, depth) if srcs else None
    info = nodes.get(nid)
    if node.op == "Block" and info and info.inner and info.inner.outputs and depth < MAX_BLOCK_DEPTH:
        name = info.params["block"]
        found = _softmax_end(root.blocks[name], info.inner.nodes, info.inner.outputs[0], root, depth + 1)
        if found:
            return nid, found[1], [name, *found[2]]
    return None


def _input_spec(info: NodeInfo, input_specs: list[TensorSpec] | None) -> TensorSpec:
    if input_specs is not None:
        idx = info.params["index"]
        if idx >= len(input_specs):
            raise ShapeError(f"block input index {idx} has no matching input from the caller")
        return input_specs[idx]
    if info.params["shape"] is None:
        raise ShapeError("Input needs a shape, e.g. ['B', 3, 32, 32] for images or ['B', 'T'] for tokens")
    return TensorSpec(info.params["shape"], info.params["dtype"])


def _block_inputs(name: str, root: Graph, stack: tuple[str, ...]) -> int:
    """Check a block can be called here; returns how many inputs it takes."""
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
    return len(indexes)


def _call_block(info: NodeInfo, name: str, root: Graph, stack: tuple[str, ...], inputs: list[TensorSpec]):
    """Infer a block's inside for these inputs; returns its output."""
    inner = infer(root.blocks[name], root, inputs, stack + (name,))
    info.inner = inner  # kept even when it fails, so the block's own view can show where
    if inner.errors:
        more = f" (and {len(inner.errors) - 1} more)" if len(inner.errors) > 1 else ""
        raise ShapeError(f"inside block {name!r}: {inner.errors[0]}{more}")
    if len(inner.outputs) != 1:
        raise ShapeError(f"block {name!r} must have exactly one output, found {inner.outputs or 'none'}")
    return inner, inner.nodes[inner.outputs[0]].out


def _infer_block(info: NodeInfo, root: Graph, stack: tuple[str, ...]) -> None:
    name = info.params["block"]
    n_in = _block_inputs(name, root, stack)
    if len(info.inputs) != n_in:
        raise ShapeError(f"block {name!r} takes {n_in} input(s), {len(info.inputs)} connected")
    inner, out = _call_block(info, name, root, stack, info.inputs)
    repeat, shared = info.params["repeat"], info.params["shared"]
    if (repeat > 1 or shared) and out != info.inputs[0]:
        # each pass's output is the next pass's first input
        what = "a looped" if shared else "a repeated"
        raise ShapeError(f"{what} block must keep the shape of its first input, but {name!r} maps "
                         f"{info.inputs[0]} to {out}")
    copies = 1 if shared else repeat  # a loop runs one set of weights again and again
    info.out, info.n_params, info.inner = out, inner.total_params * copies, inner


TOKENS = "tokens"  # an expert sees a list of tokens: the ones routed to it
# Layers that treat every token on its own, so running them on just the tokens
# routed to an expert gives each token what it would get in a full batch.
PER_TOKEN = {"Input", "Output", "Linear", "ReLU", "LeakyReLU", "GELU", "SiLU", "Tanh", "Sigmoid", "Dropout",
             "LayerNorm", "RMSNorm", "Add", "Multiply"}


def _mixes_tokens(name: str, root: Graph, seen: tuple[str, ...] = ()) -> str | None:
    """Why block ``name`` cannot be an expert (a layer that looks across
    tokens), or None."""
    for nid, node in root.blocks[name].nodes.items():
        where = f"{nid} ({node.op})" + (f" in {name}" if seen else "")
        if node.op in ("Block", "Experts"):
            inner = node.params.get("block")
            if inner in root.blocks and inner not in seen + (name,):
                why = _mixes_tokens(inner, root, seen + (name,))
                if why:
                    return why
        elif node.op in ("Softmax", "Concat"):
            try:
                dim = validate_params(get_op(node.op), node.params)["dim"]
            except ParamError:
                continue  # reported where the layer itself is checked
            if dim not in (-1, 1):  # an expert's tensors are [tokens, features]
                return f"{where} works along dim {dim}, across tokens; use dim -1"
        elif node.op not in PER_TOKEN:
            return f"{where} is not a per-token layer"
    return None


def _infer_experts(info: NodeInfo, root: Graph, stack: tuple[str, ...]) -> None:
    p = info.params
    name, n, k = p["block"], p["num_experts"], p["top_k"]
    x, scores = info.inputs
    if x.dtype != "float" or scores.dtype != "float":
        raise ShapeError("Experts takes the tokens' vectors and the router's scores, both float; "
                         "token ids need an Embedding first")
    if k > n:
        raise ShapeError(f"top_k {k} is more than the {n} experts")
    if k == 1 and p["normalize"]:
        raise ShapeError("with top_k 1, normalize makes every chosen weight 1, so the router never learns; "
                         "turn normalize off (as Switch Transformers do)")
    if scores.shape[-1] != n:
        raise ShapeError(f"the router gives {scores.shape[-1]} scores per token but there are {n} experts; "
                         f"set the router's out_features to {n}")
    if tuple(scores.shape[:-1]) != tuple(x.shape[:-1]):
        raise ShapeError(f"the router's scores {scores} must have one row per token of {x}")
    if _block_inputs(name, root, stack) != 1:
        raise ShapeError(f"an expert takes one input (the token), but block {name!r} takes more")
    why = _mixes_tokens(name, root)
    if why:
        raise ShapeError(f"an expert must work on each token by itself (it only sees the tokens routed to it): "
                         f"{why}")
    inner, out = _call_block(info, name, root, stack, [TensorSpec((TOKENS, x.shape[-1]), "float")])
    if out.rank != 2 or out.shape[0] != TOKENS or not isinstance(out.shape[1], int):
        raise ShapeError(f"an expert must work on each token by itself: {name!r} maps "
                         f"[{TOKENS}, {x.shape[-1]}] to {out}")
    info.out = TensorSpec(tuple(x.shape[:-1]) + (out.shape[-1],), "float")
    info.n_params, info.inner = inner.total_params * n, inner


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
