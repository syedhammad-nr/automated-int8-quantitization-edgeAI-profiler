"""Static ONNX graph inspection.

Everything reported here is read from the ONNX protobuf itself; nothing is guessed.
When a value cannot be determined (for example the architecture name) it is reported
as ``None`` / absent rather than invented.

The result is a plain JSON-serialisable ``dict`` so it can be stored in SQLite and passed
between the isolated worker process and the UI.
"""
from __future__ import annotations

import math
import os
from collections import Counter
from pathlib import Path
from typing import Any

from utils.validation import sha256_file

# Operators whose presence means the graph already contains quantisation machinery.
QUANT_MARKER_OPS = {
    "QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear",
    "QLinearConv", "QLinearMatMul", "QLinearAdd", "QLinearMul", "QLinearAveragePool",
    "QLinearGlobalAveragePool", "QLinearConcat", "QLinearLeakyRelu", "QLinearSigmoid",
    "QLinearSoftmax", "QGemm", "ConvInteger", "MatMulInteger", "MatMulIntegerToFloat",
    "DynamicQuantizeLSTM", "DynamicQuantizeMatMul", "QAttention", "QEmbedLayerNormalization",
    "QLinearReduceMean", "QLinearWhere", "QuantizeLinear8", "FusedConv_Int8",
}

CONTROL_FLOW_OPS = {"If", "Loop", "Scan"}

_FLOAT_TYPES = {"FLOAT", "FLOAT16", "DOUBLE", "BFLOAT16"}
_ATTR_PREVIEW_MAX = 8


def _dtype_name(elem_type: int) -> str:
    from onnx import TensorProto
    try:
        return TensorProto.DataType.Name(elem_type)
    except ValueError:
        return f"UNKNOWN({elem_type})"


def _dim(d) -> int | str | None:
    which = d.WhichOneof("value")
    if which == "dim_value":
        return int(d.dim_value)
    if which == "dim_param":
        return str(d.dim_param)
    return None


def _value_info(vi) -> dict[str, Any]:
    t = vi.type
    kind = t.WhichOneof("value")
    if kind == "tensor_type":
        tt = t.tensor_type
        shape = [_dim(d) for d in tt.shape.dim] if tt.HasField("shape") else None
        dyn = [i for i, d in enumerate(shape) if not isinstance(d, int)] if shape is not None else []
        return {
            "name": vi.name,
            "kind": "tensor",
            "dtype": _dtype_name(tt.elem_type) if tt.elem_type else None,
            "shape": shape,
            "dynamic_dims": dyn,
        }
    return {"name": vi.name, "kind": kind or "unknown", "dtype": None, "shape": None, "dynamic_dims": []}


def _attr_preview(attr) -> Any:
    from onnx import AttributeProto
    t = attr.type
    if t == AttributeProto.INT:
        return int(attr.i)
    if t == AttributeProto.FLOAT:
        return round(float(attr.f), 6)
    if t == AttributeProto.STRING:
        try:
            return attr.s.decode("utf-8")[:64]
        except UnicodeDecodeError:
            return "<bytes>"
    if t == AttributeProto.INTS:
        vals = [int(v) for v in attr.ints]
        return vals if len(vals) <= _ATTR_PREVIEW_MAX else vals[:_ATTR_PREVIEW_MAX] + ["…"]
    if t == AttributeProto.FLOATS:
        vals = [round(float(v), 6) for v in attr.floats]
        return vals if len(vals) <= _ATTR_PREVIEW_MAX else vals[:_ATTR_PREVIEW_MAX] + ["…"]
    if t == AttributeProto.TENSOR:
        return "<tensor>"
    if t in (AttributeProto.GRAPH, AttributeProto.GRAPHS):
        return "<subgraph>"
    return "<unsupported>"


def _prod(dims) -> int:
    n = 1
    for d in dims:
        n *= int(d)
    return n


def _elem_bytes(dtype: str | None) -> float | None:
    sizes = {"FLOAT": 4, "FLOAT16": 2, "BFLOAT16": 2, "DOUBLE": 8, "INT8": 1, "UINT8": 1, "INT16": 2,
             "UINT16": 2, "INT32": 4, "UINT32": 4, "INT64": 8, "UINT64": 8, "BOOL": 1}
    return sizes.get(dtype or "")


def tensor_nbytes(shape: list | None, dtype: str | None) -> int | None:
    """Bytes of a tensor with a fully static shape; ``None`` if any dim is dynamic/unknown."""
    if shape is None or any(not isinstance(d, int) for d in shape):
        return None
    eb = _elem_bytes(dtype)
    if eb is None:
        return None
    return int(_prod(shape) * eb)


def load_model_proto(path: str | Path):
    """Load a model WITHOUT reading external data into memory."""
    import onnx
    return onnx.load(str(path), load_external_data=False)


def external_data_locations(model) -> list[str]:
    locs: list[str] = []
    for init in model.graph.initializer:
        if init.data_location == 1:  # TensorProto.EXTERNAL
            for kv in init.external_data:
                if kv.key == "location":
                    locs.append(kv.value)
    return locs


def inspect_model(path: str | Path, include_nodes: bool = True, infer_shapes: bool = True,
                  compute_hash: bool = True) -> dict[str, Any]:
    """Inspect an ONNX file and return a JSON-serialisable description."""
    import onnx

    p = Path(path)
    model = load_model_proto(p)
    graph = model.graph
    warnings: list[str] = []

    init_names = {i.name for i in graph.initializer}
    inputs = [_value_info(i) for i in graph.input if i.name not in init_names]
    outputs = [_value_info(o) for o in graph.output]

    # ---- parameters -----------------------------------------------------------------------
    param_count = 0
    weight_dtype_elems: Counter[str] = Counter()
    weight_dtype_bytes: Counter[str] = Counter()
    tensors: dict[str, dict[str, Any]] = {}
    for init in graph.initializer:
        dtype = _dtype_name(init.data_type)
        dims = [int(d) for d in init.dims]
        n = _prod(dims) if dims else 1
        param_count += n
        weight_dtype_elems[dtype] += n
        eb = _elem_bytes(dtype)
        if eb:
            weight_dtype_bytes[dtype] += int(n * eb)
        tensors[init.name] = {"dtype": dtype, "shape": dims, "initializer": True}
    for io in inputs + outputs:
        tensors.setdefault(io["name"], {"dtype": io["dtype"], "shape": io["shape"], "initializer": False})

    if infer_shapes and len(graph.node) <= 20000:
        try:
            inferred = onnx.shape_inference.infer_shapes(model)
            for vi in inferred.graph.value_info:
                info = _value_info(vi)
                tensors.setdefault(vi.name, {"dtype": info["dtype"], "shape": info["shape"], "initializer": False})
        except Exception as exc:  # noqa: BLE001 - shape inference is best effort
            warnings.append(f"Shape inference failed ({type(exc).__name__}); intermediate tensor shapes unavailable.")

    # ---- nodes --------------------------------------------------------------------------------
    op_hist: Counter[str] = Counter()
    domain_hist: Counter[str] = Counter()
    nodes: list[dict[str, Any]] = []
    has_unnamed = False
    for idx, n in enumerate(graph.node):
        op_hist[n.op_type] += 1
        domain_hist[n.domain or "ai.onnx"] += 1
        name = n.name
        synthetic = False
        if not name:
            name = f"{n.op_type}_{idx}"
            synthetic = True
            has_unnamed = True
        if include_nodes:
            nodes.append({
                "index": idx,
                "name": name,
                "synthetic_name": synthetic,
                "op_type": n.op_type,
                "domain": n.domain or "ai.onnx",
                "inputs": [i for i in n.input if i],
                "outputs": [o for o in n.output if o],
                "attrs": {a.name: _attr_preview(a) for a in n.attribute},
            })
    if has_unnamed:
        warnings.append("Some nodes have no name; display names were synthesised as '<op>_<index>'. "
                        "Operator coverage for these nodes is matched by operator type counts.")

    opsets = {(o.domain or "ai.onnx"): int(o.version) for o in model.opset_import}
    default_opset = opsets.get("ai.onnx")

    ext = external_data_locations(model)
    subgraph_ops = sorted(CONTROL_FLOW_OPS & set(op_hist))
    quant_ops_present = sorted(QUANT_MARKER_OPS & set(op_hist))
    custom_domains = sorted(d for d in domain_hist if d not in ("ai.onnx", "ai.onnx.ml"))

    float_elems = sum(c for d, c in weight_dtype_elems.items() if d in _FLOAT_TYPES)
    traits = []
    if op_hist.get("Conv"):
        traits.append("convolutional (contains Conv)")
    if op_hist.get("MatMul") or op_hist.get("Gemm"):
        traits.append("dense / matrix-multiply (contains MatMul or Gemm)")
    if {"LSTM", "GRU", "RNN"} & set(op_hist):
        traits.append("recurrent (contains LSTM/GRU/RNN)")
    if op_hist.get("Softmax") and op_hist.get("MatMul") and not op_hist.get("Conv"):
        traits.append("attention-like pattern (MatMul + Softmax, no Conv) - heuristic")

    if default_opset is not None and default_opset < 13:
        warnings.append(f"Default opset is {default_opset}; QDQ/per-channel quantisation works best with opset >= 13.")
    if quant_ops_present:
        warnings.append("Graph already contains quantisation operators (" + ", ".join(quant_ops_present[:6]) +
                        "); it is not a pure FP32 baseline.")
    if ext:
        warnings.append(f"Model uses external data files ({len(set(ext))}); they are not loaded during inspection.")
    if subgraph_ops:
        warnings.append("Graph contains control-flow operators (" + ", ".join(subgraph_ops) +
                        "); quantisation and operator coverage inspect only the top-level graph.")
    if custom_domains:
        warnings.append("Custom operator domains present: " + ", ".join(custom_domains))
    if any(i["dynamic_dims"] for i in inputs):
        warnings.append("Model has dynamic input dimensions; benchmark shapes must be fixed explicitly.")

    size_bytes = p.stat().st_size
    info: dict[str, Any] = {
        "name": p.name,
        "path": str(p),
        "format": "ONNX",
        "size_bytes": size_bytes,
        "sha256": sha256_file(p) if compute_hash else None,
        "ir_version": int(model.ir_version),
        "opset": default_opset,
        "opset_imports": opsets,
        "producer_name": model.producer_name or None,
        "producer_version": model.producer_version or None,
        "model_version": int(model.model_version) if model.model_version else None,
        "graph_name": graph.name or None,
        "doc_string": (model.doc_string or "")[:500] or None,
        "inputs": inputs,
        "outputs": outputs,
        "initializer_count": len(graph.initializer),
        "parameter_count": int(param_count),
        "parameter_count_note": "Sum of element counts of all graph initializers (weights, biases, constants).",
        "weight_dtype_elements": dict(weight_dtype_elems),
        "weight_dtype_bytes": dict(weight_dtype_bytes),
        "all_float_weights": bool(param_count) and float_elems == param_count,
        "node_count": len(graph.node),
        "op_histogram": dict(sorted(op_hist.items(), key=lambda kv: (-kv[1], kv[0]))),
        "domain_histogram": dict(domain_hist),
        "quant_ops_present": quant_ops_present,
        "already_quantized": bool(quant_ops_present),
        "has_external_data": bool(ext),
        "has_control_flow": bool(subgraph_ops),
        "custom_domains": custom_domains,
        "has_dynamic_inputs": any(i["dynamic_dims"] for i in inputs),
        "traits": traits,
        "warnings": warnings,
        "tensors": tensors if include_nodes else {},
    }
    if include_nodes:
        info["nodes"] = nodes
    return info


def summarize_for_db(info: dict[str, Any]) -> dict[str, Any]:
    """Light-weight subset of ``inspect_model`` output that is cheap to store inline."""
    drop = {"nodes", "tensors"}
    return {k: v for k, v in info.items() if k not in drop}


def estimate_peak_activation_bytes(info: dict[str, Any]) -> dict[str, Any]:
    """Static ESTIMATE of activation memory.

    For every node: bytes(inputs that are not initializers) + bytes(outputs), using only tensors
    whose shape is fully static. The maximum over nodes is a *lower bound* on live activation
    memory (ORT may reuse buffers or keep more tensors alive). Returns ``None`` values when the
    shapes are not static.
    """
    tensors = info.get("tensors") or {}
    nodes = info.get("nodes") or []
    if not tensors or not nodes:
        return {"peak_bytes": None, "known_nodes": 0, "total_nodes": len(nodes),
                "note": "Tensor shapes unavailable."}
    peak, known = 0, 0
    for n in nodes:
        total, ok = 0, True
        for t in list(n["inputs"]) + list(n["outputs"]):
            meta = tensors.get(t)
            if not meta:
                ok = False
                continue
            if meta.get("initializer"):
                continue
            nb = tensor_nbytes(meta.get("shape"), meta.get("dtype"))
            if nb is None:
                ok = False
            else:
                total += nb
        if ok:
            known += 1
            peak = max(peak, total)
    if known == 0:
        return {"peak_bytes": None, "known_nodes": 0, "total_nodes": len(nodes),
                "note": "No node had fully static tensor shapes."}
    return {
        "peak_bytes": int(peak),
        "known_nodes": known,
        "total_nodes": len(nodes),
        "note": "Lower-bound estimate: max over nodes of (activation inputs + outputs) with static shapes, batch as in the model file.",
    }


def file_size_bytes(path: str | Path) -> int:
    return os.stat(path).st_size


def is_finite_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)
