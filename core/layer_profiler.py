"""Quantisation coverage analysis, ORT-optimised graph evidence and runtime operator profiling.

Three distinct kinds of evidence are produced here and must not be confused:

STATIC GRAPH ANALYSIS  (``analyze_quantization``)
    Compares the baseline graph with the quantised graph file. Says *what was rewritten*.

OPTIMISED-GRAPH EVIDENCE  (``optimized_graph_summary``)
    Asks ONNX Runtime to optimise the quantised graph on this machine and dumps the result.
    Integer kernels (QLinearConv, QGemm, ConvInteger, ...) in that dump are the best available
    evidence that integer arithmetic is genuinely scheduled. Q/DQ nodes alone are not.

RUNTIME PROFILING  (``profile_runtime``)
    Parses ONNX Runtime's own profiler JSON. Rows are runtime *kernels* of the optimised graph,
    not nodes of the original model.
"""
from __future__ import annotations

import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

# Operators that execute integer arithmetic once quantised.
INTEGER_KERNEL_OPS = {
    "QLinearConv", "QLinearMatMul", "QGemm", "ConvInteger", "MatMulInteger", "MatMulIntegerToFloat",
    "DynamicQuantizeMatMul", "DynamicQuantizeLSTM", "QLinearAdd", "QLinearMul", "QLinearAveragePool",
    "QLinearGlobalAveragePool", "QLinearConcat", "QLinearLeakyRelu", "QLinearSigmoid", "QLinearSoftmax",
    "QAttention", "QEmbedLayerNormalization", "QLinearReduceMean", "QLinearWhere", "NhwcFusedConv",
}
# Subset that does the heavy multiply-accumulate work (weights / matrix maths).
COMPUTE_OP_TYPES = {"Conv", "ConvTranspose", "MatMul", "Gemm", "Attention", "LSTM", "GRU", "EmbedLayerNormalization"}
# Activations ORT folds into the preceding op's quantisation range instead of keeping them.
FOLDABLE_ACTIVATIONS = {"Relu", "Clip", "LeakyRelu", "Relu6"}
INT_DTYPES = {"INT8", "UINT8"}

COVERAGE_METHOD_TEXT = (
    "Eligible = nodes of the baseline graph whose operator type the selected quantisation method can handle "
    "(ORT registry for the chosen format, intersected with your operator selection) and that you did not exclude. "
    "Quantised = eligible nodes confirmed rewritten in the quantised file (Q/DQ-wrapped in QDQ; replaced by an "
    "integer operator in QOperator/dynamic; or operating on int8/uint8 tensors). Folded = activations (Relu/Clip) that "
    "ORT removed because quantisation range clipping reproduces them. Coverage % = quantised / (eligible - folded). "
    "Compute coverage restricts the same ratio to weight-bearing operators (Conv, MatMul, Gemm, ...). "
    "A Q/DQ node by itself does not prove integer execution - see the optimised-graph evidence."
)


# ------------------------------------------------------------ quantised graph analysis ----

def _init_arrays(model) -> dict[str, np.ndarray]:
    from onnx import numpy_helper
    out = {}
    for init in model.graph.initializer:
        n = 1
        for d in init.dims:
            n *= int(d)
        if n <= 4096 and init.data_location != 1:   # scales / zero-points / small biases only
            try:
                out[init.name] = numpy_helper.to_array(init)
            except Exception:  # noqa: BLE001
                continue
    return out


def _describe_scale(scale: np.ndarray | None, zp: np.ndarray | None, dtype: str | None) -> dict[str, Any] | None:
    if scale is None:
        return None
    s = np.asarray(scale).reshape(-1)
    d: dict[str, Any] = {
        "dtype": dtype, "per_channel": bool(s.size > 1), "channels": int(s.size),
        "scale_min": float(s.min()), "scale_max": float(s.max()),
    }
    if zp is not None:
        z = np.asarray(zp).reshape(-1)
        d["zero_point_min"], d["zero_point_max"] = int(z.min()), int(z.max())
    return d


def analyze_quantization(orig: dict[str, Any], quant_path: str | Path, config: dict[str, Any],
                         eligible_op_types: list[str]) -> dict[str, Any]:
    """Compare the baseline graph description ``orig`` with the quantised file at ``quant_path``."""
    from core.model_inspector import inspect_model, load_model_proto

    q = inspect_model(quant_path, include_nodes=True, infer_shapes=True, compute_hash=False)
    q_model = load_model_proto(quant_path)
    arrays = _init_arrays(q_model)
    q_init_dtype = {t_name: t["dtype"] for t_name, t in q["tensors"].items() if t.get("initializer")}
    q_nodes = q["nodes"]
    q_by_name = {n["name"]: n for n in q_nodes if not n["synthetic_name"]}
    producer: dict[str, dict] = {}
    for n in q_nodes:
        for o in n["outputs"]:
            producer[o] = n
    q_tensors = q["tensors"]

    fmt = ("dynamic" if config.get("method") == "dynamic" else config.get("quant_format", "QDQ"))
    eligible = set(eligible_op_types)
    exclude = set(config.get("nodes_to_exclude") or [])
    user_ops = config.get("op_types_to_quantize")
    if user_ops:
        chosen = set(user_ops)
        if config.get("method") == "dynamic" and chosen & {"MatMul", "Gemm"}:
            chosen |= {"MatMul", "Gemm"}      # ORT quantises Gemm through its MatMul rewrite
        eligible &= chosen

    synthetic = any(n["synthetic_name"] for n in orig["nodes"])
    matching = "by-operator-count" if synthetic else "by-name"
    claimed: set[str] = set()
    rows: list[dict[str, Any]] = []

    def has_dq_input(node: dict) -> bool:
        return any(producer.get(i, {}).get("op_type") == "DequantizeLinear" for i in node["inputs"])

    pass_through = {"MaxPool", "Flatten", "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Relu", "Clip", "Slice", "Split", "Pad", "Resize"}

    def is_int_tensor(name: str, depth: int = 0) -> bool:
        """int8/uint8 activation tensor? Uses shape-inference dtypes and, because ONNX cannot infer through
        com.microsoft contrib operators, falls back to the producer chain."""
        m = q_tensors.get(name)
        if m and not m.get("initializer") and m.get("dtype") in INT_DTYPES:
            return True
        p = producer.get(name)
        if p is None or depth > 8:
            return False
        if p["op_type"].startswith("QLinear") or p["op_type"] in ("QuantizeLinear", "DynamicQuantizeLinear", "QGemm"):
            return True
        if p["op_type"] in pass_through and p["inputs"]:
            return is_int_tensor(p["inputs"][0], depth + 1)
        return False

    def has_int_activation_input(node: dict) -> bool:
        return any(is_int_tensor(i) for i in node["inputs"])

    for n in orig["nodes"]:
        row = {"index": n["index"], "name": n["name"], "op_type": n["op_type"], "status": "unsupported",
               "quantized_as": None, "weight": None, "activation": None, "note": ""}
        type_eligible = n["op_type"] in eligible
        if n["name"] in exclude:
            row["status"] = "excluded"
            row["note"] = "Excluded by user."
        elif synthetic:
            row["status"] = "unclassified"
            row["note"] = "Node has no name in the model file; cannot be matched individually."
        else:
            name = n["name"]
            g = q_by_name.get(name)
            replaced = q_by_name.get(name + "_quant")
            if replaced is None:
                for cand in q_nodes:
                    if (not cand["synthetic_name"] and cand["name"].startswith(name + "_") and cand["name"].endswith("_quant")
                            and cand["op_type"] in INTEGER_KERNEL_OPS and cand["name"] not in claimed):
                        replaced = cand
                        break
            # Evidence comes from the quantised file itself; the registry only explains *why* a node was skipped.
            if replaced is not None and replaced["op_type"] in INTEGER_KERNEL_OPS:
                claimed.add(replaced["name"])
                row["status"], row["quantized_as"] = "quantized", replaced["op_type"]
            elif g is not None and has_dq_input(g):
                row["status"], row["quantized_as"] = "quantized", f"{g['op_type']} (Q/DQ-wrapped)"
            elif g is not None and has_int_activation_input(g):
                row["status"], row["quantized_as"] = "quantized", f"{g['op_type']} (int8/uint8 tensors)"
            elif g is not None:
                if type_eligible:
                    row["status"] = "not_quantized"
                    row["note"] = "Eligible operator type, but ORT left it in floating point (e.g. non-constant weights or unsupported attributes)."
                else:
                    row["status"] = "unsupported"
                    row["note"] = "Operator type is not handled by this quantisation method/format (or not selected)."
            elif type_eligible and n["op_type"] in FOLDABLE_ACTIVATIONS:
                row["status"], row["note"] = "fused", "Removed by the quantiser: folded into the preceding operator's quantisation range."
            elif type_eligible:
                row["status"], row["note"] = "unclassified", "Node no longer exists in the quantised graph and no replacement could be matched."
            else:
                row["status"], row["note"] = "unsupported", "Operator type not quantisable with this method/format or not selected."

        # per-node weight / activation parameters where extractable
        if row["status"] == "quantized":
            for tname in n["inputs"]:
                meta = orig["tensors"].get(tname, {})
                if meta.get("initializer") and meta.get("dtype") == "FLOAT" and len(meta.get("shape") or []) >= 2:
                    wq = tname + "_quantized"
                    if wq in q_init_dtype:
                        row["weight"] = _describe_scale(arrays.get(tname + "_scale"), arrays.get(tname + "_zero_point"),
                                                        q_init_dtype[wq])
                        break
            if n["inputs"]:
                a = n["inputs"][0]
                act = _describe_scale(arrays.get(a + "_scale"), arrays.get(a + "_zero_point"), None)
                if act:
                    zp_dtype = str(arrays.get(a + "_zero_point").dtype) if (a + "_zero_point") in arrays else None
                    act["dtype"] = zp_dtype
                    row["activation"] = act
        rows.append(row)

    # ---- aggregate ---------------------------------------------------------------------------
    status_counts = Counter(r["status"] for r in rows)
    total = len(rows)
    eligible_total = total - status_counts["unsupported"]   # type-eligible OR confirmed quantised in the output
    excluded = status_counts["excluded"]
    eligible_active = eligible_total - excluded
    quantized, fused = status_counts["quantized"], status_counts["fused"]
    surviving = eligible_active - fused

    compute_rows = [r for r in rows if r["op_type"] in COMPUTE_OP_TYPES and r["status"] in {"quantized", "not_quantized", "unclassified"}]
    compute_q = sum(1 for r in compute_rows if r["status"] == "quantized")

    if synthetic:
        # Fall back to operator-type counts: how many integer ops now exist vs eligible compute ops in G0.
        q_ops = Counter(n["op_type"] for n in q_nodes)
        compute_q = sum(c for op, c in q_ops.items() if op in INTEGER_KERNEL_OPS)
        quantized = compute_q
        surviving = sum(1 for n in orig["nodes"] if n["op_type"] in COMPUTE_OP_TYPES and n["op_type"] in eligible)

    def pct(a: int, b: int) -> float | None:
        return None if b <= 0 else round(100.0 * a / b, 2)

    q_hist = q["op_histogram"]
    int_init_count = sum(1 for dt in q_init_dtype.values() if dt in INT_DTYPES)
    n_q = q_hist.get("QuantizeLinear", 0) + q_hist.get("DynamicQuantizeLinear", 0)
    n_dq = q_hist.get("DequantizeLinear", 0)
    integer_ops_in_graph = {op: c for op, c in q_hist.items() if op in INTEGER_KERNEL_OPS}

    return {
        "format": fmt,
        "matching": matching,
        "method_text": COVERAGE_METHOD_TEXT,
        "eligible_op_types": sorted(eligible),
        "counts": {
            "total_nodes": total,
            "unsupported": status_counts["unsupported"],
            "eligible": eligible_total,
            "excluded": excluded,
            "eligible_active": eligible_active,
            "quantized": status_counts["quantized"] if not synthetic else quantized,
            "folded": fused,
            "not_quantized": status_counts["not_quantized"],
            "unclassified": status_counts["unclassified"],
        },
        "coverage_pct": pct(quantized, surviving),
        "coverage_denominator": surviving,
        "compute_coverage_pct": pct(compute_q, len(compute_rows) if not synthetic else surviving),
        "compute_ops_total": len(compute_rows) if not synthetic else surviving,
        "compute_ops_quantized": compute_q,
        "graph_share_pct": pct(status_counts["quantized"] + fused, total) if not synthetic else None,
        "quantized_graph": {
            "node_count": q["node_count"],
            "op_histogram": q_hist,
            "quantize_linear_nodes": n_q,
            "dequantize_linear_nodes": n_dq,
            "int8_initializers": int_init_count,
            "integer_ops_in_graph": integer_ops_in_graph,
            "weights_quantized": int_init_count > 0,
            "activation_quantization_nodes": n_q > 0,
            "has_qdq_nodes": (q_hist.get("QuantizeLinear", 0) + n_dq) > 0 and fmt == "QDQ",
        },
        "rows": rows,
    }


def optimized_graph_summary(model_path: str | Path, graph_opt: str = "all", threads: int = 1) -> dict[str, Any]:
    """Dump ORT's optimised graph for this machine and count integer kernels in it."""
    import onnx
    from core.inference_engine import create_session

    with tempfile.TemporaryDirectory(prefix="eq_opt_") as tmp:
        out = os.path.join(tmp, "optimized.onnx")
        create_session(str(model_path), threads=threads, graph_opt=graph_opt, optimized_model_path=out)
        if not os.path.isfile(out):
            return {"available": False, "reason": "ONNX Runtime did not write an optimised model (graph optimisation disabled?)."}
        m = onnx.load(out, load_external_data=False)
    hist = Counter(f"{n.domain + '::' if n.domain else ''}{n.op_type}" for n in m.graph.node)
    base_hist = Counter(n.op_type for n in m.graph.node)
    integer = {op: c for op, c in base_hist.items() if op in INTEGER_KERNEL_OPS}
    return {
        "available": True,
        "graph_opt": graph_opt,
        "node_count": len(m.graph.node),
        "op_histogram": dict(hist),
        "integer_kernel_ops": integer,
        "integer_kernel_count": int(sum(integer.values())),
        "quantize_dequantize_remaining": int(base_hist.get("QuantizeLinear", 0) + base_hist.get("DequantizeLinear", 0)
                                              + base_hist.get("DynamicQuantizeLinear", 0)),
        "note": ("Counted in the graph ONNX Runtime actually executes on this machine after graph optimisation. "
                 "Integer kernels here are evidence of integer arithmetic; results can differ on other CPUs/builds."),
    }


# -------------------------------------------------------------------- runtime profiling ----

def parse_ort_profile(profile_json: str | Path) -> dict[str, Any]:
    """Aggregate an ONNX Runtime profile file into per-kernel rows."""
    with open(profile_json, "r", encoding="utf-8") as fh:
        events = json.load(fh)
    per_node: dict[str, dict[str, Any]] = {}
    durations: dict[str, list[float]] = defaultdict(list)
    run_durations: list[float] = []
    for e in events:
        cat, name = e.get("cat"), str(e.get("name", ""))
        if cat == "Session" and name == "model_run":
            run_durations.append(float(e.get("dur", 0)))
        if cat != "Node" or not name.endswith("_kernel_time"):
            continue
        args = e.get("args") or {}
        node = name[: -len("_kernel_time")]
        durations[node].append(float(e.get("dur", 0)))
        per_node.setdefault(node, {"op_type": args.get("op_name"), "provider": args.get("provider")})
    rows = []
    total_us = sum(sum(v) for v in durations.values())
    for node, vals in durations.items():
        arr = np.asarray(vals)
        rows.append({
            "kernel": node, "op_type": per_node[node]["op_type"], "provider": per_node[node]["provider"],
            "calls": int(arr.size), "median_us": float(np.median(arr)), "mean_us": float(arr.mean()),
            "total_us": float(arr.sum()), "share_pct": round(100.0 * float(arr.sum()) / total_us, 2) if total_us else None,
        })
    rows.sort(key=lambda r: -r["total_us"])
    by_op: dict[str, dict[str, float]] = defaultdict(lambda: {"calls": 0, "total_us": 0.0})
    for r in rows:
        agg = by_op[r["op_type"] or "unknown"]
        agg["calls"] += r["calls"]
        agg["total_us"] += r["total_us"]
    return {
        "available": bool(rows),
        "kernel_rows": rows,
        "by_op_type": [{"op_type": k, **v, "share_pct": round(100.0 * v["total_us"] / total_us, 2) if total_us else None}
                       for k, v in sorted(by_op.items(), key=lambda kv: -kv[1]["total_us"])],
        "runs_profiled": len(run_durations),
        "mean_model_run_us": float(np.mean(run_durations)) if run_durations else None,
        "total_kernel_us": float(total_us),
        "note": ("Rows are ONNX Runtime kernels of the optimised graph (fused nodes appear as one kernel); "
                 "they do not map one-to-one onto the original model's nodes. Per-kernel timing adds profiler overhead."),
    }


def profile_runtime(model_path: str | Path, feed: dict[str, np.ndarray], provider: str = "CPUExecutionProvider",
                    threads: int = 1, runs: int = 50, graph_opt: str = "all") -> dict[str, Any]:
    from core.inference_engine import create_session

    with tempfile.TemporaryDirectory(prefix="eq_prof_") as tmp:
        sess = create_session(str(model_path), provider=provider, threads=threads, graph_opt=graph_opt,
                              profiling=True, profile_prefix=os.path.join(tmp, "ort_profile"))
        for _ in range(max(5, runs)):
            sess.run(None, feed)
        path = sess.end_profiling()
        result = parse_ort_profile(path)
    result["runs_requested"] = max(5, runs)
    return result


# --------------------------------------------------------------------------- graph layout ----

def graph_layout(nodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Layered layout: x = longest-path depth from the graph inputs, y = slot within the layer."""
    producer: dict[str, int] = {}
    for n in nodes:
        for o in n["outputs"]:
            producer[o] = n["index"]
    depth: dict[int, int] = {}
    edges: list[tuple[int, int]] = []
    for n in nodes:  # ONNX guarantees topological order
        d = 0
        for i in n["inputs"]:
            p = producer.get(i)
            if p is not None:
                edges.append((p, n["index"]))
                d = max(d, depth.get(p, 0) + 1)
        depth[n["index"]] = d
    layers: dict[int, list[int]] = defaultdict(list)
    for idx, d in depth.items():
        layers[d].append(idx)
    pos: dict[int, tuple[float, float]] = {}
    for d, members in layers.items():
        for slot, idx in enumerate(members):
            pos[idx] = (float(d), float(slot - (len(members) - 1) / 2.0))
    return {"positions": pos, "edges": sorted(set(edges)), "depth": max(depth.values(), default=0)}
