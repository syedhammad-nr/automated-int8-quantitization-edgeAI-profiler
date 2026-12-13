"""Graph Explorer: static inspection of the ONNX graph (NOT runtime profiling)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.layer_profiler import COMPUTE_OP_TYPES, INTEGER_KERNEL_OPS, graph_layout
from core.model_inspector import QUANT_MARKER_OPS
from core.quantization_engine import supported_op_types
from ui.components import (card, card_title, chip, empty_state, esc, hint, kpi, kpi_grid, md, notice, page_header, pill, table_view)
from ui.state import active_model, get_ctx, variants_of_active
from ui.theme import PLOT_BG, GRID, MUTED, style_fig
from utils.formatting import fmt_shape

CAT_COLORS = {"compute": "#06b6d4", "quantization": "#8b5cf6", "other": "#586377"}
MAX_DRAW = 300


def _cat(op: str) -> str:
    if op in QUANT_MARKER_OPS or op in INTEGER_KERNEL_OPS:
        return "quantization"
    return "compute" if op in COMPUTE_OP_TYPES else "other"


def render() -> None:
    ctx = get_ctx()
    model = active_model()
    page_header("Graph Explorer", "Inspect the real graph: operators, initializers, Q/DQ structure and eligible nodes. This is static inspection - not runtime profiling.",
                "account_tree", model["name"] if model else None)
    if not model:
        empty_state("account_tree", "No model selected", "Register a model in Model Lab to explore its graph.")
        return
    variants = variants_of_active()
    options = [("base", model["id"], f"FP32 · {model['name']}")] + [("var", v["id"], f"INT8 · {v['name']}") for v in variants]
    labels = {o[1]: o[2] for o in options}
    sel = st.selectbox("Graph to inspect", [o[1] for o in options], format_func=lambda i: labels[i], key="ge_sel")
    try:
        info = ctx.library.full_info(sel)
    except Exception as exc:  # noqa: BLE001
        notice("err", "Could not load the graph", "The file may have been moved or is no longer valid.", detail=str(exc))
        return
    md(f'<div class="eq-chips">{pill("static graph inspection", "cyan", "account_tree")}{pill("not runtime profiling", "neutral")}</div>')
    hist = info.get("op_histogram") or {}
    q_ops = {k: v for k, v in hist.items() if k in QUANT_MARKER_OPS}
    is_base = sel == model["id"]
    if is_base:
        elig = {fmt: [op for op in hist if op in supported_op_types("static", fmt)] for fmt in ("QDQ", "QOperator")}
        elig["dynamic"] = [op for op in hist if op in supported_op_types("dynamic")]

    kpi_grid([
        kpi("Total nodes", info["node_count"], sub=f"{len(hist)} operator types"),
        kpi("Initializers", info["initializer_count"], sub=f"{info['parameter_count']:,} elements"),
        kpi("Quantization-related nodes", sum(q_ops.values()), sub=", ".join(f"{k}×{v}" for k, v in list(q_ops.items())[:3]) or "none in this graph"),
        kpi("Inputs → outputs", f"{len(info['inputs'])} → {len(info['outputs'])}", sub=", ".join(i["name"] for i in info["inputs"])[:40]),
    ])
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        with card("ge-ops"):
            card_title("Operator type distribution", "bar_chart")
            items = list(hist.items())[:25][::-1]
            colors = [CAT_COLORS[_cat(k)] for k, _ in items]
            fig = go.Figure(go.Bar(x=[v for _, v in items], y=[k for k, _ in items], orientation="h", marker=dict(color=colors),
                                   text=[v for _, v in items], textposition="outside", hovertemplate="%{y}: %{x}<extra></extra>"))
            style_fig(fig, 80 + 22 * len(items), legend=False, x_title="node count")
            fig.update_yaxes(showgrid=False)
            st.plotly_chart(fig, key="ge_ops", config={"displaylogo": False})
            md('<div class="eq-chips"><span class="eq-pill cyan">compute (Conv/MatMul/Gemm…)</span><span class="eq-pill violet">quantization / integer ops</span>'
               '<span class="eq-pill neutral">other</span></div>')
            table_view(pd.DataFrame({"Operator": list(hist), "Count": list(hist.values())}))
    with c2:
        with card("ge-q"):
            card_title("Quantization structure", "layers")
            if q_ops:
                md('<div class="eq-body">Quantization operators in this graph:</div>')
                md('<div class="eq-chips" style="margin:.4rem 0">' + "".join(chip(f"{k} ×{v}", "hl") for k, v in q_ops.items()) + "</div>")
                qn, dn = hist.get("QuantizeLinear", 0), hist.get("DequantizeLinear", 0)
                if qn or dn:
                    hint(f"QDQ structure: {qn} QuantizeLinear / {dn} DequantizeLinear nodes. These mark where tensors are quantized; "
                         "ONNX Runtime fuses them into integer kernels when loading. See Layer Analysis for the evidence.")
                ints = {k: v for k, v in hist.items() if k in INTEGER_KERNEL_OPS}
                if ints:
                    hint("Integer operators written into this file: " + ", ".join(f"{k}×{v}" for k, v in ints.items()))
            else:
                md('<div class="eq-body">No quantization operators - this is a floating-point graph.</div>')
            if is_base:
                st.divider()
                md('<div class="eq-hint"><b>Potentially eligible operators</b> (ONNX Runtime registry ∩ this graph)</div>')
                for fmt, ops in elig.items():
                    md(f'<div class="eq-hint" style="margin-top:.4rem">{esc("Dynamic" if fmt == "dynamic" else "Static " + fmt)}</div>'
                       '<div class="eq-chips">' + ("".join(chip(f"{o} ×{hist[o]}", "hl") for o in ops) or chip("none", "dim")) + "</div>")
                skipped = [o for o in hist if not any(o in v for v in elig.values())]
                if skipped:
                    md('<div class="eq-hint" style="margin-top:.6rem">Not quantizable by any method (stay FP32):</div><div class="eq-chips">' +
                       "".join(chip(f"{o} ×{hist[o]}", "dim") for o in skipped) + "</div>")
                hint("Exclusion reasons known statically: the operator type is not in ONNX Runtime's quantizer registry. Dynamic reasons (e.g. non-constant weights) only appear after quantization in Layer Analysis.")
        with card("ge-meta"):
            card_title("Graph metadata", "info")
            from ui.components import kv
            kv([("Graph name", info.get("graph_name") or "—"), ("Opset imports", str(info.get("opset_imports"))),
                ("Producer", info.get("producer_name") or "unknown"), ("Domains", ", ".join(info.get("domain_histogram", {}))),
                ("External data", "yes" if info.get("has_external_data") else "no"), ("Control flow", "yes" if info.get("has_control_flow") else "no")])

    # ---- node table with search & filter ---------------------------------------------------------
    nodes = info.get("nodes") or []
    with card("ge-nodes"):
        card_title("Nodes", "list", f"{len(nodes)} total")
        f1, f2 = st.columns([2, 3])
        text = f1.text_input("Search name / tensor", key="ge_q", placeholder="conv, relu, logits …")
        ops = f2.multiselect("Operator types", sorted({n["op_type"] for n in nodes}), key="ge_ops_f")
        t = text.strip().lower()
        shown = [n for n in nodes if (not ops or n["op_type"] in ops) and
                 (not t or t in n["name"].lower() or t in n["op_type"].lower() or any(t in x.lower() for x in n["inputs"] + n["outputs"]))]
        df = pd.DataFrame([{"#": n["index"], "Name": n["name"], "Operator": n["op_type"], "Category": _cat(n["op_type"]),
                            "Inputs": ", ".join(n["inputs"]), "Outputs": ", ".join(n["outputs"]),
                            "Attributes": ", ".join(f"{k}={v}" for k, v in n["attrs"].items())} for n in shown[:5000]])
        st.dataframe(df, hide_index=True, height=min(420, 38 + 35 * max(1, len(df))))
        if len(shown) > 5000:
            hint("Showing the first 5000 matches; refine the filter.")
    # ---- simplified interactive graph --------------------------------------------------------------
    with card("ge-graph"):
        card_title("Simplified graph", "hub", f"max {MAX_DRAW} nodes drawn")
        if not nodes:
            hint("No node list available.")
            return
        mode = st.radio("View", ["window", "neighbourhood"], horizontal=True, key="ge_mode",
                        format_func=lambda m: {"window": "Index window", "neighbourhood": "Around a node"}[m])
        if mode == "window":
            n_all = len(nodes)
            width = min(MAX_DRAW, n_all)
            start = st.slider("First node index", 0, max(0, n_all - width), 0, key="ge_start", disabled=n_all <= MAX_DRAW) if n_all > MAX_DRAW else 0
            subset = [n for n in nodes if start <= n["index"] < start + width]
        else:
            names = [f"{n['index']} · {n['name']} ({n['op_type']})" for n in nodes]
            pick = st.selectbox("Centre node", range(len(nodes)), format_func=lambda i: names[i], key="ge_centre")
            radius = st.slider("Radius (hops)", 1, 8, 3, key="ge_rad")
            lay_all = graph_layout(nodes)
            adj: dict[int, set[int]] = {}
            for a, b in lay_all["edges"]:
                adj.setdefault(a, set()).add(b)
                adj.setdefault(b, set()).add(a)
            seen, frontier = {pick}, {pick}
            for _ in range(radius):
                frontier = {m for x in frontier for m in adj.get(x, set())} - seen
                seen |= frontier
                if len(seen) > MAX_DRAW:
                    break
            subset = [n for n in nodes if n["index"] in seen][:MAX_DRAW]
        lay = graph_layout(subset)
        pos = lay["positions"]
        idx_set = {n["index"] for n in subset}
        ex, ey = [], []
        for a, b in lay["edges"]:
            if a in idx_set and b in idx_set:
                ex += [pos[a][0], pos[b][0], None]
                ey += [pos[a][1], pos[b][1], None]
        fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#3d494c", width=1), hoverinfo="skip", showlegend=False))
        for cat, color in CAT_COLORS.items():
            ns = [n for n in subset if _cat(n["op_type"]) == cat]
            if not ns:
                continue
            fig.add_trace(go.Scatter(
                x=[pos[n["index"]][0] for n in ns], y=[pos[n["index"]][1] for n in ns], mode="markers+text", name=cat,
                text=[n["op_type"] if len(subset) <= 60 else "" for n in ns], textposition="top center", textfont=dict(size=9, color="#bcc9cd"),
                marker=dict(size=13, color=color, line=dict(color=PLOT_BG, width=2)),
                customdata=[[n["name"], n["op_type"], ", ".join(n["inputs"][:4]), ", ".join(n["outputs"][:2])] for n in ns],
                hovertemplate="<b>%{customdata[0]}</b> (%{customdata[1]})<br>in: %{customdata[2]}<br>out: %{customdata[3]}<extra></extra>"))
        style_fig(fig, 420, x_title="depth from graph inputs →")
        fig.update_yaxes(showgrid=False, showticklabels=False, zeroline=False)
        fig.update_xaxes(showgrid=False, dtick=1)
        st.plotly_chart(fig, key="ge_fig", config={"displaylogo": False})
        hint(f"{len(subset)} node(s) drawn. Layout = longest-path depth from the inputs; edges follow real tensor connections. Large graphs are windowed or sampled around a node.")
