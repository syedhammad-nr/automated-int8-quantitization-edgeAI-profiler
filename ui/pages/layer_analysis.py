"""Layer Analysis: operator-level quantization status + genuine ONNX Runtime kernel timings."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.isolation import run_task
from core.layer_profiler import COVERAGE_METHOD_TEXT
from ui.components import (Raw, card, card_title, check_item, chip, empty_state, esc, hint, html_table, kpi, kpi_grid, md, notice,
                           page_header, pill, progress_ui, table_view)
from ui.state import active_model, get_ctx, latest_experiment
from ui.theme import BASELINE_COLOR, VARIANT_COLORS, style_fig
from utils.formatting import fmt_pct

STATUS_STYLE = {"quantized": "ok", "fused": "cyan", "excluded": "violet", "not_quantized": "warn", "unsupported": "neutral", "unclassified": "err"}
STATUS_HELP = {
    "quantized": "Rewritten for INT8 in the quantized file.",
    "fused": "Activation folded into the preceding operator's quantization range (removed from the graph).",
    "excluded": "Excluded by you; stays FP32.",
    "not_quantized": "Eligible type, but left in FP32 by ONNX Runtime.",
    "unsupported": "Operator type not handled by this method/format; stays FP32.",
    "unclassified": "Could not be matched to the quantized graph.",
}


def render() -> None:
    ctx = get_ctx()
    model = active_model()
    page_header("Layer Analysis", "Which operators were quantized, with what parameters - and where the runtime actually spends its time.",
                "layers", model["name"] if model else None)
    if not model:
        empty_state("layers", "No model selected", "Register a model and quantize it to analyse layers.")
        return
    quants = [q for q in ctx.repo.list_quantizations(baseline_id=model["id"], status="completed") if (q.get("result") or {}).get("analysis")]
    if not quants:
        empty_state("layers", "No quantized variant to analyse", "Create a variant in Quantization Studio. Operator coverage is computed from the real graphs.")
        return
    labels = {q["id"]: f"{q['label']} · {q['created_at'][:16].replace('T', ' ')}" for q in quants}
    qid = st.selectbox("Quantized variant", [q["id"] for q in quants], format_func=lambda i: labels[i], key="la_sel")
    q = next(x for x in quants if x["id"] == qid)
    res, an = q["result"], q["result"]["analysis"]
    c = an["counts"]

    with card("la-cov"):
        card_title("Quantization coverage", "percent", f"matching {an['matching']}")
        kpi_grid([
            kpi("Coverage", f"{an['coverage_pct']:.1f}" if an.get("coverage_pct") is not None else None, "%",
                sub=f"{c['quantized']} quantized / {an['coverage_denominator']} eligible surviving nodes", title=COVERAGE_METHOD_TEXT),
            kpi("Compute-op coverage", f"{an['compute_coverage_pct']:.1f}" if an.get("compute_coverage_pct") is not None else None, "%",
                sub=f"{an['compute_ops_quantized']}/{an['compute_ops_total']} Conv/MatMul/Gemm-class nodes"),
            kpi("Share of whole graph", f"{an['graph_share_pct']:.1f}" if an.get("graph_share_pct") is not None else None, "%",
                sub=f"(quantized + folded) / {c['total_nodes']} total nodes"),
            kpi("Not quantized", c["not_quantized"] + c["unsupported"] + c["excluded"], sub=f"{c['unsupported']} unsupported · {c['excluded']} excluded · {c['not_quantized']} skipped"),
        ])
        with st.expander("How coverage is calculated (denominators)"):
            md(f'<div class="eq-body">{esc(COVERAGE_METHOD_TEXT)}</div>')
            md(f'<div class="eq-hint" style="margin-top:.4rem">Eligible operator types for this run: {esc(", ".join(an["eligible_op_types"]))}</div>')
        qg, og = an["quantized_graph"], res.get("optimized_graph") or {}
        md('<div class="eq-hint"><b>What “INT8” means here</b> - four different facts, reported separately:</div>')
        md("".join([
            check_item("pass" if qg["weights_quantized"] else "fail", "Quantized weights stored",
                       f"{qg['int8_initializers']} int8/uint8 initializer tensors in the file"),
            check_item("pass" if qg["activation_quantization_nodes"] else "warn", "Activation quantization nodes",
                       f"{qg['quantize_linear_nodes']} QuantizeLinear/DynamicQuantizeLinear · {qg['dequantize_linear_nodes']} DequantizeLinear"),
            check_item("pass" if qg["integer_ops_in_graph"] else "unknown", "Integer operators written in the file",
                       ", ".join(f"{k}×{v}" for k, v in qg["integer_ops_in_graph"].items()) or "none - QDQ form relies on ORT fusion at load time"),
            check_item("pass" if og.get("integer_kernel_count") else ("warn" if og.get("available") else "unknown"),
                       "Integer kernels after ONNX Runtime optimisation (this machine)",
                       ", ".join(f"{k}×{v}" for k, v in (og.get("integer_kernel_ops") or {}).items()) or og.get("reason") or "none detected", "evidence of integer execution"),
        ]))

    rows = ctx.library.analysis_rows(qid)
    with card("la-nodes"):
        card_title("Operators (static graph analysis)", "table_rows", f"{len(rows)} baseline nodes")
        if not rows:
            hint("Per-node rows are not available for this record.")
        else:
            f1, f2, f3 = st.columns([2, 2, 3])
            sts = f1.multiselect("Status", sorted({r["status"] for r in rows}), key="la_st")
            ops = f2.multiselect("Operator type", sorted({r["op_type"] for r in rows}), key="la_op")
            txt = f3.text_input("Search node name", key="la_txt").strip().lower()
            sel = [r for r in rows if (not sts or r["status"] in sts) and (not ops or r["op_type"] in ops) and (not txt or txt in r["name"].lower())]

            def w(r):
                x = r.get("weight")
                return (f"{x['dtype']} · {'per-channel (' + str(x['channels']) + ')' if x['per_channel'] else 'per-tensor'}" if x else "")

            def wscale(r):
                x = r.get("weight")
                return f"{x['scale_min']:.4g}…{x['scale_max']:.4g}" if x else ""

            def a(r):
                x = r.get("activation")
                return (f"{x.get('dtype') or ''} scale {x['scale_min']:.4g}" + (f" zp {x['zero_point_min']}" if "zero_point_min" in x else "")) if x else ""
            df = pd.DataFrame([{"#": r["index"], "Name": r["name"], "Operator": r["op_type"], "Status": r["status"], "Quantized as": r["quantized_as"] or "",
                                "Weight dtype": w(r), "Weight scale range": wscale(r), "Input activation": a(r), "Note": r["note"]} for r in sel])
            st.dataframe(df, hide_index=True, height=min(440, 40 + 35 * max(1, len(df))))
            c1, c2 = st.columns([1, 4])
            c1.download_button("Export CSV", df.to_csv(index=False).encode("utf-8"), file_name=f"layers_{qid}.csv", mime="text/csv", key="la_csv",
                               icon=":material/download:")
            md('<div class="eq-chips" style="margin-top:.4rem">' + "".join(pill(s, STATUS_STYLE.get(s, "neutral"), title=STATUS_HELP.get(s)) for s in STATUS_STYLE) + "</div>")
            hint("Hover a status for its meaning. Weight / activation parameters are read from the scale and zero-point initializers in the quantized file.")

    _runtime(ctx, model, q)


def _runtime(ctx, model, q) -> None:
    with card("la-rt"):
        card_title("Runtime operator profile (ONNX Runtime profiler)", "timer", "kernels, not model nodes")
        md('<div class="eq-hint">Rows are runtime <b>kernels</b> of the optimised graph; one kernel can fuse several model nodes, and one node can map to several kernel events. '
           'Profiler overhead is included, so use shares, not absolute microseconds, for conclusions. Per-layer timing is never estimated - if it is missing it is shown as unavailable.</div>')
        exp = None
        for e in ctx.repo.list_experiments(model_hash=model["sha256"], status="completed", limit=20):
            if (e.get("results") or {}).get("profiles", {}).get(q["variant_id"]):
                exp = e
                break
        prof = exp["results"]["profiles"][q["variant_id"]] if exp else None
        if st.button("Profile this variant now (synthetic input, 30 runs)", key="la_prof_now", icon=":material/timer:"):
            rec = ctx.repo.get_model(q["variant_id"])
            with progress_ui("Profiling…") as (cb, status):
                r = run_task("profile_runtime", {"model_path": rec["file_path"], "threads": 1, "batch_size": 1, "runs": 30,
                                                 "input_source": {"kind": "synthetic", "seed": 0}}, timeout_s=300, on_progress=cb)
                status.update(label="Done" if r.ok else "Failed", state="complete" if r.ok else "error", expanded=False)
            if r.ok:
                prof, exp = r.data, None
                st.session_state["la_fresh_prof"] = (q["variant_id"], r.data)
            else:
                notice("err", "Profiling failed", r.error or "")
        fresh = st.session_state.get("la_fresh_prof")
        if fresh and fresh[0] == q["variant_id"]:
            prof = fresh[1]
        if not prof or not prof.get("available"):
            empty_state("timer_off", "Runtime timings unavailable", "Run a benchmark with “Profile operators” enabled, or press the button above. Nothing is estimated.")
            return
        src = f"from experiment {exp['id']}" if exp else "fresh run (synthetic input)"
        hint(f"Source: {src} · {prof.get('runs_profiled')} runs profiled · total kernel time {prof['total_kernel_us'] / 1000:.2f} ms across runs")
        base_prof = None
        if exp:
            bid = exp["baseline_id"]
            base_prof = exp["results"]["profiles"].get(bid)
        c1, c2 = st.columns(2)
        with c1:
            ops = prof["by_op_type"][:12][::-1]
            fig = go.Figure()
            fig.add_trace(go.Bar(y=[o["op_type"] for o in ops], x=[o["share_pct"] for o in ops], orientation="h", name="INT8 variant",
                                 marker=dict(color=VARIANT_COLORS[0]), hovertemplate="%{y}: %{x:.1f}% of kernel time<extra></extra>"))
            if base_prof and base_prof.get("by_op_type"):
                bmap = {o["op_type"]: o["share_pct"] for o in base_prof["by_op_type"]}
                fig.add_trace(go.Bar(y=[o["op_type"] for o in ops], x=[bmap.get(o["op_type"]) for o in ops], orientation="h", name="FP32 baseline",
                                     marker=dict(color=BASELINE_COLOR), hovertemplate="%{y}: %{x:.1f}% (FP32; same op name only)<extra></extra>"))
            style_fig(fig, 90 + 30 * len(ops), x_title="share of total kernel time (%)")
            fig.update_layout(barmode="group")
            fig.update_yaxes(showgrid=False)
            st.plotly_chart(fig, key="la_rt_fig", config={"displaylogo": False})
            if base_prof:
                hint("FP32 bars appear only for operator names that also exist in the FP32 optimised graph (the INT8 graph uses different kernels).")
        with c2:
            df = pd.DataFrame(prof["kernel_rows"])[["kernel", "op_type", "provider", "calls", "median_us", "share_pct"]]
            df.columns = ["Kernel", "Operator", "Provider", "Calls", "Median (µs)", "Share (%)"]
            st.dataframe(df, hide_index=True, height=min(420, 40 + 35 * len(df)))
            st.download_button("Export kernel CSV", df.to_csv(index=False).encode("utf-8"), file_name=f"kernels_{q['id']}.csv", mime="text/csv", key="la_kcsv",
                               icon=":material/download:")
        hint(prof.get("note", ""))
