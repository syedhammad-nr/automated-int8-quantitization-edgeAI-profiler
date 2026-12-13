"""Shared rendering of one stored experiment (used by Benchmark Studio and Experiment History)."""
from __future__ import annotations

from typing import Any

import streamlit as st

from ui import charts
from ui.components import (Raw, card, card_title, chip, empty_state, esc, fmt_delta_cell, hint, html_table, kpi, kpi_grid, kv, md, notice,
                           pill, status_pill, table_view)
from ui.state import get_ctx, variant_order
from utils.formatting import fmt_bytes, fmt_ms, fmt_pct, fmt_ts, MISSING


def render_experiment(exp: dict[str, Any], key: str) -> None:
    ctx = get_ctx()
    res, acc, cfg, env = exp.get("results"), exp.get("accuracy"), exp.get("config") or {}, exp.get("environment") or {}
    md(f'<div class="eq-chips">{status_pill(exp["status"])}{chip(exp["id"], "hl")}{chip(fmt_ts(exp["created_at"]), "dim")}'
       f'{pill("sample run", "sample", "science") if exp.get("is_sample") else ""}'
       f'{chip("re-run of " + exp["rerun_of"], "dim") if exp.get("rerun_of") else ""}</div>')
    for w in exp.get("warnings") or []:
        notice("sample" if "SYNTHETIC" in w else "info", w if len(w) < 90 else "Note", "" if len(w) < 90 else w)
    for e in exp.get("errors") or []:
        notice("err", "Error recorded during the run", e)
    if exp["status"] == "failed" and exp.get("notes"):
        notice("err", "The experiment failed", "No valid measurements were stored for the failed parts.", detail=exp["notes"])
    if not res:
        empty_state("error", "No results stored", "This experiment did not produce measurements.")
        return

    order = variant_order(exp["baseline_id"]) if exp.get("baseline_id") else []
    variants = [v for v in res["variants"].values()]
    variants.sort(key=lambda v: (not v["is_baseline"], v["label"]))
    base = next((v for v in variants if v["is_baseline"]), None)

    # ---- table --------------------------------------------------------------------------------
    with card(f"{key}-table"):
        card_title("Measured results", "table_chart", f"{res['config'].get('rounds')} rounds × {res['config'].get('iterations')} iterations · batch {res['config'].get('batch_size')}")
        rows, classes = [], []
        for v in variants:
            comp = res["comparisons"].get(v["variant_id"], {})
            a = ((acc or {}).get("variants") or {}).get(v["variant_id"], {})
            lat = v.get("latency") or {}
            failed = v["status"] != "completed"
            rows.append([
                (v["label"], "acc" if v["is_baseline"] else ""),
                Raw(status_pill(v["status"])),
                fmt_ms(v["median_ms"]), fmt_ms(v["p95_ms"]) if v["p95_ms"] else ("n/a", "dim"),
                f"{v['throughput_sps']:.1f}" if v["throughput_sps"] else MISSING,
                fmt_bytes(v["size_bytes"]),
                ("—", "dim") if v["is_baseline"] else fmt_delta_cell(comp.get("latency_improvement_pct")),
                ("—", "dim") if v["is_baseline"] else fmt_delta_cell(comp.get("size_reduction_pct")),
                (f"{a['top1'] * 100:.2f}%" if a.get("available") and a.get("top1") is not None else "n/a", "" if a.get("available") else "dim"),
                (f"{a['top1_delta_abs'] * 100:+.2f} pt" if a.get("top1_delta_abs") is not None else "—",
                 "" if a.get("top1_delta_abs") is None else ("good" if a["top1_delta_abs"] >= -0.005 else "bad")),
                f"{v['peak_rss_mb']:.0f} MB" if v.get("peak_rss_mb") else "n/a",
                f"{(lat.get('round_cv') or 0) * 100:.1f}%" if lat.get("round_cv") is not None else "n/a",
                lat.get("n") or MISSING])
            classes.append("bad-row" if failed else "")
        html_table(["Variant", "Status", "Median", "P95", "Samples/s", "Size", "Latency Δ", "Size Δ", "Top-1", "Top-1 Δ", "Peak RSS", "Run CV", "N"],
                   rows, num_cols=(2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), row_classes=classes)
        hint("Latency Δ > 0 = faster than FP32; Size Δ > 0 = smaller. Run CV = coefficient of variation of per-round medians. "
             "Peak RSS is host-process memory (includes the Python + ONNX Runtime baseline). Missing values show “n/a”/“—”; they are never zero.")
        for vid, comp in res["comparisons"].items():
            if comp.get("within_noise"):
                lbl = res["variants"][vid]["label"]
                notice("warn", f"{lbl}: latency difference is within measurement noise",
                       "The median differs from FP32 by less than 2× the run-to-run standard deviation, so no reliable speed difference can be claimed. "
                       "Increase rounds/iterations or pin threads to resolve it.")
        for vid, v in res["variants"].items():
            if v["status"] == "incomplete":
                notice("warn", f"{v['label']}: only {v['rounds_completed']}/{v['rounds_requested']} rounds completed", "Statistics use the completed rounds only.")
            if v["status"] == "failed":
                notice("err", f"{v['label']}: no benchmark round succeeded", "; ".join(str(e["error"]) for e in v["errors"][:2]))

    # ---- charts --------------------------------------------------------------------------------
    with card(f"{key}-charts"):
        card_title("Charts", "monitoring", "table view available under each chart")
        names = ["Latency", "Throughput", "Model size", "Accuracy ↔ latency", "Accuracy ↔ size", "Distribution", "Run-to-run", "Trade-off"]
        tabs = st.tabs(names)
        def put(tab, out, k: str, why: str = "") -> None:
            with tab:
                if out is None:
                    empty_state("insights", "Not available", why or "The data needed for this chart was not recorded.")
                else:
                    fig, df = out
                    st.plotly_chart(fig, key=f"{key}_{k}", config={"displaylogo": False})
                    table_view(df)
        put(tabs[0], charts.latency_bars(res, order), "lat")
        with tabs[0]:
            hint("Bar = median latency; whisker = P95 (shown only with ≥20 samples). Value under each name is the exact median.")
        put(tabs[1], charts.throughput_bars(res, order), "tp")
        put(tabs[2], charts.size_bars(res, order), "size")
        put(tabs[3], charts.scatter(res, acc, order, "latency", "accuracy"), "al", "Accuracy requires a labelled evaluation dataset (none was evaluated).")
        put(tabs[4], charts.scatter(res, acc, order, "size", "accuracy"), "as", "Accuracy requires a labelled evaluation dataset (none was evaluated).")
        put(tabs[5], charts.latency_distribution(res, order), "dist", "Raw samples were not stored for this run (very large run).")
        put(tabs[6], charts.round_variability(res, order), "var", "Needs at least two completed rounds.")
        trade = charts.scatter(res, acc, order, "latency", "accuracy") or charts.scatter(res, acc, order, "latency", "size")
        put(tabs[7], trade, "trade", "No trade-off data.")
        with tabs[7]:
            hint("Marker area = model size. Further left = faster; higher = more accurate (accuracy axis only when a labelled dataset was evaluated).")

    # ---- measurement metadata ---------------------------------------------------------------------
    with card(f"{key}-meta"):
        card_title("Measurement conditions", "science")
        c1, c2 = st.columns(2)
        with c1:
            kv([("Provider", ", ".join(sorted({v["provider"] for v in variants if v.get("provider")})) or MISSING),
                ("Threads / graph optimisation", f"{res['config'].get('threads')} / {res['config'].get('graph_opt')}"),
                ("Warm-up / iterations / rounds", f"{res['config'].get('warmup')} / {res['config'].get('iterations')} / {res['config'].get('rounds')}"),
                ("Batch size", res["config"].get("batch_size")),
                ("Input source", (base or {}).get("input_meta", {}).get("note") or (base or {}).get("input_meta", {}).get("dataset_name") or "synthetic"),
                ("Wall-clock for run", f"{res.get('wall_seconds', 0):.1f} s")])
        with c2:
            kv([("CPU", env.get("cpu_model")), ("Cores (phys / logical)", f"{env.get('physical_cpus')} / {env.get('logical_cpus')}"),
                ("RAM total / avail.", f"{fmt_bytes(env.get('ram_total_bytes'))} / {fmt_bytes(env.get('ram_available_bytes'))}"),
                ("OS", f"{env.get('os')} {env.get('os_release')}"), ("Python / ORT", f"{env.get('python')} / {env.get('onnxruntime')}"),
                ("Detected ISA", ", ".join(f"{k}" for k, v in (env.get("isa") or {}).items() if v) or "none detected / not queryable")])
        with st.expander("Measurement protocol (what is and is not timed)"):
            for line in res.get("protocol", []):
                md(f'<div class="eq-body">• {esc(line)}</div>')
        og = res.get("optimized_graphs") or {}
        if og:
            with st.expander("Integer kernels in ONNX Runtime's optimised graphs"):
                for vid, g in og.items():
                    lbl = res["variants"][vid]["label"]
                    ints = ", ".join(f"{k}×{n}" for k, n in (g.get("integer_kernel_ops") or {}).items()) or "none"
                    md(f'<div class="eq-body"><b>{esc(lbl)}</b>: {esc(ints)} · Q/DQ nodes remaining: {g.get("quantize_dequantize_remaining")}</div>')
        dev_rows = []
        for vid, a in ((acc or {}).get("variants") or {}).items():
            od = a.get("output_deviation")
            if od and vid in res["variants"]:
                dev_rows.append([res["variants"][vid]["label"], f"{od['max_abs_diff']:.4f}", f"{od['rmse']:.4f}",
                                 f"{od['cosine_similarity']:.5f}" if od.get("cosine_similarity") is not None else MISSING,
                                 f"{od['top1_agreement'] * 100:.2f}%" if od.get("top1_agreement") is not None else MISSING])
        if dev_rows:
            md('<div class="eq-hint" style="margin-top:.75rem"><b>Output deviation vs FP32</b> - numerical difference of the output tensors on the evaluation set. '
               'This is <b>not</b> accuracy.</div>')
            html_table(["Variant", "Max |Δ|", "RMSE", "Cosine sim.", "Top-1 agreement"], dev_rows, num_cols=(1, 2, 3, 4))
        for vid, a in ((acc or {}).get("variants") or {}).items():
            if a.get("errors"):
                notice("warn", f"Evaluation errors ({res['variants'].get(vid, {}).get('label', vid)})", "; ".join(a["errors"][:5]))
        if acc and acc.get("dataset"):
            ds = acc["dataset"]
            hint(f"Accuracy dataset: {ds.get('name')} · {ds.get('n_samples')} samples · id {str(ds.get('identifier'))[:16]} · "
                 f"{'SYNTHETIC' if ds.get('synthetic') else 'user-provided'}")
