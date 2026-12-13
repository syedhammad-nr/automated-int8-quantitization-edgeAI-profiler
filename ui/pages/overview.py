"""Overview dashboard - every number is derived from stored experiments."""
from __future__ import annotations

import streamlit as st

from core.hardware_detector import TARGET_PROFILES, assess_edge_readiness, int8_hardware_note
from core.model_inspector import estimate_peak_activation_bytes
from ui import charts
from ui.components import (stat_strip, Raw, bar_row, card, card_title, check_item, chip, empty_state, esc, fmt_delta_cell, goto, hero, hint,
                           html_table, icon, kpi, kpi_grid, md, notice, page_header, pill, progress_ui, status_pill, table_view)
from ui.state import active_model, flash, get_ctx, hardware, latest_experiment, variant_order, variants_of_active
from utils.formatting import fmt_bytes, fmt_count, fmt_ms, fmt_pct, fmt_ts, MISSING
from utils.validation import short_hash


def _headline(res: dict, acc: dict | None):
    """The non-baseline variant with the lowest measured median latency (or None)."""
    vs = [v for v in res["variants"].values() if not v["is_baseline"] and v["status"] == "completed" and v["median_ms"]]
    base = next((v for v in res["variants"].values() if v["is_baseline"]), None)
    return (min(vs, key=lambda v: v["median_ms"]) if vs else None), base


def _load_sample() -> None:
    ctx = get_ctx()
    with progress_ui("Generating the sample model (first run trains a small CNN, ~1–3 minutes)…") as (cb, status):
        try:
            rec, created, manifest = ctx.library.register_sample(progress=cb)
            st.session_state["active_model_id"] = rec["id"]
            status.update(label="Sample model ready", state="complete", expanded=False)
            flash("sample", "Sample model loaded" if created else "Sample model already registered",
                  "This is a small CNN trained on a SYNTHETIC shapes dataset. Results demonstrate the workflow; they are not real-world benchmarks.")
        except Exception as exc:  # noqa: BLE001
            status.update(label="Could not load the sample model", state="error")
            notice("err", "Sample model could not be created", "Check disk space and that the project folder is writable.", detail=str(exc))
            return
    st.rerun()


def render() -> None:
    ctx = get_ctx()
    model = active_model()
    hw = hardware()
    stats = ctx.repo.dashboard_stats()
    page_header("Overview", "Live summary of your quantization experiments. Every figure below comes from stored measurements.",
                "grid_view", model["name"] if model else None)

    # ---------------------------------------------------------------- empty database ----
    if not model:
        with card("onboard"):
            md(f'<div class="eq-card-title"><div class="left">{icon("rocket_launch")}<span>Welcome to EdgeQuant Studio</span></div></div>'
               '<div class="eq-body">Nothing is registered yet, so there are no measurements to show. Nothing on this dashboard is ever '
               'pre-filled: it stays empty until you run real experiments.</div>')
            from ui.components import steps
            steps([("Add a model", "Generate the sample CNN or register your own ONNX file.", False),
                   ("Quantize", "Create real INT8 variants with ONNX Runtime.", False),
                   ("Benchmark", "Measure latency, size, memory and accuracy.", False),
                   ("Decide & export", "Get an evidence-based recommendation and a PDF report.", False)])
            c1, c2, _ = st.columns([2, 2, 1])
            if c1.button("Load Sample Model", type="primary", icon=":material/folder_special:", key="ov_sample_empty"):
                _load_sample()
            if c2.button("Open Model Lab", icon=":material/model_training:", key="ov_modellab_empty"):
                goto("model_lab")
        _recent_and_issues(ctx)
        return

    info = model["info"]
    variants = variants_of_active()
    exp = latest_experiment(model)
    sample_chip = pill("sample run", "sample", "science") if model.get("is_sample") else ""

    # ----------------------------------------------------------------------- hero ----
    with hero("overview"):
        left, right = st.columns([3, 2])
        with left:
            inputs = info.get("inputs") or []
            shape = " × ".join(str(d) for d in (inputs[0]["shape"] or [])) if inputs else MISSING
            chips = "".join([
                chip(f"Opset {info.get('opset')}") if info.get("opset") else "",
                chip(f"{fmt_count(info.get('parameter_count'))} params"),
                chip(shape, "hl"), chip(f"SHA256: {short_hash(model['sha256'], 10)}…", "dim"),
            ])
            pills = " ".join([status_pill(model["validation"]["status"]) if model.get("validation") else "",
                              pill(f"{len(variants)} INT8 variant{'s' if len(variants) != 1 else ''}", "ok" if variants else "neutral"),
                              pill("Verified offline engine", "violet", "verified"), sample_chip])
            md(f'<div class="eq-chips" style="position:relative;z-index:1"><span class="eq-hero-title">{esc(model["name"])}</span>{chips}</div>'
               f'<div class="eq-chips" style="margin-top:.5rem;position:relative;z-index:1">{pills}</div>')
        with right:
            b1, b2 = st.columns(2)
            models = ctx.library.baselines()
            with b1.popover("Switch model", icon=":material/swap_horiz:", width="stretch"):
                ids = [m["id"] for m in models]
                names = {m["id"]: m["name"] for m in models}
                pick = st.radio("Registered models", ids, index=ids.index(model["id"]), format_func=lambda i: names[i], key="ov_switch")
                if pick != model["id"]:
                    st.session_state["active_model_id"] = pick
                    st.rerun()
            if b2.button("Load Sample Model", icon=":material/folder_special:", key="ov_sample", width="stretch"):
                _load_sample()
            if st.button("Start New Experiment", type="primary", icon=":material/play_circle:", key="ov_new_exp", width="stretch"):
                goto("benchmark" if variants else "quantization")
        ts = latest_experiment(model, ("completed", "incomplete", "failed", "running"))
        run_txt = ts["id"] if ts else "no experiment yet"
        md(f'<div class="eq-ribbon"><div class="grp"><span class="item"><span class="eq-dot"></span>ONNX Runtime {esc(hw.get("onnxruntime"))} (local)</span>'
           f'<span class="slash">/</span><span class="item">{icon("terminal")}CPU: {esc(hw.get("cpu_model") or hw.get("machine"))}'
           f' · {esc(hw.get("logical_cpus"))} logical</span><span class="slash">/</span>'
           f'<span class="item">{icon("memory")}RAM {esc(fmt_bytes(hw.get("ram_available_bytes")))} free / {esc(fmt_bytes(hw.get("ram_total_bytes")))}</span></div>'
           f'<div class="grp"><span>Latest experiment:</span><span style="color:#bcc9cd">{esc(run_txt)}</span></div></div>')

    # ------------------------------------------------------------- aggregate stats ----
    bl, bs = stats["best_latency_improvement"], stats["best_size_reduction"]
    latest = stats["latest_experiment"]
    stat_strip([
        ("Models registered", stats["models"], "FP32 baselines", ""),
        ("Quantized models", stats["quantizations_ok"], f"{stats['quantizations_failed']} failed attempts", ""),
        ("Completed experiments", stats["experiments_completed"], f"{stats['experiments_failed']} failed / incomplete", ""),
        ("Best latency gain", fmt_pct(bl, 1, True) if bl is not None else None, "best measured, any run", "good" if bl and bl > 0 else "bad"),
        ("Best size reduction", fmt_pct(bs, 1, True) if bs is not None else None, "best measured, any run", "good" if bs and bs > 0 else ""),
        ("Latest experiment", latest["status"].upper() if latest else None, fmt_ts(latest["created_at"]) + (" · sample" if latest["is_sample"] else "") if latest else "no runs yet", ""),
    ])

    if not exp:
        with card("noexp"):
            empty_state("query_stats", "No completed experiment for this model yet",
                        "Create an INT8 variant in Quantization Studio, then run a benchmark in Benchmark Studio. "
                        "The comparison charts, KPIs and coverage panels below will fill with the measured results.")
            c1, c2, _ = st.columns([1, 1, 3])
            if c1.button("Open Quantization Studio", type="primary", key="ov_to_q", icon=":material/tune:"):
                goto("quantization")
            if c2.button("Open Benchmark Studio", key="ov_to_b", icon=":material/speed:"):
                goto("benchmark")
        _recent_and_issues(ctx)
        return

    res, acc = exp["results"], exp.get("accuracy")
    order = variant_order(model["id"])
    head, base = _headline(res, acc)
    if exp.get("is_sample"):
        notice("sample", "Sample run", "This experiment used the synthetic sample model/data. Numbers are real measurements of that sample, "
               "not a statement about real-world models.")

    # -------------------------------------------------------------------- KPI grid ----
    if head and base:
        comp = res["comparisons"].get(head["variant_id"], {})
        li, tp, sr = comp.get("latency_improvement_pct"), comp.get("throughput_improvement_pct"), comp.get("size_reduction_pct")
        a_head = (acc or {}).get("variants", {}).get(head["variant_id"], {}) if acc else {}
        a_base = (acc or {}).get("variants", {}).get(base["variant_id"], {}) if acc else {}
        lat = head.get("latency") or {}
        faster = li is not None and li > 0
        top1_cards = kpi("Top-1 accuracy", f"{a_head['top1'] * 100:.2f}" if a_head.get("available") else None, "%" if a_head.get("available") else "",
                         sub=(f"{a_base['top1'] * 100:.2f}% FP32 baseline" if a_base.get("available") else "no labelled dataset evaluated"),
                         badge=(f"{a_head['top1_delta_abs'] * 100:+.2f} pt" if a_head.get("top1_delta_abs") is not None else None),
                         badge_kind="ok" if (a_head.get("top1_delta_abs") or 0) >= -0.005 else "warn",
                         foot=[f"n={a_head.get('n_evaluated')}" if a_head.get("n_evaluated") else "n/a",
                               "synthetic data" if (acc or {}).get("dataset", {}) and (acc or {}).get("dataset", {}).get("synthetic") else "user dataset"] if a_head.get("available") else ["accuracy unavailable"],
                         title="Top-1 accuracy of the headline variant on the evaluation set; delta is in percentage points vs FP32.")
        kpi_grid([
            kpi("Median latency (P50)", f"{head['median_ms']:.3f}", "ms", sub=f"{base['median_ms']:.3f} ms FP32 baseline",
                badge=f"{li:+.1f}% {'faster' if faster else 'slower'}" if li is not None else None, badge_kind="ok" if faster else "err",
                foot=[f"P95: {fmt_ms(head['p95_ms'])}" if head["p95_ms"] else "P95: n/a",
                      (f"Jitter: ±{lat['round_median_std_ms']:.3f}ms" if lat.get("round_median_std_ms") is not None else "Jitter: n/a")],
                title="Median inference latency of the fastest quantized variant (inference only). Jitter = std-dev of per-round medians."),
            kpi("Model size", f"{head['size_bytes'] / 1048576:.2f}", "MB", sub=f"{base['size_bytes'] / 1048576:.2f} MB FP32 baseline",
                badge=f"{sr:+.1f}% size" if sr is not None else None, badge_kind="ok" if sr and sr > 0 else "err",
                foot=[f"Saved: {(base['size_bytes'] - head['size_bytes']) / 1048576:.2f} MB"]),
            kpi("Inference throughput", f"{head['throughput_sps']:.1f}", "sps", sub=f"{base['throughput_sps']:.1f} sps FP32 baseline",
                badge=f"{tp:+.1f}%" if tp is not None else None, badge_kind="ok" if tp and tp > 0 else "err",
                foot=[f"Batch: {head.get('batch_size')}", f"N={lat.get('n')} samples × {lat.get('rounds')} rounds"]),
            top1_cards,
        ])
        md(f'<div class="eq-hint" style="margin:-0.5rem 0 1rem 0">Headline variant: <b>{esc(head["label"])}</b> (lowest median latency of '
           f'{len([v for v in res["variants"].values() if not v["is_baseline"]])} variant(s)) from experiment <code>{esc(exp["id"])}</code>. '
           f'A negative gain means slower than FP32 on this host.</div>')
        if li is not None and li <= 0:
            notice("warn", "INT8 was not faster here", "The fastest quantized variant is slower than FP32 on this host. This is a real result: small "
                   "models, missing integer SIMD, or activation-quantization overhead can erase INT8 gains. See Recommendations for next steps.")
    else:
        kpi_grid([kpi("Median latency (P50)", f"{base['median_ms']:.3f}" if base else None, "ms", sub="FP32 baseline only"),
                  kpi("Model size", f"{base['size_bytes'] / 1048576:.2f}" if base else None, "MB", sub="FP32 baseline only"),
                  kpi("Throughput", f"{base['throughput_sps']:.1f}" if base else None, "sps", sub="FP32 baseline only"),
                  kpi("Top-1 accuracy", None, sub="no quantized variant yet")])

    # ---------------------------------------------------------- charts + side panels ----
    left, right = st.columns([7, 5], gap="large")
    with left:
        with card("cmp"):
            card_title("FP32 vs INT8 comparison", "compare_arrows", f"experiment {exp['id']}")
            t1, t2, t3, t4 = st.tabs(["Latency", "Model size", "Throughput", "Accuracy"])
            with t1:
                fig, df = charts.latency_bars(res, order)
                st.plotly_chart(fig, key="ov_lat", config={"displaylogo": False})
                table_view(df)
            with t2:
                fig, df = charts.size_bars(res, order)
                st.plotly_chart(fig, key="ov_size", config={"displaylogo": False})
                table_view(df)
            with t3:
                fig, df = charts.throughput_bars(res, order)
                st.plotly_chart(fig, key="ov_tp", config={"displaylogo": False})
                table_view(df)
            with t4:
                out = charts.accuracy_delta(res, acc)
                if out:
                    st.plotly_chart(out[0], key="ov_accd", config={"displaylogo": False})
                    table_view(out[1])
                    hint("Bars show the change in top-1 accuracy versus the FP32 baseline on identical samples.")
                else:
                    empty_state("rule", "Accuracy was not measured", "Select a labelled evaluation dataset in Benchmark Studio to measure the accuracy change.")
    with right:
        _coverage_panel(ctx, model, head)
        _feasibility_panel(ctx, model, head, base)

    _recent_and_issues(ctx)


def _coverage_panel(ctx, model, head) -> None:
    with card("coverage"):
        card_title("Operator quantization coverage", "layers")
        if not head:
            hint("Run an experiment with a quantized variant to see coverage.")
            return
        q = ctx.repo.get_quantization_for_variant(head["variant_id"])
        an = ((q or {}).get("result") or {}).get("analysis")
        if not an:
            hint("No coverage analysis stored for this variant.")
            return
        c = an["counts"]
        pct = an.get("coverage_pct")
        md(f'<div class="eq-card-title"><div class="eq-hint">{c["quantized"]} of {an["coverage_denominator"]} eligible graph nodes quantized '
           f'({c["folded"]} folded activations, {c["excluded"]} excluded, {c["unsupported"]} unsupported of {c["total_nodes"]} total)</div>'
           f'<span style="font-family:var(--eq-mono);font-weight:700;color:#4cd7f6">{fmt_pct(pct, 1)}</span></div>')
        md(bar_row("quantized / eligible", f"{c['quantized']}/{an['coverage_denominator']}", pct or 0, "#4cd7f6", tall=False))
        ints = (((q or {}).get("result") or {}).get("optimized_graph") or {}).get("integer_kernel_ops") or {}
        chips = "".join(chip(f"{k} ×{v}", "hl") for k, v in ints.items()) or chip("no integer kernels detected", "dim")
        md(f'<div class="eq-hint" style="margin:.4rem 0">Integer kernels in ONNX Runtime\'s optimized graph (evidence of integer execution):</div><div class="eq-chips">{chips}</div>')
        hint("Denominator = eligible nodes that survive quantization (folded activations removed). Q/DQ nodes alone are not proof of integer execution.")


def _feasibility_panel(ctx, model, head, base) -> None:
    with card("feas"):
        prof_key = st.session_state.get("target_profile", "generic_cpu")
        prof = TARGET_PROFILES.get(prof_key, TARGET_PROFILES["generic_cpu"])
        card_title("Target feasibility (estimate)", "developer_board", prof["label"])
        subject = head or base
        if not subject:
            hint("No measurements yet.")
            return
        rec = ctx.repo.get_model(subject["variant_id"])
        try:
            full = ctx.library.full_info(subject["variant_id"])
        except Exception:  # noqa: BLE001
            full = {}
        act = estimate_peak_activation_bytes(full) if full else {"peak_bytes": None}
        res = assess_edge_readiness(
            prof, model_size_bytes=subject["size_bytes"], activation_estimate_bytes=act.get("peak_bytes"),
            measured_peak_rss_mb=subject.get("peak_rss_mb"), measured_rss_increase_mb=subject.get("rss_increase_mb"),
            uses_contrib_ops=bool(rec and any(d not in ("ai.onnx", "ai.onnx.ml") for d in (rec["info"].get("domain_histogram") or {}))),
            has_dynamic_inputs=bool(rec and rec["info"].get("has_dynamic_inputs")), usable_fraction=0.6, latency_ms=subject["median_ms"],
            latency_limit_ms=None)
        verdicts = {"likely_fits": ("ok", "likely fits"), "needs_lighter_runtime": ("warn", "needs lighter runtime"),
                    "does_not_fit": ("err", "does not fit"), "unknown": ("neutral", "unknown")}
        k, t = verdicts[res["verdict"]]
        md(f'<div style="margin-bottom:.5rem">{pill(t, k)} {pill("estimate", "violet")}</div><div class="eq-hint">{esc(res["explanation"])}</div>')
        md("".join(check_item(c["status"], c["item"], c["detail"], c["kind"]) for c in res["checklist"]))
        hint("Edge-device performance has not been verified on physical hardware.")


def _recent_and_issues(ctx) -> None:
    exps = ctx.repo.list_experiments(limit=8)
    with card("recent"):
        card_title("Recent experiments", "history", f"{len(exps)} shown")
        if not exps:
            empty_state("history", "No experiments recorded", "Completed and failed runs appear here, newest first.")
        else:
            rows, classes = [], []
            for e in exps:
                vs = ctx.repo.get_experiment_variants(e["id"])
                best = max((v for v in vs if not v["is_baseline"] and v["latency_improvement_pct"] is not None),
                           key=lambda v: v["latency_improvement_pct"], default=None)
                base = next((v for v in vs if v["is_baseline"]), None)
                rows.append([
                    (e["id"], "acc"), Raw(esc(e["model_name"] or "—") + (" " + pill("sample", "sample") if e["is_sample"] else "")),
                    (best["label"] if best else "—", "dim"),
                    f"{best['median_ms']:.3f} ms" if best and best["median_ms"] else MISSING,
                    fmt_delta_cell(best["latency_improvement_pct"] if best else None),
                    f"{best['throughput_sps']:.1f}" if best and best["throughput_sps"] else MISSING,
                    fmt_delta_cell(best["size_reduction_pct"] if best else None),
                    (f"{best['top1'] * 100:.2f}%" if best and best["top1"] is not None else "n/a", "" if best and best["top1"] is not None else "dim"),
                    Raw(status_pill(e["status"])), fmt_ts(e["created_at"])])
                classes.append("bad-row" if e["status"] in ("failed",) else "")
            html_table(["Run ID", "Model", "Best variant", "P50", "Latency Δ", "Samples/s", "Size Δ", "Top-1", "Status", "Created"],
                       rows, num_cols=(3, 4, 5, 6, 7), row_classes=classes)
            hint("Latency Δ: positive = faster than FP32. Size Δ: positive = smaller.")
    quants = ctx.repo.list_quantizations(status="failed")[:3]
    problems = []
    for e in ctx.repo.list_experiments(limit=20):
        if e["status"] in ("failed", "incomplete"):
            problems.append(("err" if e["status"] == "failed" else "warn", f"Experiment {e['id']} {e['status']}", "; ".join((e.get("errors") or [])[:2])))
    for q in quants:
        problems.append(("err", f"Quantization failed ({q['label']})", q.get("error") or ""))
    if problems:
        with card("issues"):
            card_title("Recent errors and warnings", "warning")
            for kind, title, body in problems[:5]:
                notice(kind, title, body)
