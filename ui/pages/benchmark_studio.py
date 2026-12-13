"""Benchmark Studio: equivalent-condition latency / throughput / memory / accuracy measurements."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from core.experiment_manager import compare_io, default_config
from core.isolation import run_task
from ui.components import (card, card_title, chip, empty_state, esc, goto, hint, md, notice, page_header, pill, progress_ui)
from ui.dataset_picker import dataset_picker
from ui.experiment_view import render_experiment
from ui.state import active_model, flash, get_ctx, hardware, latest_experiment, variants_of_active
from utils.formatting import fmt_ts
from utils.validation import ValidationError


def _usable_providers(ctx, model) -> list[str]:
    """Providers that are installed AND can create a session (probed once per model, in a worker)."""
    cache = st.session_state.setdefault("_provider_probe", {})
    if model["id"] not in cache:
        res = run_task("provider_probe", {"probe_model_path": model["file_path"]}, timeout_s=120)
        cache[model["id"]] = [p["provider"] for p in res.data["providers"] if p["usable"]] if res.ok else ["CPUExecutionProvider"]
    return cache[model["id"]] or ["CPUExecutionProvider"]


def render() -> None:
    ctx = get_ctx()
    model = active_model()
    page_header("Benchmark Studio",
                "Measure FP32 and INT8 variants under identical conditions: warm-up, interleaved rounds, monotonic timer, fresh process per run.",
                "speed", model["name"] if model else None)
    if not model:
        empty_state("speed", "Select a model first", "Register a model (or load the sample) and create at least one quantized variant to compare.")
        if st.button("Open Model Lab", type="primary", key="b_to_lab", icon=":material/model_training:"):
            goto("model_lab")
        return
    variants = [v for v in variants_of_active() if Path(v["file_path"]).is_file()]
    if not variants:
        notice("info", "No quantized variants yet", "You can still benchmark the FP32 baseline alone, but the point of this page is comparison - "
               "create a variant in Quantization Studio first.")
        if st.button("Open Quantization Studio", key="b_to_q", icon=":material/tune:"):
            goto("quantization")

    hw = hardware()
    s = ctx.settings
    with card("bsetup"):
        card_title("Setup", "tune", "all variants use identical settings")
        c1, c2 = st.columns([3, 2])
        by_id = {v["id"]: v for v in variants}
        q_labels = {}
        for v in variants:
            q = ctx.repo.get_quantization_for_variant(v["id"])
            q_labels[v["id"]] = (q["label"] if q else v["name"]) + f" · {v['size_bytes'] / 1024:.0f} KB"
        picked = c1.multiselect("Quantized variants to compare against the FP32 baseline", list(by_id), default=list(by_id),
                                format_func=lambda i: q_labels[i], key="b_variants")
        provs = _usable_providers(ctx, model)
        provider = c2.selectbox("Execution provider", provs, index=provs.index(s.default_provider) if s.default_provider in provs else 0, key="b_prov",
                                help="Only providers that are installed and can run this model are listed. CPU runs are host measurements, not edge-device measurements.")
        c3, c4, c5, c6 = st.columns(4)
        max_thr = max(1, int(hw.get("logical_cpus") or 1))
        threads = c3.number_input("Threads", 1, max_thr, min(int(s.default_threads), max_thr), key="b_thr",
                                  help="Intra-op threads. 1 gives the most stable, comparable numbers.")
        batch = c4.number_input("Batch size", 1, 256, int(s.default_batch_size), key="b_batch")
        warm = c5.number_input("Warm-up iterations", 0, 5000, int(s.default_warmup), key="b_warm", help="Run and discarded before timing.")
        iters = c6.number_input("Iterations / round", 5, 100000, int(s.default_iterations), key="b_iters",
                                help="P95 needs ≥20 samples and P99 ≥100 samples in total.")
        c7, c8, c9 = st.columns(3)
        rounds = c7.number_input("Rounds", 1, 50, int(s.default_rounds), key="b_rounds",
                                 help="Each round runs every variant once in its own fresh process; order rotates each round.")
        gopt = c8.selectbox("Graph optimisation", ["all", "extended", "basic", "disabled"], key="b_gopt",
                            help="Same level for every variant. 'all' is ONNX Runtime's default.")
        profile = c9.toggle("Profile operators after timing", value=True, key="b_prof",
                            help="Separate short run with ONNX Runtime's profiler; never mixed into the latency numbers.")
        from core.memory_profiler import default_pin_cpu
        c10, c11 = st.columns(2)
        auto_pin = default_pin_cpu(hw.get("logical_cpus"), hw.get("physical_cpus")) if int(threads) == 1 else None
        pin = c10.toggle(f"Pin each run to one CPU core (core {auto_pin})" if auto_pin is not None else "Pin to one CPU core (needs 1 thread)",
                         value=auto_pin is not None, disabled=auto_pin is None, key="b_pin",
                         help="Keeps every round on the same logical CPU so hybrid P/E-core scheduling cannot add run-to-run noise. Recorded with the results.")
        boost = c11.toggle("Slightly raise worker priority (above normal)", value=True, key="b_boost",
                           help="Reduces interference from other programs. Never real-time priority.")
        n_proc = int(rounds) * (1 + len(picked))
        hint(f"This will launch {n_proc} isolated worker processes ({rounds} rounds × {1 + len(picked)} variants). "
             f"Timed region = session.run() only (excludes loading, preprocessing, postprocessing).")

    with card("binput"):
        card_title("Input data & accuracy", "dataset")
        input_kind = st.radio("Timing input", ["synthetic", "dataset"], horizontal=True, key="b_input",
                              format_func=lambda k: {"synthetic": "Synthetic random tensor (fixed seed · latency only)", "dataset": "Real dataset batches"}[k])
        input_source = {"kind": "synthetic", "seed": 0}
        inputs = ctx.library.full_info(model["id"])["inputs"]
        if input_kind == "dataset":
            pk = dataset_picker("binp", "evaluation", inputs, n_samples=int(batch) * 8, batch_size=int(batch))
            if pk:
                input_source = {"kind": "dataset", "path": pk["path"], "preprocess": pk["preprocess"], "seed": 0, "pool_batches": 8}
            else:
                input_source = None
        st.divider()
        do_acc = st.toggle("Evaluate accuracy (needs a labelled dataset)", value=False, key="b_acc")
        acc_cfg = {"enabled": False}
        if do_acc:
            pk = dataset_picker("bacc", "evaluation", inputs, n_samples=100, batch_size=32, require_labels=True)
            lim = st.number_input("Limit evaluated samples (0 = all)", 0, 1_000_000, 0, key="b_acc_lim")
            if pk:
                acc_cfg = {"enabled": True, "dataset_path": pk["path"], "preprocess": pk["preprocess"], "limit": int(lim) or None, "eval_batch_size": 32}
            else:
                acc_cfg = None
            hint("Accuracy = top-1 (and top-5 for >5 classes) against ground-truth labels, same samples/preprocessing for every variant. "
                 "Without labels, accuracy is reported as unavailable - never estimated.")
        else:
            hint("Accuracy stays “unavailable” unless you provide a labelled dataset.")

    ready = input_source is not None and acc_cfg is not None
    c_a, c_b = st.columns([3, 2])
    name = c_a.text_input("Experiment name (optional)", key="b_name", placeholder="e.g. static QDQ vs dynamic, 1 thread")
    auto_export = c_b.toggle("Also write metrics CSV + JSON to the reports folder", value=False, key="b_export",
                             help=f"Output directory: {ctx.settings.reports_dir} (change it in Settings).")
    if st.button("Run benchmark experiment", type="primary", disabled=not ready, key="b_run", icon=":material/play_arrow:"):
        cfg = default_config()
        cfg.update({"provider": provider, "threads": int(threads), "graph_opt": gopt, "batch_size": int(batch), "warmup": int(warm),
                    "iterations": int(iters), "rounds": int(rounds), "input_source": input_source, "accuracy": acc_cfg,
                    "profile_runtime": bool(profile), "pin_cpu": auto_pin if pin else None, "raise_priority": bool(boost)})
        exp_id = None
        with progress_ui("Running experiment…") as (cb, status):
            try:
                exp_id = ctx.experiments.run_experiment(name=name or None, baseline_id=model["id"], variant_ids=list(picked), config=cfg, progress=cb)
                exp = ctx.repo.get_experiment(exp_id)
                status.update(label=f"Experiment {exp['status']}", state="complete" if exp["status"] == "completed" else "error",
                              expanded=False)
            except ValidationError as exc:
                status.update(label="Cannot start", state="error")
                notice("err", "Experiment could not start", str(exc))
        if exp_id and auto_export:
            try:
                from core.report_generator import ReportGenerator
                gen = ReportGenerator(ctx.settings, ctx.repo, ctx.artifacts)
                ctx.artifacts.report_path(f"{exp_id}_metrics.csv").write_text(gen.metrics_csv(exp_id), encoding="utf-8")
                ctx.artifacts.report_path(f"{exp_id}.json").write_text(gen.experiment_json(exp_id), encoding="utf-8")
            except ValidationError as exc:
                notice("warn", "Auto-export skipped", str(exc))
        if exp_id:
            st.session_state["last_experiment_id"] = exp_id
            st.session_state["selected_experiment_id"] = exp_id
            st.rerun()

    # ---- results ----------------------------------------------------------------------------------
    exps = ctx.repo.list_experiments(model_hash=model["sha256"], limit=30)
    if not exps:
        with card("bnoexp"):
            empty_state("query_stats", "No experiments for this model yet", "Configure the run above and press “Run benchmark experiment”. Results are saved locally and persist across restarts.")
        return
    ids = [e["id"] for e in exps]
    want = st.session_state.get("selected_experiment_id")
    idx = ids.index(want) if want in ids else 0
    labels = {e["id"]: f"{e['id']} · {fmt_ts(e['created_at'])} · {e['status']}" + (f" · {e['name']}" if e.get("name") else "") for e in exps}
    pick = st.selectbox("Experiment", ids, index=idx, format_func=lambda i: labels[i], key="b_pick_exp")
    st.session_state["selected_experiment_id"] = pick
    render_experiment(ctx.repo.get_experiment(pick), key="bres")
