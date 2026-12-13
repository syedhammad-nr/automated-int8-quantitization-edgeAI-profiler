"""Quantization Studio: real INT8 post-training quantization with ONNX Runtime."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from core.isolation import run_task
from core.quantization_engine import (ACTIVATION_TYPES, QuantConfig, WEIGHT_TYPES, _registries, runtime_versions,
                                      supported_op_types, validate_config)
from ui.components import (Raw, bar_row, card, card_title, chip, empty_state, esc, goto, hint, html_table, icon, kpi, kpi_grid, kv, md,
                           notice, page_header, pill, progress_ui, status_pill, steps)
from ui.dataset_picker import dataset_picker
from ui.state import active_model, flash, get_ctx
from utils.formatting import fmt_bytes, fmt_duration, fmt_pct, fmt_ts, MISSING


def render() -> None:
    ctx = get_ctx()
    model = active_model()
    page_header("Quantization Studio",
                "Create genuine INT8 models with ONNX Runtime - dynamic or static post-training quantization - then validate, run and compare them.",
                "tune", model["name"] if model else None)
    if not model:
        empty_state("tune", "Select a model first", "Quantization needs a validated FP32 ONNX model. Register one in Model Lab or load the sample.")
        c1, _ = st.columns([1, 4])
        if c1.button("Open Model Lab", type="primary", icon=":material/model_training:", key="q_to_lab"):
            goto("model_lab")
        return

    info_full = ctx.library.full_info(model["id"])
    variants = ctx.repo.list_quantizations(baseline_id=model["id"])
    done_ok = any(v["status"] == "completed" for v in variants)
    steps([("Select model", model["name"][:34], True), ("Choose method", "dynamic or static", False), ("Calibration", "static only", False),
           ("Configure", "types · ops · exclusions", False), ("Run & validate", "real ONNX Runtime API", done_ok)])
    versions = runtime_versions()
    md(f'<div class="eq-chips" style="margin-bottom:.75rem">{chip("onnxruntime " + versions["onnxruntime"], "hl")}{chip("onnx " + versions["onnx"], "dim")}'
       f'{pill("real quantization · no simulation", "ok", "verified")}</div>')

    if info_full.get("already_quantized"):
        notice("err", "This model already contains quantization operators",
               "Quantization Studio needs an FP32 baseline. Register the original floating-point model instead.")
        return

    left, right = st.columns([5, 4], gap="large")
    with left:
        cfg, ready, out_name = _config_form(ctx, model, info_full)
    with right:
        _compat_panel(info_full)
        _explain_panel()

    with card("run"):
        card_title("Run quantization", "play_circle")
        check = validate_config(cfg, info_full) if cfg else {"errors": ["Configuration incomplete."], "warnings": [], "notes": []}
        for e in check["errors"]:
            notice("err", "Cannot run yet", e)
        for w in check["warnings"]:
            notice("warn", "Heads-up", w)
        for n in check["notes"]:
            hint("ℹ " + n)
        run = st.button("Quantize model", type="primary", disabled=bool(check["errors"]) or not ready, key="q_run", icon=":material/bolt:")
        if run:
            _execute(ctx, model, cfg, out_name)

    _results(ctx, model, variants)


# --------------------------------------------------------------------------------------- config ----

def _config_form(ctx, model, info_full):
    inputs = info_full["inputs"]
    present = info_full.get("op_histogram", {})
    with card("method"):
        card_title("1 · Method", "tune")
        method = st.radio("Quantization method", ["static", "dynamic"], horizontal=True, key="q_method",
                          format_func=lambda m: {"static": "Static (calibrated)", "dynamic": "Dynamic (no calibration)"}[m])
        hint("Static fixes activation ranges from calibration data (best for CNNs). Dynamic computes activation ranges at run time (best for MatMul/LSTM-heavy models).")
    cfg = QuantConfig(method=method)
    ready = True
    with card("opts"):
        card_title("2 · Data types & representation", "data_object")
        c1, c2 = st.columns(2)
        if method == "static":
            cfg.quant_format = c1.radio("Representation", ["QDQ", "QOperator"], horizontal=True, key="q_fmt",
                                        help="QDQ inserts QuantizeLinear/DequantizeLinear pairs that ONNX Runtime fuses into integer kernels at load time. "
                                             "QOperator writes integer operators (QLinearConv…) directly into the file.")
            cfg.activation_type = c2.selectbox("Activation type", ACTIVATION_TYPES, index=ACTIVATION_TYPES.index("QUInt8"), key="q_act",
                                               help="UINT8 activations + INT8 weights (U8S8) is the usual CPU choice.")
            cfg.weight_type = c1.selectbox("Weight type", WEIGHT_TYPES, index=WEIGHT_TYPES.index("QInt8"), key="q_wt")
        else:
            cfg.weight_type = c1.selectbox("Weight type", WEIGHT_TYPES, index=WEIGHT_TYPES.index("QUInt8"), key="q_wt_dyn",
                                           help="Dynamic quantization of Conv (ConvInteger) works with UINT8 weights on the CPU provider; INT8 weights may fail at run time.")
        c3, c4 = st.columns(2)
        cfg.per_channel = c3.checkbox("Per-channel weights", value=False, key="q_pc",
                                      help="One scale per output channel for Conv/MatMul weights: usually better accuracy, slightly larger file.")
        cfg.reduce_range = c4.checkbox("Reduce range (7-bit)", value=False, key="q_rr",
                                       help="Halves the weight range to avoid saturation in U8S8 kernels on x86 CPUs without VNNI.")
        if method == "static":
            cfg.activation_symmetric = c3.checkbox("Symmetric activations", value=False, key="q_asym")

    fmt = cfg.quant_format if method == "static" else "QDQ"
    supported = supported_op_types(method, fmt)
    usable = [op for op in present if op in supported]
    with card("ops"):
        card_title("3 · Operators", "filter_alt")
        chosen = st.multiselect("Operator types to quantize", usable, default=usable, key=f"q_ops_{method}_{fmt}",
                                format_func=lambda o: f"{o}  ({present[o]})",
                                help="Only operator types present in this model AND supported by the chosen method/format are offered.")
        cfg.op_types_to_quantize = None if set(chosen) == set(usable) else chosen
        names = [n["name"] for n in info_full.get("nodes", []) if n["op_type"] in (chosen or usable) and not n["synthetic_name"]]
        cfg.nodes_to_exclude = st.multiselect("Exclude nodes (keep these in FP32)", names, key=f"q_ex_{method}_{fmt}",
                                              help="Useful when a sensitive layer (often the first or last) hurts accuracy.")
        if not usable:
            notice("err", "Nothing to quantize", "None of this model's operators are supported by the selected method.")

    if method == "static":
        with card("calib"):
            card_title("4 · Calibration data", "dataset")
            c1, c2 = st.columns(2)
            cfg.calibration_method = c1.selectbox("Calibration method", ["MinMax", "Entropy", "Percentile"], key="q_cal",
                                                  help="MinMax: observed range. Entropy: minimises KL divergence. Percentile: clips outliers.")
            if cfg.calibration_method == "Percentile":
                cfg.percentile = c2.slider("Percentile", 99.0, 100.0, 99.999, 0.001, format="%.3f", key="q_pct")
            has_dyn_batch = not (inputs and isinstance((inputs[0].get("shape") or [None])[0], int))
            n_samples = c1.number_input("Calibration samples", 1, 20000, 100, key="q_n")
            batch = c2.number_input("Batch size", 1, 64, 1, key="q_b", disabled=not has_dyn_batch,
                                    help="The model's batch dimension is fixed; batch size must match it." if not has_dyn_batch else None)
            cfg.calibration_samples, cfg.calibration_batch_size = int(n_samples), int(batch if has_dyn_batch else inputs[0]["shape"][0])
            cfg.preprocess = st.checkbox("Run ONNX Runtime pre-processing (shape inference) first", value=True, key="q_pre",
                                         help="Recommended by ONNX Runtime before static quantization. Graph optimisation is skipped so node names stay unchanged.")
            picked = dataset_picker("qcal", "calibration", inputs, n_samples=cfg.calibration_samples, batch_size=cfg.calibration_batch_size)
            if picked:
                cfg.calibration_dataset = picked["path"]
                cfg.calibration_preprocess = picked["preprocess"]
            else:
                ready = False
                hint("Pick a valid calibration dataset to enable static quantization. Calibration data is never fabricated.")
    with card("out"):
        card_title("5 · Output", "save")
        out_name = st.text_input("Output file name (optional)", key="q_out", placeholder="e.g. mobilenet_int8",
                                 help="Saved inside the app's quantized-models folder; the .onnx extension is added and nothing is overwritten.")
        hint(f"Location: {ctx.settings.quantized_dir}")
    return cfg, ready, out_name


def _compat_panel(info) -> None:
    reg = _registries()
    with card("compat"):
        card_title("Operator compatibility", "rule", "from ONNX Runtime registries")
        rows = []
        for op, n in info.get("op_histogram", {}).items():
            def mark(ok: bool) -> Raw:
                return Raw(pill("yes", "ok") if ok else pill("no", "neutral"))
            rows.append([op, n, mark(op in reg["dynamic"] or op == "Gemm"), mark(op in reg["QDQ"]), mark(op in reg["QOperator"])])
        html_table(["Operator", "Count", "Dynamic", "Static QDQ", "Static QOperator"], rows, num_cols=(1,))
        hint("“no” means ONNX Runtime will leave that operator in floating point for the method (it may still sit between quantized neighbours).")


def _explain_panel() -> None:
    with card("explain"):
        card_title("What happens", "school")
        md('<div class="eq-body"><b>Quantization maps</b> real values <i>x</i> to integers <i>q = round(x / scale) + zero_point</i>. '
           '<b>Dynamic</b>: weights are converted offline; each activation tensor gets its scale/zero-point computed during inference '
           '(DynamicQuantizeLinear) - no data needed, but extra runtime work. <b>Static</b>: ONNX Runtime runs your calibration data through the '
           'FP32 model, records activation ranges (MinMax / Entropy / Percentile) and bakes the scales into the graph. '
           'The result is validated, executed and compared against FP32 before it is reported as successful.</div>')


# --------------------------------------------------------------------------------------- execute ----

def _execute(ctx, model, cfg: QuantConfig, out_name: str = "") -> None:
    out = ctx.artifacts.named_output_path(out_name, model["name"], cfg.method)
    result, error = None, None
    with progress_ui(f"Quantizing: {cfg.label()}") as (cb, status):
        res = run_task("quantize", {"input_path": model["file_path"], "output_path": str(out), "config": cfg.to_dict(),
                                    "info_path": str(ctx.artifacts.metadata_path(model["id"])),
                                    "max_dataset_bytes": ctx.settings.max_dataset_bytes},
                       timeout_s=ctx.settings.worker_timeout_s, on_progress=cb)
        if res.ok:
            result = res.data
            status.update(label="Quantization complete and validated", state="complete", expanded=False)
        else:
            error = f"{res.error_type or 'Error'}: {res.error}"
            status.update(label="Quantization failed", state="error")
    if result:
        qrec = ctx.library.record_quantization(model, cfg.to_dict(), result, None)
        st.session_state["last_quantization"] = qrec["id"]
        flash("ok", "INT8 model created and validated",
              f"{result['label']}: {fmt_bytes(result['baseline_size_bytes'])} → {fmt_bytes(result['size_bytes'])} "
              f"({abs(result['size_reduction_pct']):.1f}% {'smaller' if result['size_reduction_pct'] >= 0 else 'LARGER'}). Run a benchmark to see whether it is also faster.")
        st.rerun()
    else:
        ctx.library.record_quantization(model, cfg.to_dict(), None, error)
        notice("err", "Quantization failed - the original model is untouched", error or "unknown error",
               detail=(res.traceback or res.stderr_tail) if res else None)
        hint("Common causes: unsupported operators for this method, calibration data that does not match the model input, or opset < 13 with per-channel QDQ. "
             "Try dynamic quantization, a different representation, or exclude the failing node.")


# --------------------------------------------------------------------------------------- results ----

def _results(ctx, model, quants) -> None:
    with card("results"):
        card_title("Quantized variants of this model", "layers", f"{len(quants)} attempt(s)")
        if not quants:
            empty_state("layers", "No quantization attempts yet", "Configure a method above and press “Quantize model”. Results, coverage and the downloadable artifact appear here.")
            return
        last = st.session_state.get("last_quantization")
        for q in quants:
            ok = q["status"] == "completed"
            res = q.get("result") or {}
            title = f"{q['label'] or q['method']}  ·  {fmt_ts(q['created_at'])}"
            with st.expander(title, expanded=(q["id"] == last)):
                md(f'<div class="eq-chips">{status_pill(q["status"])}{pill(q["method"], "cyan")}</div>')
                if not ok:
                    notice("err", "This attempt failed", q.get("error") or "unknown error")
                    kv([("Configuration", str(q["config"]))])
                    continue
                an = res.get("analysis") or {}
                c = an.get("counts") or {}
                vdev = ((res.get("validation") or {}).get("deviation")) or {}
                kpi_grid([
                    kpi("Original size", fmt_bytes(res.get("baseline_size_bytes")), sub="FP32 file"),
                    kpi("Quantized size", fmt_bytes(res.get("size_bytes")), sub="INT8 artifact",
                        badge=f"{res['size_reduction_pct']:+.1f}%" if res.get("size_reduction_pct") is not None else None,
                        badge_kind="ok" if (res.get("size_reduction_pct") or 0) > 0 else "err"),
                    kpi("Quantization time", f"{res.get('quantization_seconds', 0):.2f}", "s", sub="calibration + conversion"),
                    kpi("Operator coverage", f"{an['coverage_pct']:.0f}" if an.get("coverage_pct") is not None else None, "%",
                        sub=f"{c.get('quantized', 0)}/{an.get('coverage_denominator', '?')} eligible nodes",
                        foot=[f"{c.get('folded', 0)} folded", f"{c.get('excluded', 0)} excluded", f"{c.get('unsupported', 0)} unsupported"]),
                ])
                cc1, cc2 = st.columns(2)
                with cc1:
                    kv([("Method", f"{q['config']['method']}"),
                        ("Weight / activation", f"{q['config']['weight_type']} / {q['config']['activation_type'] if q['config']['method'] == 'static' else 'dynamic (runtime)'}"),
                        ("Representation", q["config"]["quant_format"] if q["config"]["method"] == "static" else "dynamic (DynamicQuantizeLinear)"),
                        ("Calibration", f"{q['config'].get('calibration_method')} · {(res.get('calibration') or {}).get('samples_used')} samples"
                         if q["config"]["method"] == "static" else "none (dynamic)"),
                        ("Per-channel / reduce range", f"{q['config']['per_channel']} / {q['config']['reduce_range']}"),
                        ("Excluded nodes", ", ".join(q["config"].get("nodes_to_exclude") or []) or "none"),
                        ("Artifact", res.get("output_path"))])
                with cc2:
                    v = res.get("validation") or {}
                    md("".join([
                        _chk("pass" if v.get("checker_passed") else "fail", "onnx.checker", "graph is structurally valid"),
                        _chk("pass" if v.get("session_created") else "fail", "ONNX Runtime session", "CPU session created"),
                        _chk("pass" if v.get("io_compatible") else "fail", "I/O signature", "same inputs/outputs as FP32"),
                        _chk("pass" if v.get("inference_ok") else "fail", "Inference", f"ran on {v.get('probe_kind')} probe data"),
                    ]))
                    if vdev:
                        hint(f"Output deviation vs FP32 (NOT accuracy): max |Δ| {vdev['max_abs_diff']:.4f}, RMSE {vdev['rmse']:.4f}, "
                             f"cosine {vdev['cosine_similarity']:.5f}" + (f", top-1 agreement {vdev['top1_agreement'] * 100:.1f}%" if vdev.get("top1_agreement") is not None else ""))
                og = res.get("optimized_graph") or {}
                qg = an.get("quantized_graph") or {}
                md('<div class="eq-hint" style="margin-top:.5rem"><b>INT8 evidence</b> - kept apart on purpose:</div>')
                kv([("INT8 weights stored", f"{'yes' if qg.get('weights_quantized') else 'no'} ({qg.get('int8_initializers')} initializers)"),
                    ("Activation quantization nodes", f"{qg.get('quantize_linear_nodes')} Quantize / {qg.get('dequantize_linear_nodes')} Dequantize"),
                    ("Integer operators in file", ", ".join(f"{k}×{n}" for k, n in (qg.get("integer_ops_in_graph") or {}).items()) or "none (QDQ form)"),
                    ("Integer kernels after ORT optimisation", ", ".join(f"{k}×{n}" for k, n in (og.get("integer_kernel_ops") or {}).items()) or
                     ("none detected" if og.get("available") else f"unavailable ({og.get('reason')})"))])
                hint("Q/DQ nodes alone do not prove integer execution; integer kernels in ORT's optimised graph on this machine are the best evidence.")
                for w in res.get("warnings", []):
                    notice("warn", "Warning", w)
                for n in res.get("notes", []):
                    hint("ℹ " + n)
                p = Path(res["output_path"])
                b1, b2, _ = st.columns([1, 1, 3])
                if p.is_file():
                    b1.download_button("Download .onnx", data=lambda p=p: p.read_bytes(), file_name=p.name, mime="application/octet-stream",
                                       key=f"dl_{q['id']}", icon=":material/download:")
                else:
                    b1.markdown(pill("file missing", "err"), unsafe_allow_html=True)
                with b2.popover("Delete variant…", icon=":material/delete:"):
                    hint("Removes the quantized file and its records. The FP32 original is untouched. Past experiments remain in history.")
                    ok_del = st.checkbox("Confirm delete", key=f"delok_{q['id']}")
                    if st.button("Delete", disabled=not ok_del, key=f"del_{q['id']}", type="primary"):
                        ctx.library.remove_quantization(q["id"], delete_file=True)
                        flash("ok", "Variant deleted", p.name)
                        st.rerun()


def _chk(status: str, label: str, detail: str) -> str:
    from ui.components import check_item
    return check_item(status, label, detail)
