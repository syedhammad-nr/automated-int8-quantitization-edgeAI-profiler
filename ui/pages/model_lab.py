"""Model Lab: register, validate, inspect and (optionally) convert models."""
from __future__ import annotations

import urllib.parse
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from core.isolation import run_task
from core.model_converter import SUPPORTED_ARCHITECTURES, describe_weights, torch_available
from core.model_inspector import estimate_peak_activation_bytes
from core.model_loader import ModelRejected
from ui.components import (Raw, card, card_title, chip, empty_state, esc, hint, html_table, icon, kpi, kpi_grid, kv, md, notice,
                           page_header, pill, progress_ui, status_pill)
from ui.state import active_model, flash, get_ctx, set_active, variants_of_active
from ui.theme import VARIANT_COLORS, style_fig
from utils.formatting import fmt_bytes, fmt_count, fmt_shape, fmt_ts, MISSING
from utils.validation import ValidationError, validate_download_url


def render() -> None:
    ctx = get_ctx()
    model = active_model()
    page_header("Model Lab", "Register, validate and inspect ONNX models. Everything is read from the model file itself - nothing is guessed.",
                "model_training", model["name"] if model else None)
    t_lib, t_add, t_inspect, t_conv = st.tabs(["Library", "Add model", "Inspect", "Convert PyTorch (optional)"])
    with t_lib:
        _library(ctx, model)
    with t_add:
        _add(ctx)
    with t_inspect:
        _inspect(ctx, model)
    with t_conv:
        _convert(ctx)


# ------------------------------------------------------------------------------------- library ----

def _library(ctx, model) -> None:
    models = ctx.library.baselines()
    with card("lib"):
        card_title("Model library", "inventory_2", f"{len(models)} baseline model(s)")
        if not models:
            empty_state("model_training", "No models registered yet",
                        "Use the “Add model” tab to upload an ONNX file, register a local path, or generate the small sample model.")
            return
        rows = []
        for m in models:
            n_var = len(ctx.library.variants_of(m["id"]))
            exists = Path(m["file_path"]).is_file()
            rows.append([
                (m["name"], "acc" if model and m["id"] == model["id"] else ""), m["source"], fmt_bytes(m["size_bytes"]),
                m["info"].get("opset") or MISSING, fmt_count(m["info"].get("parameter_count")), m["info"].get("node_count"), n_var,
                Raw(status_pill(m["validation"]["status"]) if m.get("validation") else ""),
                Raw(pill("file missing", "err") if not exists else (pill("managed copy", "neutral") if m["managed"] else pill("by reference", "neutral"))),
                fmt_ts(m["created_at"])])
        html_table(["Model", "Source", "Size", "Opset", "Params", "Nodes", "Variants", "Validation", "Storage", "Registered"], rows, num_cols=(2, 3, 4, 5, 6))
        ids = [m["id"] for m in models]
        names = {m["id"]: m["name"] for m in models}
        c1, c2, c3 = st.columns([3, 1, 1])
        sel = c1.selectbox("Select a model", ids, index=ids.index(model["id"]) if model and model["id"] in ids else 0,
                           format_func=lambda i: names[i], key="lib_sel")
        c2.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        if c2.button("Set as active", key="lib_activate", icon=":material/check_circle:"):
            set_active(sel)
            st.rerun()
        c3.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        with c3.popover("Remove…", icon=":material/delete:"):
            rec = ctx.repo.get_model(sel)
            n_var = len(ctx.library.variants_of(sel))
            st.markdown(f"**Remove `{rec['name']}` from the library?**")
            hint(f"This deletes the database record and {n_var} linked quantized variant record(s) and their experiment links stay in history. "
                 + ("The original file is registered BY REFERENCE and will NOT be deleted from disk." if not rec["managed"]
                    else "The file is a managed copy inside the app's artifacts folder."))
            also = st.checkbox("Also delete managed files (uploads / quantized variants) from disk", value=False, key="lib_del_files",
                               help="Never touches files that were registered by path.")
            ok = st.checkbox("I understand this cannot be undone", key="lib_del_ok")
            if st.button("Remove model", type="primary", disabled=not ok, key="lib_do_remove"):
                out = ctx.library.remove_model(sel, delete_managed_files=also)
                if st.session_state.get("active_model_id") == sel:
                    set_active(None)
                flash("ok", "Model removed", f"{out['records_removed']} record(s) removed; {len(out['files_deleted'])} managed file(s) deleted, "
                      f"{len(out['files_kept'])} file(s) left on disk.")
                st.rerun()


# ----------------------------------------------------------------------------------------- add ----

def _report_rejection(exc: ModelRejected) -> None:
    notice("err", "This file cannot be used as a model", str(exc),
           detail="\n".join(f"[{i['level']}] {i['code']}: {i['message']}" for i in exc.report.get("issues", [])) or None)


def _after_register(rec, created: bool) -> None:
    set_active(rec["id"])
    flash("ok" if created else "info", "Model registered" if created else "Model already registered (same content hash)",
          f"{rec['name']} is now the active model.")
    st.rerun()


def _add(ctx) -> None:
    left, right = st.columns(2, gap="large")
    with left:
        with card("add-upload"):
            card_title("Upload an ONNX file", "upload_file", f"max {ctx.settings.max_model_mb} MB")
            up = st.file_uploader("ONNX model (.onnx)", type=["onnx"], key="up_model", label_visibility="collapsed")
            hint("The file is stored in the app's uploads folder, validated and inspected in an isolated worker process. "
                 "Nothing is sent anywhere.")
            if st.button("Register uploaded model", type="primary", disabled=up is None, key="btn_upload", icon=":material/check:"):
                with progress_ui("Validating and inspecting…") as (cb, status):
                    try:
                        rec, created = ctx.library.register_upload(up.name, up.getvalue(), progress=cb)
                        status.update(label="Done", state="complete", expanded=False)
                    except ModelRejected as exc:
                        status.update(label="Rejected", state="error")
                        _report_rejection(exc)
                        rec = None
                    except ValidationError as exc:
                        status.update(label="Rejected", state="error")
                        notice("err", "Upload rejected", str(exc))
                        rec = None
                if rec:
                    _after_register(rec, created)
        with card("add-path"):
            card_title("Register a local file", "folder_open")
            path = st.text_input("Path to an .onnx file", placeholder=r"C:\models\mobilenet.onnx", key="reg_path")
            copy = st.checkbox("Copy into the app's model library", value=False, key="reg_copy",
                               help="Off = register by reference. The original is never modified or deleted.")
            if st.button("Register file", disabled=not path.strip(), key="btn_path", icon=":material/add:"):
                with progress_ui("Validating and inspecting…") as (cb, status):
                    try:
                        rec, created = ctx.library.register_path(path, source="local", copy=copy, progress=cb)
                        status.update(label="Done", state="complete", expanded=False)
                    except ModelRejected as exc:
                        status.update(label="Rejected", state="error")
                        _report_rejection(exc)
                        rec = None
                    except ValidationError as exc:
                        status.update(label="Rejected", state="error")
                        notice("err", "Cannot register this path", str(exc))
                        rec = None
                if rec:
                    _after_register(rec, created)
    with right:
        with card("add-sample"):
            card_title("Sample model", "folder_special", "synthetic · reproducible")
            md('<div class="eq-body">A small CNN (≈94 K parameters) that classifies <b>8 synthetic shapes</b> (circle, ring, square, frame, '
               'triangle, plus, cross, diamond) in 28×28 greyscale images. It is trained locally with NumPy - no download, no framework - '
               'and ships with a 1000-image labelled evaluation set and a 200-image calibration set (different random seed).</div>')
            md('<div class="eq-hint" style="margin-top:.5rem">Accuracy on this synthetic data demonstrates the workflow and quantization '
               'sensitivity of a small CNN; it says nothing about real-world datasets. Generated files are git-ignored. '
               'First run takes about 1–3 minutes.</div>')
            if st.button("Generate / load sample model", type="primary", key="btn_sample", icon=":material/science:"):
                with progress_ui("Preparing sample assets…") as (cb, status):
                    try:
                        rec, created, _ = ctx.library.register_sample(progress=cb)
                        status.update(label="Sample ready", state="complete", expanded=False)
                    except Exception as exc:  # noqa: BLE001
                        status.update(label="Failed", state="error")
                        notice("err", "Could not prepare the sample model", "Check free disk space and folder permissions.", detail=str(exc))
                        rec = None
                if rec:
                    _after_register(rec, created)
        with card("add-url"):
            card_title("Download a model (explicit)", "cloud_download", "needs internet")
            md('<div class="eq-hint">The app never downloads anything on its own. Paste an <b>https</b> URL to a <code>.onnx</code> file; you will see the '
               'host and size before confirming. After the file is downloaded the app works fully offline.</div>')
            url = st.text_input("HTTPS URL to an .onnx file", key="dl_url", placeholder="https://example.org/models/model.onnx")
            host = None
            if url.strip():
                try:
                    host = validate_download_url(url).hostname
                except ValidationError as exc:
                    notice("warn", "URL not accepted", str(exc))
            if host:
                ok = st.checkbox(f"Download this file from {host} (max {ctx.settings.max_model_mb} MB)", key="dl_ok")
                if st.button("Download and register", disabled=not ok, key="btn_dl", icon=":material/download:"):
                    with progress_ui("Downloading…") as (cb, status):
                        try:
                            p = ctx.artifacts.download_model(url, on_progress=cb)
                            cb(1.0, "Validating…")
                            rec, created = ctx.library.register_path(p, source="download", copy=False, progress=None)
                            ctx.library.repo_update_managed(rec["id"], True)
                            status.update(label="Done", state="complete", expanded=False)
                        except ModelRejected as exc:
                            status.update(label="Rejected", state="error")
                            _report_rejection(exc)
                            rec = None
                        except Exception as exc:  # noqa: BLE001
                            status.update(label="Failed", state="error")
                            notice("err", "Download failed", "Check the URL and your connection.", detail=str(exc))
                            rec = None
                    if rec:
                        _after_register(rec, created)


# ------------------------------------------------------------------------------------- inspect ----

def _inspect(ctx, model) -> None:
    if not model:
        empty_state("manage_search", "No model selected", "Register a model first - the Inspect tab then shows its inputs, outputs, operators and validation.")
        return
    info = model["info"]
    val = model.get("validation") or {}
    try:
        full = ctx.library.full_info(model["id"])
    except Exception as exc:  # noqa: BLE001
        full = None
        notice("warn", "Detailed graph metadata unavailable", "Showing the stored summary only.", detail=str(exc))
    with card("insp-head"):
        md(f'<div class="eq-chips"><span class="eq-hero-title">{esc(model["name"])}</span>{status_pill(val.get("status", "valid"))}'
           f'{pill("sample", "sample", "science") if model.get("is_sample") else ""}</div>')
        kv([("Source / format", f"{model['source']} / {info.get('format', 'ONNX')}"),
            ("Stored at", model["file_path"]), ("SHA-256 (reproducibility hash)", model["sha256"]),
            ("Producer", f"{info.get('producer_name') or 'unknown'} {info.get('producer_version') or ''}".strip()),
            ("Graph name", info.get("graph_name") or "not stated in the file"),
            ("IR version / opset", f"{info.get('ir_version')} / {info.get('opset')}  (imports: {info.get('opset_imports')})")])
    kpi_grid([
        kpi("File size", fmt_bytes(model["size_bytes"]), sub="on disk"),
        kpi("Parameters", fmt_count(info.get("parameter_count")), sub="initializer elements (weights, biases, constants)"),
        kpi("Nodes", info.get("node_count"), sub=f"{len(info.get('op_histogram') or {})} distinct operator types"),
        kpi("Initializers", info.get("initializer_count"), sub="weight tensors"),
    ])
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with card("insp-io"):
            card_title("Inputs & outputs", "swap_horiz")
            rows = [[("in", "dim"), i["name"], i["dtype"], fmt_shape(i["shape"]),
                     Raw(pill("dynamic", "warn") if i["dynamic_dims"] else pill("static", "neutral"))] for i in info.get("inputs", [])]
            rows += [[("out", "dim"), o["name"], o["dtype"], fmt_shape(o["shape"]),
                      Raw(pill("dynamic", "warn") if o["dynamic_dims"] else pill("static", "neutral"))] for o in info.get("outputs", [])]
            html_table(["", "Name", "Dtype", "Shape", "Dims"], rows)
            if info.get("has_dynamic_inputs"):
                hint("Dynamic dimensions (named strings such as 'N') must be fixed to a number for benchmarking; Benchmark Studio uses your batch size for the leading dimension.")
        with card("insp-dtype"):
            card_title("Weight data types", "data_array")
            total = sum(info.get("weight_dtype_elements", {}).values()) or 1
            from ui.components import bar_row
            md("".join(bar_row(f"{dt}", f"{n:,} elements · {fmt_bytes(info.get('weight_dtype_bytes', {}).get(dt))}", 100 * n / total, "#4cd7f6")
                       for dt, n in sorted(info.get("weight_dtype_elements", {}).items(), key=lambda kv: -kv[1])) or '<div class="eq-hint">No initializers.</div>')
    with c2:
        with card("insp-ops"):
            card_title("Operator distribution", "bar_chart")
            hist = info.get("op_histogram") or {}
            items = list(hist.items())[:14][::-1]
            if items:
                fig = go.Figure(go.Bar(x=[v for _, v in items], y=[k for k, _ in items], orientation="h", marker=dict(color="#06b6d4"),
                                       text=[v for _, v in items], textposition="outside", hovertemplate="%{y}: %{x} node(s)<extra></extra>"))
                style_fig(fig, 60 + 24 * len(items), legend=False, x_title="node count")
                fig.update_yaxes(showgrid=False)
                fig.update_xaxes(showgrid=True)
                st.plotly_chart(fig, key="insp_ops", config={"displaylogo": False})
            if info.get("traits"):
                hint("Operator-based traits (heuristic): " + "; ".join(info["traits"]))
        with card("insp-act"):
            card_title("Static memory estimate", "memory", "estimate")
            if full:
                est = estimate_peak_activation_bytes(full)
                if est["peak_bytes"]:
                    md(f'<div class="eq-body">Peak activation lower bound ≈ <b>{fmt_bytes(est["peak_bytes"])}</b> '
                       f'({est["known_nodes"]}/{est["total_nodes"]} nodes with static shapes) plus weights {fmt_bytes(model["size_bytes"])}.</div>')
                    hint(est["note"])
                else:
                    hint(est["note"])
    with card("insp-val"):
        card_title("Validation & compatibility", "fact_check")
        issues = val.get("issues", [])
        if not issues:
            notice("ok", "No validation issues", f"onnx.checker passed: {val.get('checker_passed')}; ONNX Runtime CPU session created: {val.get('ort_loadable')}.")
        for i in issues:
            notice("err" if i["level"] == "error" else "warn", i["code"], i["message"])
        for w in info.get("warnings", []):
            notice("warn", "Compatibility note", w)
    variants = variants_of_active()
    if variants:
        with card("insp-var"):
            card_title("Quantized variants of this model", "layers", f"{len(variants)}")
            html_table(["Variant", "Size", "Created", "Validation"],
                       [[v["name"], fmt_bytes(v["size_bytes"]), fmt_ts(v["created_at"]), Raw(status_pill((v.get("validation") or {}).get("checker_passed") and "valid" or "warnings"))] for v in variants])


# ------------------------------------------------------------------------------------- convert ----

def _convert(ctx) -> None:
    ok, detail = torch_available()
    with card("conv"):
        card_title("PyTorch → ONNX conversion", "swap_horiz", "optional")
        md('<div class="eq-body">Converts a <b>built-in torchvision architecture</b> to ONNX, validates the graph and compares the exported model against '
           'PyTorch on one sample input. Arbitrary uploaded Python code or pickled models are <b>never</b> loaded (a safety rule). '
           'Not required for the rest of the app.</div>')
        if not ok:
            notice("info", "PyTorch / torchvision are not installed", "This optional feature is inactive. Install the CPU build to enable it:",
                   detail="pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu\n\n" + detail)
            return
        notice("ok", "PyTorch available", detail)
        arch = st.selectbox("Architecture", SUPPORTED_ARCHITECTURES, key="cv_arch")
        weights = st.radio("Weights", ["none", "default", "state_dict"], horizontal=True, key="cv_w", format_func=lambda w: {
            "none": "Random init (untrained - pipeline test only)", "default": "Official pretrained (download)", "state_dict": "Local state_dict (.pth)"}[w])
        info = describe_weights(arch) if weights == "default" else {}
        sd_path = None
        if weights == "default":
            sz = info.get("file_size_mb")
            notice("warn", "This will download pretrained weights",
                   f"Source: PyTorch servers via torchvision ({info.get('url', 'URL shown by torchvision')}). "
                   f"Size reported by torchvision: {sz if sz else 'unknown'} MB. Requires internet once; check the weight licence in the torchvision docs.")
        if weights == "state_dict":
            sd_path = st.text_input("Path to state_dict (.pth/.pt)", key="cv_sd")
            hint("Loaded with torch.load(weights_only=True); object pickles are rejected by PyTorch.")
        shape_txt = st.text_input("Input shape (N,C,H,W)", "1,3,224,224", key="cv_shape")
        confirm = weights != "default" or st.checkbox("I approve downloading the pretrained weights", key="cv_dl_ok")
        if st.button("Convert", type="primary", disabled=not confirm, key="cv_go", icon=":material/play_arrow:"):
            converted = None
            try:
                shape = [int(x) for x in shape_txt.split(",")]
                out_path = ctx.artifacts.s.models_dir / f"{arch}_{weights}.onnx"
                with progress_ui("Converting…") as (cb, status):
                    res = run_task("convert_pytorch", {"arch": arch, "weights": weights, "input_shape": shape, "output_path": str(out_path),
                                                        "state_dict_path": sd_path, "dynamic_batch": True}, timeout_s=900, on_progress=cb)
                    if not res.ok:
                        status.update(label="Conversion failed", state="error")
                        notice("err", "Conversion failed", res.error or "", detail=res.traceback)
                    else:
                        converted = res.data
                        status.update(label="Converted", state="complete", expanded=False)
            except ValueError as exc:
                notice("err", "Invalid input", str(exc))
            if converted:
                notice("ok" if converted["comparison_ok"] else "warn", "Exported and validated",
                       f"Max |ONNX − PyTorch| on the sample input: {converted['max_abs_diff_vs_pytorch']:.2e}. {converted.get('note', '')}")
                try:
                    rec, _created = ctx.library.register_path(converted["output_path"], source="converted", copy=False)
                    ctx.library.repo_update_managed(rec["id"], True)
                    set_active(rec["id"])
                    flash("ok", "Converted model registered", rec["name"])
                    st.rerun()
                except ModelRejected as exc:
                    _report_rejection(exc)
