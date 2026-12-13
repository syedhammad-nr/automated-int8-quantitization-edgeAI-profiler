"""Reports & Export: PDF, CSV, JSON, ZIP and model artifacts - all generated from stored experiment data."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from core.recommendation_engine import Constraints
from core.report_generator import ReportGenerator
from ui.components import (card, card_title, chip, empty_state, esc, hint, html_table, md, notice, page_header, pill, progress_ui)
from ui.state import active_model, get_ctx
from utils.formatting import fmt_bytes, fmt_ts
from utils.validation import ValidationError


def render() -> None:
    ctx = get_ctx()
    model = active_model()
    page_header("Reports & Export", "Professional PDF report, CSV and JSON data, quantized model files and a bundle - all straight from the stored measurements.",
                "ios_share", model["name"] if model else None)
    exps = [e for e in ctx.repo.list_experiments(limit=200) if e["status"] in ("completed", "incomplete")]
    if not exps:
        empty_state("ios_share", "Nothing to export yet", "Complete a benchmark experiment first. Reports are built from stored results only.")
        _existing_files(ctx)
        return
    ids = [e["id"] for e in exps]
    want = st.session_state.get("selected_experiment_id")
    pick = st.selectbox("Experiment", ids, index=ids.index(want) if want in ids else 0, key="rp_exp",
                        format_func=lambda i: next(f"{e['id']} · {fmt_ts(e['created_at'])} · {e['model_name']} · {e['status']}" for e in exps if e["id"] == i))
    exp = ctx.repo.get_experiment(pick)
    gen = ReportGenerator(ctx.settings, ctx.repo, ctx.artifacts)
    kd = st.session_state.get("constraints")
    constraints = Constraints(**kd) if kd else None
    if exp["status"] == "incomplete":
        notice("warn", "This experiment is incomplete", "Exports include only the rounds that completed, and say so.")
    if exp.get("is_sample"):
        notice("sample", "Sample run", "The report will be marked as a sample (synthetic model and data).")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with card("rp-pdf"):
            card_title("PDF report", "picture_as_pdf")
            md('<div class="eq-body">Executive summary, model metadata, quantization configuration, calibration data, FP32-vs-INT8 comparison with charts, '
               'accuracy, methodology, coverage, recommendation with rationale, limitations, environment and reproducibility information.</div>')
            hint("The recommendation section uses the constraints currently set in the Recommendations page." if kd else "Default (balanced, no constraints) recommendation is used.")
            if st.button("Generate PDF report", type="primary", key="rp_make", icon=":material/picture_as_pdf:"):
                with st.spinner("Building report…"):
                    try:
                        path = gen.build_pdf(pick, constraints=constraints)
                        st.session_state["rp_last_pdf"] = str(path)
                    except ValidationError as exc:
                        notice("err", "Cannot build the report", str(exc))
                    except Exception as exc:  # noqa: BLE001
                        notice("err", "Report generation failed", "See details; the experiment data is unaffected.", detail=str(exc))
            last = st.session_state.get("rp_last_pdf")
            if last and Path(last).is_file() and pick in last:
                p = Path(last)
                st.download_button(f"Download {p.name} ({fmt_bytes(p.stat().st_size)})", data=lambda p=p: p.read_bytes(), file_name=p.name,
                                   mime="application/pdf", key="rp_dl_pdf", icon=":material/download:")
    with c2:
        with card("rp-data"):
            card_title("Data exports", "table_view")
            st.download_button("Benchmark metrics (CSV)", gen.metrics_csv(pick).encode("utf-8"), file_name=f"{pick}_metrics.csv", mime="text/csv",
                               key="rp_csv1", icon=":material/download:")
            st.download_button("Operator summary (CSV)", gen.operators_csv(pick).encode("utf-8"), file_name=f"{pick}_operators.csv", mime="text/csv",
                               key="rp_csv2", icon=":material/download:")
            st.download_button("Experiment metadata (JSON)", gen.experiment_json(pick).encode("utf-8"), file_name=f"{pick}.json", mime="application/json",
                               key="rp_json", icon=":material/download:")
            hint("Exports are generated from the database record, so they always agree with the Experiment History view.")

    with card("rp-models"):
        card_title("Model artifacts", "inventory_2")
        cfg = exp["config"]
        rows = []
        for v in cfg.get("variants", []):
            p = Path(v["path"])
            rows.append((v, p))
        if not rows:
            hint("No artifacts recorded.")
        for v, p in rows:
            cc1, cc2, cc3 = st.columns([4, 2, 2])
            cc1.markdown(f"**{v['label']}** · `{p.name}`")
            cc2.markdown(f"{fmt_bytes(p.stat().st_size) if p.is_file() else '—'}  " + (pill("baseline", "neutral") if v["is_baseline"] else pill("INT8 variant", "ok")),
                         unsafe_allow_html=True)
            if p.is_file():
                cc3.download_button("Download .onnx", data=lambda p=p: p.read_bytes(), file_name=p.name, mime="application/octet-stream",
                                    key=f"rp_m_{v['variant_id']}", icon=":material/download:")
            else:
                cc3.markdown(pill("file missing", "err"), unsafe_allow_html=True)

    with card("rp-zip"):
        card_title("ZIP bundle", "folder_zip")
        md('<div class="eq-body">Report PDF + metadata JSON + CSV files. <b>Models are only included if you select them below</b>; datasets are never included.</div>')
        opts = {v["variant_id"]: f"{v['label']} ({Path(v['path']).name})" for v, p in rows if p.is_file()}
        chosen = st.multiselect("Include model files (none by default)", list(opts), format_func=lambda i: opts[i], key="rp_zip_models")
        if st.button("Build bundle", key="rp_zip", icon=":material/folder_zip:"):
            with st.spinner("Creating bundle…"):
                try:
                    paths = [next(str(p) for v, p in rows if v["variant_id"] == vid) for vid in chosen]
                    z = gen.build_bundle(pick, include_models=paths)
                    st.session_state["rp_last_zip"] = str(z)
                except Exception as exc:  # noqa: BLE001
                    notice("err", "Bundle creation failed", "", detail=str(exc))
        lz = st.session_state.get("rp_last_zip")
        if lz and Path(lz).is_file() and pick in lz:
            z = Path(lz)
            st.download_button(f"Download {z.name} ({fmt_bytes(z.stat().st_size)})", data=lambda z=z: z.read_bytes(), file_name=z.name,
                               mime="application/zip", key="rp_dl_zip", icon=":material/download:")
    _existing_files(ctx)


def _existing_files(ctx) -> None:
    files = sorted(ctx.settings.reports_dir.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)[:20] if ctx.settings.reports_dir.exists() else []
    if not files:
        return
    with card("rp-existing"):
        card_title("Previously generated files", "history", str(ctx.settings.reports_dir))
        for i, f in enumerate(files):
            c1, c2, c3 = st.columns([5, 2, 2])
            c1.markdown(f"`{f.name}`")
            c2.markdown(fmt_bytes(f.stat().st_size))
            c3.download_button("Download", data=lambda f=f: f.read_bytes(), file_name=f.name, key=f"rp_old_{i}", icon=":material/download:")
