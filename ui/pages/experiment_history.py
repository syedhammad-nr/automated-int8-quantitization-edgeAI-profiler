"""Experiment History: search, open, compare, re-run, export and delete (record only)."""
from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import (card, card_title, chip, empty_state, hint, md, notice, page_header, pill, progress_ui)
from ui.experiment_view import render_experiment
from ui.state import active_model, flash, get_ctx
from ui.theme import VARIANT_COLORS, style_fig
from utils.formatting import fmt_ts
from utils.validation import ValidationError


def render() -> None:
    ctx = get_ctx()
    model = active_model()
    page_header("Experiment History", "Every run is stored locally - including failed and incomplete ones. Open, compare, re-run or export them.",
                "history", model["name"] if model else None)
    with card("hist-filter"):
        c1, c2, c3, c4, c5 = st.columns([3, 2, 2, 2, 2])
        search = c1.text_input("Search (id, name, model)", key="h_search")
        status = c2.selectbox("Status", ["all", "completed", "incomplete", "failed", "running"], key="h_status")
        sort = c3.selectbox("Sort by", ["created_at", "best_latency_improvement", "best_size_reduction", "model_name", "name", "status"], key="h_sort",
                            format_func=lambda s: {"created_at": "Date", "best_latency_improvement": "Best latency gain", "best_size_reduction": "Best size reduction",
                                                   "model_name": "Model", "name": "Name", "status": "Status"}[s])
        desc = c4.selectbox("Order", ["Newest / highest first", "Oldest / lowest first"], key="h_order") == "Newest / highest first"
        only_model = c5.toggle("Only active model", value=False, key="h_only", disabled=not model)
    exps = ctx.repo.list_experiments(status=None if status == "all" else status, search=search or None, sort_by=sort, descending=desc,
                                     model_hash=model["sha256"] if (only_model and model) else None, limit=500)
    if not exps:
        with card("hist-empty"):
            empty_state("history", "No experiments match" if search or status != "all" else "No experiments yet",
                        "Experiments are created in Benchmark Studio and stored in the local SQLite database; they survive restarts.")
        return
    df = pd.DataFrame([{
        "ID": e["id"], "Created": fmt_ts(e["created_at"]), "Name": e.get("name") or "", "Model": e.get("model_name"), "Status": e["status"],
        "Variants": e["n_variants"], "Best latency Δ (%)": e["best_latency_improvement"], "Best size Δ (%)": e["best_size_reduction"],
        "Sample": "yes" if e["is_sample"] else "", "Re-run of": e.get("rerun_of") or ""} for e in exps])
    with card("hist-table"):
        card_title("Experiments", "table_rows", f"{len(exps)} record(s) · select one to open, two or more to compare")
        ev = st.dataframe(df, hide_index=True, on_select="rerun", selection_mode="multi-row", key="h_table",
                          column_config={"Best latency Δ (%)": st.column_config.NumberColumn(format="%+.1f"),
                                         "Best size Δ (%)": st.column_config.NumberColumn(format="%+.1f")})
        hint("Latency Δ > 0 = faster than FP32. Missing values mean that experiment had no completed quantized variant.")
    rows = ev.selection.rows if ev and ev.selection else []
    sel_ids = [exps[i]["id"] for i in rows if i < len(exps)]
    if not sel_ids:
        return
    if len(sel_ids) >= 2:
        _compare(ctx, sel_ids)
        return
    _detail(ctx, sel_ids[0])


def _compare(ctx, ids: list[str]) -> None:
    with card("hist-compare"):
        card_title("Compare experiments", "compare", f"{len(ids)} selected")
        try:
            cmp_ = ctx.experiments.compare(ids)
        except ValidationError as exc:
            notice("err", "Cannot compare", str(exc))
            return
        for w in cmp_["warnings"]:
            notice("warn", "Not directly comparable", w)
        if cmp_["compatible"]:
            notice("ok", "Compatible experiments", "Same baseline model, provider, threads and batch size; absolute numbers are comparable (same CPU assumed).")
        df = pd.DataFrame(cmp_["rows"])
        st.dataframe(df, hide_index=True)
        q = df[df["latency_improvement_pct"].notna()]
        if not q.empty:
            fig = go.Figure()
            for i, (variant, g) in enumerate(q.groupby("variant")):
                fig.add_trace(go.Bar(x=g["experiment"], y=g["latency_improvement_pct"], name=variant, marker=dict(color=VARIANT_COLORS[i % len(VARIANT_COLORS)]),
                                     hovertemplate="%{x}<br>%{y:+.1f}% latency vs FP32<extra>" + variant + "</extra>"))
            style_fig(fig, 300, y_title="latency improvement vs FP32 (%) · >0 = faster")
            fig.add_hline(y=0, line_color="#869397", line_width=1)
            st.plotly_chart(fig, key="h_cmp_fig", config={"displaylogo": False})
        st.download_button("Export comparison CSV", df.to_csv(index=False).encode("utf-8"), file_name="experiment_comparison.csv", mime="text/csv",
                           key="h_cmp_csv", icon=":material/download:")


def _detail(ctx, exp_id: str) -> None:
    exp = ctx.repo.get_experiment(exp_id)
    with card("hist-detail"):
        card_title(f"Experiment {exp_id}", "folder_open", exp.get("name") or "")
        b1, b2, b3, _ = st.columns([1, 1, 1, 3])
        if b1.button("Re-run", key="h_rerun", icon=":material/replay:", help="Runs the stored configuration again as a NEW experiment."):
            new_id, error = None, None
            with progress_ui("Re-running experiment…") as (cb, status):
                try:
                    new_id = ctx.experiments.rerun(exp_id, progress=cb)
                    status.update(label="Finished", state="complete", expanded=False)
                except ValidationError as exc:
                    error = str(exc)
                    status.update(label="Cannot re-run", state="error")
            if error:
                notice("err", "Cannot re-run", error + " Re-register the model or re-create the variants, then try again.")
            elif new_id:
                st.session_state["selected_experiment_id"] = new_id
                flash("ok", "Re-run finished", f"New experiment {new_id} (re-run of {exp_id}).")
                st.rerun()
        b2.download_button("Export JSON", json.dumps(ctx.experiments.export_dict(exp_id), indent=2).encode("utf-8"),
                           file_name=f"{exp_id}.json", mime="application/json", key="h_json", icon=":material/download:")
        with b3.popover("Delete…", icon=":material/delete:"):
            hint("Deletes only this experiment record from the database. Model files, variants and datasets are never touched.")
            ok = st.checkbox("Confirm deletion", key="h_del_ok")
            if st.button("Delete experiment", type="primary", disabled=not ok, key="h_del"):
                ctx.experiments.delete(exp_id)
                flash("ok", "Experiment deleted", exp_id)
                st.rerun()
        t1, t2, t3 = st.tabs(["Results", "Configuration snapshot", "Environment"])
        with t1:
            render_experiment(exp, key="hist")
        with t2:
            snap = dict(exp["config"])
            md('<div class="eq-hint">The exact configuration this experiment ran with - historical results stay understandable even after settings change.</div>')
            st.json(snap, expanded=1)
        with t3:
            st.json(exp.get("environment") or {}, expanded=1)
