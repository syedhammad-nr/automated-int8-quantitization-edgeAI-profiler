"""Page registry, custom branded sidebar and footer."""
from __future__ import annotations

import importlib
from typing import Callable

import streamlit as st

from config.settings import APP_NAME, APP_VERSION
from ui.components import esc, icon, md, pill
from ui.state import active_model, get_ctx, hardware, set_active, variants_of_active
from utils.formatting import fmt_bytes

# key, title, material icon, section, module
PAGE_DEFS: list[tuple[str, str, str, str, str]] = [
    ("overview", "Overview", "grid_view", "Workspace", "ui.pages.overview"),
    ("model_lab", "Model Lab", "model_training", "Workspace", "ui.pages.model_lab"),
    ("quantization", "Quantization Studio", "tune", "Workspace", "ui.pages.quantization_studio"),
    ("benchmark", "Benchmark Studio", "speed", "Workspace", "ui.pages.benchmark_studio"),
    ("graph", "Graph Explorer", "account_tree", "Analysis", "ui.pages.graph_explorer"),
    ("layers", "Layer Analysis", "layers", "Analysis", "ui.pages.layer_analysis"),
    ("edge", "Edge Readiness", "developer_board", "Analysis", "ui.pages.edge_readiness"),
    ("recommendations", "Recommendations", "psychology", "Analysis", "ui.pages.recommendations"),
    ("history", "Experiment History", "history", "Management", "ui.pages.experiment_history"),
    ("reports", "Reports & Export", "ios_share", "Management", "ui.pages.reports"),
    ("settings", "Settings & Diagnostics", "settings_ethernet", "Management", "ui.pages.settings"),
]


def _runner(module_path: str) -> Callable[[], None]:
    def run() -> None:
        importlib.import_module(module_path).render()
    return run


def build_pages() -> dict[str, st.Page]:
    pages: dict[str, st.Page] = {}
    for key, title, ic, _section, mod in PAGE_DEFS:
        pages[key] = st.Page(_runner(mod), title=title, icon=f":material/{ic}:", url_path=key, default=(key == "overview"))
    return pages


def navigation_tree(pages: dict[str, st.Page]) -> dict[str, list[st.Page]]:
    tree: dict[str, list[st.Page]] = {}
    for key, _t, _i, section, _m in PAGE_DEFS:
        tree.setdefault(section.upper(), []).append(pages[key])
    return tree


def render_sidebar(pages: dict[str, st.Page]) -> None:
    ctx = get_ctx()
    with st.sidebar:
        md(f'<div class="eq-brand"><div class="eq-brand-left"><div class="eq-logo">{icon("memory", 18)}</div>'
           f'<div><div class="eq-brand-name">EdgeQuant</div><div class="eq-brand-sub">Studio v{esc(APP_VERSION)}</div></div></div>'
           f'<div class="eq-live"><span class="eq-dot pulse"></span>Local</div></div>')

        models = ctx.library.baselines()
        model = active_model()
        if model:
            variants = variants_of_active()
            badge = pill("INT8 ready", "ok") if variants else pill("FP32 only", "neutral")
            best = ""
            if variants:
                red = [v["size_bytes"] for v in variants if v.get("size_bytes")]
                if red and model["size_bytes"]:
                    r = (1 - min(red) / model["size_bytes"]) * 100
                    best = f'<span style="color:#4edea3">{r:+.1f}% size</span>'
            md(f'<div class="eq-model-card"><div class="row"><span class="eq-sub">Active model</span>{badge}</div>'
               f'<div class="eq-model-name" title="{esc(model["name"])}">{esc(model["name"])}</div>'
               f'<div class="row eq-model-meta"><span>{esc(fmt_bytes(model["size_bytes"]))}</span>{best}'
               f'<span>{len(variants)} variant{"s" if len(variants) != 1 else ""}</span></div></div>')
            ids = [m["id"] for m in models]
            if len(ids) > 1:
                names = {m["id"]: m["name"] for m in models}
                idx = ids.index(model["id"]) if model["id"] in ids else 0
                choice = st.selectbox("Active model", ids, index=idx, format_func=lambda i: names[i],
                                      key="sb_active_model", label_visibility="collapsed")
                if choice != model["id"]:
                    set_active(choice)
                    st.rerun()
        else:
            md(f'<div class="eq-model-card"><div class="row"><span class="eq-sub">Active model</span>{pill("none", "neutral")}</div>'
               f'<div class="eq-model-name">No model registered</div>'
               f'<div class="eq-model-meta">Open Model Lab to add one</div></div>')

        current_section = None
        for key, title, ic, section, _m in PAGE_DEFS:
            if section != current_section:
                md(f'<div class="eq-nav-label">{esc(section)}</div>')
                current_section = section
            st.page_link(pages[key], label=title, icon=f":material/{ic}:")

        hw = hardware()
        provs = hw.get("providers") or []
        md(f'<div class="eq-side-foot"><div class="row"><span>{icon("bolt", 14, "#4edea3")} ORT {esc(hw.get("onnxruntime") or "n/a")}</span>'
           f'<span class="muted">{esc((provs[0] if provs else "no provider").replace("ExecutionProvider", ""))}</span></div>'
           f'<div class="row" style="margin-top:4px"><span class="muted">{esc(hw.get("logical_cpus"))} logical CPUs</span>'
           f'<span class="muted">{esc(fmt_bytes(hw.get("ram_available_bytes")))} free</span></div></div>')


def render_footer() -> None:
    hw = hardware()
    ctx = get_ctx()
    md(f'<div class="eq-footer"><div class="grp"><span>{esc(APP_NAME)} v{esc(APP_VERSION)}</span>'
       f'<span>{icon("lock", 12)} runs on localhost · no telemetry · no uploads</span></div>'
       f'<div class="grp"><span>Python {esc(hw.get("python"))}</span><span>onnxruntime {esc(hw.get("onnxruntime"))}</span>'
       f'<span>db schema v{ctx.repo.schema_version()}</span></div></div>')
