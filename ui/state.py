"""Session-state helpers and cached shared services for the Streamlit UI."""
from __future__ import annotations

from typing import Any

import streamlit as st

from core.context import AppContext
from core.hardware_detector import detect_hardware


@st.cache_resource(show_spinner=False)
def get_ctx() -> AppContext:
    """One AppContext (settings, DB, services) per server process."""
    return AppContext.create()


def reset_ctx() -> None:
    get_ctx.clear()


@st.cache_data(ttl=30, show_spinner=False)
def hardware() -> dict[str, Any]:
    return detect_hardware()


def init_state() -> None:
    defaults = {"active_model_id": None, "last_experiment_id": None, "selected_experiment_id": None,
                "target_profile": "generic_cpu", "last_quantization": None, "flash": None}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def active_model() -> dict[str, Any] | None:
    ctx = get_ctx()
    mid = st.session_state.get("active_model_id")
    rec = ctx.repo.get_model(mid) if mid else None
    if rec is None:
        models = ctx.library.baselines()
        if models:
            rec = models[0]
            st.session_state["active_model_id"] = rec["id"]
    return rec


def set_active(model_id: str | None) -> None:
    st.session_state["active_model_id"] = model_id


def variants_of_active() -> list[dict[str, Any]]:
    m = active_model()
    if not m:
        return []
    return sorted(get_ctx().library.variants_of(m["id"]), key=lambda v: v["created_at"])


def variant_order(baseline_id: str) -> list[str]:
    return [v["id"] for v in sorted(get_ctx().library.variants_of(baseline_id), key=lambda v: v["created_at"])]


def experiments_for(model: dict[str, Any] | None, status: str | None = "completed", limit: int = 50) -> list[dict[str, Any]]:
    ctx = get_ctx()
    if not model:
        return ctx.repo.list_experiments(status=status, limit=limit)
    return ctx.repo.list_experiments(status=status, model_hash=model["sha256"], limit=limit)


def latest_experiment(model: dict[str, Any] | None, statuses: tuple[str, ...] = ("completed",)) -> dict[str, Any] | None:
    for st_ in statuses:
        exps = experiments_for(model, st_, 1)
        if exps:
            return exps[0]
    return None


def flash(kind: str, title: str, body: str = "") -> None:
    """Queue a message that survives the next rerun."""
    st.session_state["flash"] = (kind, title, body)


def show_flash() -> None:
    from ui.components import notice
    msg = st.session_state.pop("flash", None)
    if msg:
        notice(*msg)
