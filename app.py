"""EdgeQuant Studio - Automated INT8 Quantization & Edge AI Optimization Profiler.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from config.settings import APP_NAME, APP_SUBTITLE  # noqa: E402

st.set_page_config(page_title=APP_NAME, page_icon=":material/memory:", layout="wide", initial_sidebar_state="expanded")

from ui.theme import inject_theme  # noqa: E402

inject_theme()

from ui.components import notice  # noqa: E402
from ui.navigation import build_pages, navigation_tree, render_footer, render_sidebar  # noqa: E402
from ui.state import get_ctx, init_state, show_flash  # noqa: E402


def main() -> None:
    try:
        get_ctx()
    except Exception as exc:  # noqa: BLE001 - show a helpful page instead of a stack trace
        notice("err", "EdgeQuant Studio could not start",
               "The local database or data folders could not be opened. Check that the project folder is writable "
               "and that no other copy of the app is using the same database.", detail=f"{type(exc).__name__}: {exc}")
        st.stop()
    init_state()
    pages = build_pages()
    st.session_state["_pages"] = pages
    current = st.navigation(navigation_tree(pages), position="hidden")
    render_sidebar(pages)
    show_flash()
    current.run()
    render_footer()


main()
