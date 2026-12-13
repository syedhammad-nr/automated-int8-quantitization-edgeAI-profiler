"""Theme: injects the Stitch-derived CSS and defines the Plotly look.

Chart colour rules (validated with the data-viz palette validator on the #181c24 card surface:
CVD separation >= 8.9 dE, normal-vision >= 15 dE, contrast >= 3:1; accents are intentionally the
brand's brighter tones, so every chart also carries a legend, selective direct labels, hover
tooltips and a table view instead of relying on colour alone):

* FP32 baseline  -> neutral slate  (the reference is never a "brand" colour)
* quantised variants -> fixed order cyan, violet, emerald, amber, assigned by variant identity
* status colours (green/amber/red) are reserved for good/warning/bad and never used as series colours
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

CSS_PATH = Path(__file__).with_name("assets") / "theme.css"

BASELINE_COLOR = "#7c8ba1"
VARIANT_COLORS = ["#06b6d4", "#8b5cf6", "#10b981", "#f59e0b"]
OTHER_COLOR = "#586377"
GOOD, WARN, BAD = "#34d399", "#fbbf24", "#f87171"
TEXT, MUTED, GRID = "#bcc9cd", "#869397", "#262a33"
SURFACE = "#181c24"
PLOT_BG = "#0f131c"
MONO = "JetBrains Mono, Cascadia Mono, Consolas, monospace"


def inject_theme() -> None:
    """Inject the stylesheet. If it cannot be read the app still works with Streamlit's own dark theme."""
    try:
        css = CSS_PATH.read_text(encoding="utf-8")
    except OSError:
        return
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def variant_color(variant_id: str, is_baseline: bool, order: list[str]) -> str:
    """Colour follows the entity: position in the stable list of variants, never rank in a filtered view."""
    if is_baseline:
        return BASELINE_COLOR
    try:
        idx = order.index(variant_id)
    except ValueError:
        return OTHER_COLOR
    return VARIANT_COLORS[idx] if idx < len(VARIANT_COLORS) else OTHER_COLOR


def style_fig(fig, height: int = 320, legend: bool = True, title: str | None = None, x_title: str | None = None,
              y_title: str | None = None, legend_below: bool = True) -> Any:
    """Apply the EdgeQuant look: transparent card background, recessive solid hairline grid, mono numerals."""
    layout: dict[str, Any] = dict(
        height=height, margin=dict(l=48, r=16, t=36 if title else 12, b=48 if legend and legend_below else 36),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PLOT_BG,
        font=dict(family=MONO, size=11, color=TEXT),
        hoverlabel=dict(bgcolor="#1c2028", bordercolor="#06b6d4", font=dict(family=MONO, size=11, color="#f8fafc")),
        showlegend=legend, bargap=0.38, bargroupgap=0.06,
        legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="left", x=0, font=dict(size=11, color=TEXT),
                    bgcolor="rgba(0,0,0,0)") if legend_below else dict(font=dict(size=11, color=TEXT), bgcolor="rgba(0,0,0,0)"),
    )
    if title:
        layout["title"] = dict(text=title, x=0, xanchor="left", font=dict(family="Geist, Segoe UI, sans-serif", size=13, color="#dfe2ee"))
    fig.update_layout(**layout)
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=GRID, ticks="", tickfont=dict(size=10, color=MUTED),
                     title=dict(text=x_title, font=dict(size=11, color=MUTED)) if x_title else None, automargin=True)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, gridwidth=1, zeroline=False, linecolor="rgba(0,0,0,0)", ticks="",
                     tickfont=dict(size=10, color=MUTED),
                     title=dict(text=y_title, font=dict(size=11, color=MUTED)) if y_title else None, automargin=True)
    return fig


PLOTLY_CONFIG = {"displaylogo": False, "displayModeBar": "hover",
                 "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"], "responsive": True}
