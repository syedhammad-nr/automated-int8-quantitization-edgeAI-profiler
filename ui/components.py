"""Reusable UI building blocks (HTML fragments + small Streamlit helpers).

All dynamic text is HTML-escaped unless it is wrapped in ``Raw``: model names, node names, error
messages and dataset descriptions come from untrusted files.
"""
from __future__ import annotations

import html
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Sequence

import streamlit as st

from utils.formatting import MISSING


class Raw(str):
    """Marks a string as trusted HTML."""


def esc(x: Any) -> str:
    if isinstance(x, Raw):
        return str(x)
    return html.escape("" if x is None else str(x), quote=True)


def md(fragment: str) -> None:
    """Render an HTML fragment. Fragments must not contain blank lines or 4-space indents."""
    st.markdown(fragment, unsafe_allow_html=True)


def icon(name: str, size: int | None = None, color: str | None = None) -> str:
    style = []
    if size:
        style.append(f"font-size:{size}px")
    if color:
        style.append(f"color:{color}")
    st_attr = f' style="{";".join(style)}"' if style else ""
    return f'<span class="eq-icon material-symbols-rounded"{st_attr} aria-hidden="true">{esc(name)}</span>'


def pill(text: str, kind: str = "neutral", icon_name: str | None = None, title: str | None = None) -> str:
    ic = icon(icon_name) if icon_name else ""
    t = f' title="{esc(title)}"' if title else ""
    return f'<span class="eq-pill {esc(kind)}"{t}>{ic}{esc(text)}</span>'


def chip(text: str, kind: str = "") -> str:
    return f'<span class="eq-chip {esc(kind)}">{esc(text)}</span>'


def dot(kind: str = "", pulse: bool = False) -> str:
    return f'<span class="eq-dot {esc(kind)} {"pulse" if pulse else ""}"></span>'


def status_pill(status: str) -> str:
    kinds = {"completed": ("ok", "Completed"), "running": ("cyan", "Running"), "failed": ("err", "Failed"),
             "incomplete": ("warn", "Incomplete"), "valid": ("ok", "Valid"), "warnings": ("warn", "Valid · warnings"),
             "invalid": ("err", "Invalid")}
    kind, label = kinds.get(status, ("neutral", status or "unknown"))
    return pill(label, kind)


def card(key: str):
    """A bordered card container (styled via the ``st-key-eqcard-*`` class)."""
    return st.container(border=True, key=f"eqcard-{key}")


def hero(key: str):
    return st.container(border=True, key=f"eqhero-{key}")


def card_title(title: str, icon_name: str | None = None, right: str | None = None) -> None:
    left = (icon(icon_name) if icon_name else "") + f"<span>{esc(title)}</span>"
    r = f'<span class="right">{esc(right)}</span>' if right else ""
    md(f'<div class="eq-card-title"><div class="left">{left}</div>{r}</div>')


def hint(text: str) -> None:
    md(f'<div class="eq-hint">{esc(text)}</div>')


def page_header(title: str, description: str, icon_name: str, model_name: str | None = None, extra: str = "") -> None:
    crumb = (f'<div class="eq-context"><span class="crumb">{icon("folder_open", 16)}<span>workspace</span>'
             f'<span class="sep">/</span><span class="strong">{esc(model_name) if model_name else "no model selected"}</span></span>'
             f'{pill("Local · offline-first", "ok")}{extra}</div>')
    head = (f'<div class="eq-page-head"><div class="eq-page-icon">{icon(icon_name, 22)}</div>'
            f'<div><h1 class="eq-page-title">{esc(title)}</h1><div class="eq-page-desc">{esc(description)}</div></div></div>')
    md(crumb + head)


def kpi(label: str, value: Any, unit: str = "", sub: str = "", badge: str | None = None, badge_kind: str = "ok",
        foot: Sequence[Any] | None = None, title: str | None = None) -> str:
    na = value in (None, "", MISSING)
    num = esc(MISSING if na else value)
    badge_html = pill(badge, badge_kind) if badge else ""
    foot_html = ""
    if foot:
        parts = []
        for f in foot:
            if isinstance(f, tuple):
                parts.append(f'<span class="{esc(f[1])}">{esc(f[0])}</span>')
            else:
                parts.append(f"<span>{esc(f)}</span>")
        foot_html = '<div class="foot">' + '<span class="sepv">|</span>'.join(parts) + "</div>"
    t = f' title="{esc(title)}"' if title else ""
    return (f'<div class="eq-kpi"{t}><div><div class="top"><div><div class="lbl">{esc(label)}</div>'
            f'<div class="sub">{esc(sub)}</div></div>{badge_html}</div>'
            f'<div class="val"><span class="num {"na" if na else ""}">{num}</span>'
            f'{"" if na or not unit else f"<span class=unit>{esc(unit)}</span>"}</div></div>{foot_html}</div>')


def kpi_grid(cards: Sequence[str], cols: int | None = None) -> None:
    cls = f" cols-{cols}" if cols and cols != 4 else ""
    md(f'<div class="eq-kpi-grid{cls}">{"".join(cards)}</div>')


def stat_strip(items: Sequence[tuple[str, Any, str, str]]) -> None:
    """Compact row of counters: (label, value, sub-text, tone) with tone in '', 'good', 'bad'."""
    cells = []
    for label, value, sub, tone in items:
        na = value in (None, "", MISSING)
        cells.append(f'<div class="cell"><div class="lbl">{esc(label)}</div><div class="num {"na" if na else esc(tone)}">{esc(MISSING if na else value)}</div>'
                     f'<div class="sub">{esc(sub)}</div></div>')
    md(f'<div class="eq-strip">{"".join(cells)}</div>')


def notice(kind: str, title: str, body: str = "", detail: str | None = None) -> None:
    """kind: info | ok | warn | err | sample. ``detail`` is shown in a collapsible block."""
    icons = {"info": "info", "ok": "check_circle", "warn": "warning", "err": "error", "sample": "science"}
    d = f"<details><summary>technical details</summary><pre>{esc(detail)}</pre></details>" if detail else ""
    b = f'<div class="b">{esc(body)}</div>' if body else ""
    md(f'<div class="eq-notice {esc(kind)}">{icon(icons.get(kind, "info"))}<div><div class="t">{esc(title)}</div>{b}{d}</div></div>')


def empty_state(icon_name: str, title: str, body: str) -> None:
    md(f'<div class="eq-empty">{icon(icon_name, 36)}<div class="t">{esc(title)}</div><div class="b">{esc(body)}</div></div>')


def steps(items: Sequence[tuple[str, str, bool]]) -> None:
    out = []
    for i, (label, desc, done) in enumerate(items, 1):
        out.append(f'<div class="eq-step {"done" if done else ""}"><div class="n">STEP {i}{" ✓" if done else ""}</div>'
                   f'<div class="l">{esc(label)}</div><div class="d">{esc(desc)}</div></div>')
    md(f'<div class="eq-steps">{"".join(out)}</div>')


Cell = Any  # str | Raw | (text, css_class)


def html_table(headers: Sequence[str], rows: Sequence[Sequence[Cell]], num_cols: Sequence[int] = (),
               row_classes: Sequence[str] | None = None) -> None:
    th = "".join(f'<th class="{"num" if i in num_cols else ""}">{esc(h)}</th>' for i, h in enumerate(headers))
    body = []
    for ri, r in enumerate(rows):
        tds = []
        for i, c in enumerate(r):
            cls = "num" if i in num_cols else ""
            if isinstance(c, tuple):
                txt, extra = c
                cls = f"{cls} {extra}".strip()
            else:
                txt = c
            tds.append(f'<td class="{cls}">{esc(MISSING if txt is None else txt)}</td>')
        rc = f' class="{esc(row_classes[ri])}"' if row_classes and row_classes[ri] else ""
        body.append(f"<tr{rc}>{''.join(tds)}</tr>")
    md(f'<div class="eq-table-wrap"><table class="eq-table"><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def kv(items: Sequence[tuple[str, Any]]) -> None:
    rows = "".join(f'<div class="k">{esc(k)}</div><div class="v">{esc(MISSING if v in (None, "") else v)}</div>' for k, v in items)
    md(f'<div class="eq-kv">{rows}</div>')


def check_item(status: str, label: str, detail: str = "", kind: str = "") -> str:
    icons = {"pass": "check_circle", "fail": "cancel", "warn": "warning", "pending": "pending", "unknown": "help"}
    tags = {"pass": "[PASS]", "fail": "[FAIL]", "warn": "[WARN]", "pending": "[PENDING]", "unknown": "[UNKNOWN]"}
    k = f" · {kind}" if kind else ""
    det = f'<div class="detail">{esc(detail)}{esc(k)}</div>' if detail or kind else ""
    return (f'<div class="eq-check {esc(status)}"><div class="l">{icon(icons.get(status, "help"))}<div><div>{esc(label)}</div>{det}</div></div>'
            f'<span class="st">{tags.get(status, "")}</span></div>')


def bar_row(label: str, value_text: str, pct: float | None, color: str = "#06b6d4", tall: bool = False) -> str:
    w = 0 if pct is None else max(0.0, min(100.0, pct))
    return (f'<div class="eq-bar-row"><div class="meta"><span>{esc(label)}</span><span>{esc(value_text)}</span></div>'
            f'<div class="eq-bar {"tall" if tall else "thin"}"><span style="width:{w:.1f}%;background:{color}"></span></div></div>')


@contextmanager
def progress_ui(title: str, expanded: bool = True) -> Iterator[tuple[Callable[[float, str], None], Any]]:
    """Status box + progress bar with a throttled callback suitable for worker progress events."""
    with st.status(title, expanded=expanded) as status:
        bar = st.progress(0.0, text="Starting…")
        last = {"t": 0.0}

        def cb(frac: float, msg: str) -> None:
            now = time.monotonic()
            if now - last["t"] >= 0.12 or frac >= 1.0:
                bar.progress(min(max(float(frac), 0.0), 1.0), text=str(msg)[:150])
                last["t"] = now

        yield cb, status


def fmt_delta_cell(value: float | None, digits: int = 1, good_when_positive: bool = True, suffix: str = "%") -> Cell:
    if value is None:
        return (MISSING, "dim")
    good = (value > 0) == good_when_positive
    if abs(value) < 0.05:
        return (f"{value:+.{digits}f}{suffix}", "dim")
    return (f"{value:+.{digits}f}{suffix}", "good" if good else "bad")


def table_view(df, label: str = "Table view") -> None:
    """Accessible twin of a chart: the same numbers as a table."""
    with st.expander(label, expanded=False):
        st.dataframe(df, hide_index=True)


def goto(page_key: str) -> None:
    pages = st.session_state.get("_pages", {})
    if page_key in pages:
        st.switch_page(pages[page_key])
