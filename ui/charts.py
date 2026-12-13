"""Plotly charts built from stored experiment results (never from fabricated values).

Every function returns ``(figure, dataframe)``; the dataframe is the chart's table-view twin.
Colour follows the variant identity (see ``ui.theme.variant_color``).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ui.theme import BAD, GOOD, GRID, MUTED, PLOT_BG, style_fig, variant_color


def short_label(label: str, others: list[str] | None = None) -> str:
    """Compact chart label: drops the parenthetical details unless that would make two labels identical."""
    import re
    base = re.sub(r"\s*\(.*\)\s*", "", label).strip() or label
    if others is not None and sum(1 for o in others if re.sub(r"\s*\(.*\)\s*", "", o).strip() == base) > 1:
        m = re.search(r"\((.*)\)", label)
        detail = (m.group(1) if m else "").replace("A:QUInt8/W:QInt8", "U8S8").replace("A:QInt8/W:QInt8", "S8S8").replace("QUInt8", "U8").replace("QInt8", "S8")
        return f"{base} · {detail}" if detail else base
    return base


def wrap_label(text: str, width: int = 15) -> str:
    """Break a label into short lines (Plotly <br>) so neighbouring category labels never collide."""
    lines, cur = [], ""
    for word in text.split(" "):
        if cur and len(cur) + 1 + len(word) > width:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    lines.append(cur)
    return "<br>".join(lines)


def _names(res: dict[str, Any]) -> dict[str, str]:
    labels = [v["label"] for v in _vars(res)]
    return {v["label"]: short_label(v["label"], labels) for v in _vars(res)}


def _vars(res: dict[str, Any]) -> list[dict[str, Any]]:
    items = list(res["variants"].values())
    items.sort(key=lambda v: (not v["is_baseline"], v["label"]))
    return [v for v in items if v["status"] != "failed"]


def _acc(acc: dict[str, Any] | None, vid: str) -> dict[str, Any]:
    return ((acc or {}).get("variants") or {}).get(vid, {}) if acc else {}


def _col(v: dict[str, Any], order: list[str]) -> str:
    return variant_color(v["variant_id"], v["is_baseline"], order)


def metrics_frame(res: dict[str, Any], acc: dict[str, Any] | None = None) -> pd.DataFrame:
    rows = []
    for v in _vars(res):
        a = _acc(acc, v["variant_id"])
        lat = v.get("latency") or {}
        rows.append({
            "Variant": v["label"], "Median (ms)": v["median_ms"], "Mean (ms)": v["mean_ms"], "P95 (ms)": v["p95_ms"],
            "Std (ms)": lat.get("std_ms"), "Throughput (samples/s)": v["throughput_sps"],
            "Size (MB)": (v["size_bytes"] or 0) / 1048576 if v["size_bytes"] else None,
            "Top-1 (%)": a["top1"] * 100 if a.get("available") and a.get("top1") is not None else None,
            "Peak RSS (MB)": v["peak_rss_mb"], "Samples": lat.get("n"), "Rounds": v["rounds_completed"],
        })
    return pd.DataFrame(rows)


def _bar(res: dict[str, Any], order: list[str], value_of, text_of, hover_of, y_title: str, height: int,
         whisker_of=None, ymin: float | None = None, ymax: float | None = None, acc: dict[str, Any] | None = None):
    """One trace per variant (so each gets a legend entry and a stable colour); value shown under the bar's name."""
    fig = go.Figure()
    names = _names(res)
    for v in _vars(res):
        val = value_of(v)
        if val is None:
            continue
        err = whisker_of(v) if whisker_of else None
        cat = f"{wrap_label(names[v['label']])}<br><b>{text_of(v)}</b>"
        fig.add_trace(go.Bar(
            x=[cat], y=[val], name=names[v["label"]], marker=dict(color=_col(v, order), line=dict(width=0)),
            error_y=dict(type="data", symmetric=False, array=[err[1]], arrayminus=[err[0]], color="#dfe2ee", thickness=1.2, width=6)
            if err else None,
            hovertemplate=f"<b>{v['label']}</b><br>{hover_of(v)}<extra></extra>", cliponaxis=False))
    style_fig(fig, height, y_title=y_title)
    fig.update_layout(barmode="overlay", bargap=0.45, margin=dict(l=56, r=16, t=16, b=96))
    fig.update_xaxes(tickangle=0, tickfont=dict(size=11, color="#dfe2ee"))
    if ymin is not None or ymax is not None:
        fig.update_yaxes(range=[ymin, ymax])
    return fig


def latency_bars(res: dict[str, Any], order: list[str], height: int = 340) -> tuple[go.Figure, pd.DataFrame]:
    def whisker(v):
        return (0.0, max(0.0, v["p95_ms"] - v["median_ms"])) if v["p95_ms"] else None
    fig = _bar(res, order, lambda v: v["median_ms"], lambda v: f"{v['median_ms']:.3f} ms",
               lambda v: (f"median {v['median_ms']:.4f} ms<br>P95 {v['p95_ms']:.4f} ms<br>run-to-run σ "
                          f"{(v.get('latency') or {}).get('round_median_std_ms') or float('nan'):.4f} ms") if v["p95_ms"] else f"median {v['median_ms']:.4f} ms",
               "median latency (ms) · lower is better", height, whisker_of=whisker)
    return fig, metrics_frame(res)[["Variant", "Median (ms)", "P95 (ms)", "Std (ms)", "Samples"]]


def throughput_bars(res: dict[str, Any], order: list[str], height: int = 340) -> tuple[go.Figure, pd.DataFrame]:
    fig = _bar(res, order, lambda v: v["throughput_sps"], lambda v: f"{v['throughput_sps']:.0f} /s",
               lambda v: f"{v['throughput_sps']:.1f} samples/s (batch {v.get('batch_size')})", "samples / second · higher is better", height)
    return fig, metrics_frame(res)[["Variant", "Throughput (samples/s)"]]


def size_bars(res: dict[str, Any], order: list[str], height: int = 340) -> tuple[go.Figure, pd.DataFrame]:
    base = next((v for v in _vars(res) if v["is_baseline"]), None)

    def txt(v):
        mb = (v["size_bytes"] or 0) / 1048576
        red = f" ({(1 - v['size_bytes'] / base['size_bytes']) * 100:+.0f}%)" if base and not v["is_baseline"] and base["size_bytes"] else ""
        return f"{mb:.2f} MB{red}"
    fig = _bar(res, order, lambda v: (v["size_bytes"] or 0) / 1048576 if v["size_bytes"] else None, txt,
               lambda v: f"{(v['size_bytes'] or 0) / 1048576:.3f} MB on disk", "model file size (MB) · lower is better", height)
    return fig, metrics_frame(res)[["Variant", "Size (MB)"]]


def accuracy_bars(res: dict[str, Any], acc: dict[str, Any] | None, order: list[str], height: int = 340
                  ) -> tuple[go.Figure, pd.DataFrame] | None:
    vs = [v for v in _vars(res) if _acc(acc, v["variant_id"]).get("available")]
    if not vs:
        return None

    def whisker(v):
        a = _acc(acc, v["variant_id"])
        ci = a.get("top1_ci95") or [None, None]
        if ci[0] is None:
            return None
        return ((a["top1"] - ci[0]) * 100, (ci[1] - a["top1"]) * 100)
    lo = min(_acc(acc, v["variant_id"])["top1"] * 100 for v in vs) - 8
    fig = _bar(res, order, lambda v: _acc(acc, v["variant_id"])["top1"] * 100 if _acc(acc, v["variant_id"]).get("available") else None,
               lambda v: f"{_acc(acc, v['variant_id'])['top1'] * 100:.2f}%",
               lambda v: f"top-1 {_acc(acc, v['variant_id'])['top1'] * 100:.2f}% on {_acc(acc, v['variant_id']).get('n_evaluated')} samples (whisker = 95% CI)",
               "top-1 accuracy (%) · whisker = 95% CI", height, whisker_of=whisker, ymin=max(0.0, min(lo, 90.0)), ymax=102)
    return fig, metrics_frame(res, acc)[["Variant", "Top-1 (%)"]].dropna()


def accuracy_delta(res: dict[str, Any], acc: dict[str, Any] | None, height: int = 260) -> tuple[go.Figure, pd.DataFrame] | None:
    rows = []
    for v in _vars(res):
        a = _acc(acc, v["variant_id"])
        if not v["is_baseline"] and a.get("top1_delta_abs") is not None:
            rows.append((_names(res)[v["label"]], a["top1_delta_abs"] * 100, a.get("regressions"), a.get("improvements")))
    if not rows:
        return None
    fig = go.Figure(go.Bar(
        x=[r[0] for r in rows], y=[r[1] for r in rows], marker=dict(color=[GOOD if r[1] >= 0 else BAD for r in rows]),
        text=[f"{r[1]:+.2f} pt" for r in rows], textposition="outside", textfont=dict(size=11, color="#dfe2ee"),
        customdata=[[r[2], r[3]] for r in rows],
        hovertemplate="<b>%{x}</b><br>Δ top-1 %{y:+.2f} pt vs FP32<br>regressions %{customdata[0]} · improvements %{customdata[1]}<extra></extra>",
        name="Δ top-1"))
    style_fig(fig, height, legend=False, y_title="Δ top-1 vs FP32 (percentage points)")
    fig.add_hline(y=0, line_color="#869397", line_width=1)
    return fig, pd.DataFrame(rows, columns=["Variant", "Δ top-1 (pt)", "Regressions", "Improvements"])


def latency_distribution(res: dict[str, Any], order: list[str], height: int = 320) -> tuple[go.Figure, pd.DataFrame] | None:
    vs = [v for v in _vars(res) if v.get("rounds_ms")]
    if not vs:
        return None
    fig = go.Figure()
    allv = np.concatenate([np.concatenate([np.asarray(r) for r in v["rounds_ms"]]) for v in vs])
    hi = float(np.percentile(allv, 99.5))
    rows = []
    for v in vs:
        s = np.concatenate([np.asarray(r) for r in v["rounds_ms"]])
        rows.append({"Variant": v["label"], "n": s.size, "min": s.min(), "median": np.median(s), "p95": np.percentile(s, 95) if s.size >= 20 else None,
                     "max": s.max()})
        fig.add_trace(go.Histogram(x=s[s <= hi], name=_names(res)[v["label"]], histnorm="probability density", opacity=0.55,
                                   marker=dict(color=_col(v, order), line=dict(width=0)), nbinsx=50,
                                   hovertemplate=f"<b>{v['label']}</b><br>%{{x:.4f}} ms<extra></extra>"))
        fig.add_vline(x=float(np.median(s)), line_color=_col(v, order), line_width=2)
    style_fig(fig, height, x_title="latency per inference (ms) · lines = medians · tail clipped at P99.5", y_title="density")
    fig.update_layout(barmode="overlay")
    return fig, pd.DataFrame(rows)


def round_variability(res: dict[str, Any], order: list[str], height: int = 300) -> tuple[go.Figure, pd.DataFrame] | None:
    vs = [v for v in _vars(res) if (v.get("latency") or {}).get("round_medians_ms")]
    if not vs or max(len(v["latency"]["round_medians_ms"]) for v in vs) < 2:
        return None
    fig = go.Figure()
    rows = []
    for v in vs:
        meds = v["latency"]["round_medians_ms"]
        fig.add_trace(go.Scatter(x=list(range(1, len(meds) + 1)), y=meds, mode="lines+markers", name=_names(res)[v["label"]],
                                 line=dict(color=_col(v, order), width=2),
                                 marker=dict(size=9, color=_col(v, order), line=dict(color=PLOT_BG, width=2)),
                                 hovertemplate=f"<b>{v['label']}</b><br>round %{{x}} median %{{y:.4f}} ms<extra></extra>"))
        for i, m in enumerate(meds, 1):
            rows.append({"Variant": v["label"], "Round": i, "Median (ms)": m})
    style_fig(fig, height, x_title="benchmark round", y_title="round median latency (ms)")
    fig.update_xaxes(dtick=1)
    return fig, pd.DataFrame(rows)


def scatter(res: dict[str, Any], acc: dict[str, Any] | None, order: list[str], x: str, y: str, height: int = 320
            ) -> tuple[go.Figure, pd.DataFrame] | None:
    """x/y in {'latency','size','accuracy'}. Marker area encodes model size unless size is an axis."""
    df = metrics_frame(res, acc)
    cols = {"latency": ("Median (ms)", "median latency (ms)"), "size": ("Size (MB)", "model size (MB)"),
            "accuracy": ("Top-1 (%)", "top-1 accuracy (%)")}
    xc, xl = cols[x]
    yc, yl = cols[y]
    d = df.dropna(subset=[xc, yc])
    if d.empty:
        return None
    fig = go.Figure()
    byname = {v["label"]: v for v in _vars(res)}
    sizes = d["Size (MB)"].fillna(d["Size (MB)"].max()).to_numpy()
    sref = 2.0 * max(sizes.max(), 1e-9) / (36.0 ** 2)
    for _, r in d.iterrows():
        v = byname[r["Variant"]]
        fig.add_trace(go.Scatter(
            x=[r[xc]], y=[r[yc]], mode="markers+text", name=_names(res)[r["Variant"]], text=[_names(res)[r["Variant"]]], textposition="top center",
            textfont=dict(size=10, color="#dfe2ee"),
            marker=dict(size=[r["Size (MB)"] if pd.notna(r["Size (MB)"]) else sizes.max()], sizemode="area", sizeref=sref, sizemin=9,
                        color=_col(v, order), line=dict(color=PLOT_BG, width=2)),
            hovertemplate=f"<b>{r['Variant']}</b><br>{xl}: %{{x:.4g}}<br>{yl}: %{{y:.4g}}<br>size {r['Size (MB)']:.3f} MB<extra></extra>"))
    style_fig(fig, height, x_title=xl, y_title=yl)
    fig.update_xaxes(showgrid=True, gridcolor=GRID)
    return fig, d[list(dict.fromkeys(["Variant", xc, yc, "Size (MB)"]))]
