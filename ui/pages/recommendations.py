"""Recommendations: deterministic, evidence-based and explainable."""
from __future__ import annotations

import streamlit as st

from core.recommendation_engine import Constraints, METHOD_TEXT, PRIORITY_WEIGHTS
from ui.components import (Raw, card, card_title, chip, empty_state, esc, hint, html_table, kv, md, notice, page_header, pill)
from ui.state import active_model, get_ctx
from utils.formatting import fmt_ts, MISSING

CATEGORY_ICON = {"best_overall": "emoji_events", "fastest": "bolt", "smallest": "compress", "most_accurate": "target",
                 "best_balanced": "balance", "best_satisfying": "task_alt"}


def render() -> None:
    ctx = get_ctx()
    model = active_model()
    page_header("Recommendations", "Which variant should you ship? Ranked from measured results under your constraints - with the evidence and the trade-offs.",
                "psychology", model["name"] if model else None)
    if not model:
        empty_state("psychology", "No model selected", "Register a model, quantize it and benchmark the variants first.")
        return
    exps = ctx.repo.list_experiments(model_hash=model["sha256"], status="completed", limit=30)
    if not exps:
        empty_state("psychology", "No completed experiment to reason about",
                    "Recommendations are computed from recorded measurements only. Run a benchmark experiment in Benchmark Studio first.")
        return
    ids = [e["id"] for e in exps]
    want = st.session_state.get("selected_experiment_id")
    pick = st.selectbox("Experiment", ids, index=ids.index(want) if want in ids else 0, key="rec_exp",
                        format_func=lambda i: next(f"{e['id']} · {fmt_ts(e['created_at'])}" + (f" · {e['name']}" if e.get("name") else "") for e in exps if e["id"] == i))
    exp = ctx.repo.get_experiment(pick)
    res = exp["results"]
    providers = sorted({v["provider"] for v in res["variants"].values() if v.get("provider")})

    with card("rec-constraints"):
        card_title("Deployment constraints", "rule", "hard limits are never hidden by a high score")
        c1, c2, c3, c4 = st.columns(4)
        max_size = c1.number_input("Max model size (MB)", 0.0, 100000.0, 0.0, 0.1, key="rc_size", help="0 = no limit")
        max_lat = c2.number_input("Max median latency (ms)", 0.0, 100000.0, 0.0, 0.01, format="%.3f", key="rc_lat", help="0 = no limit; compared with HOST measurements")
        min_acc = c3.number_input("Min top-1 accuracy (%)", 0.0, 100.0, 0.0, 0.1, key="rc_acc", help="0 = no limit; requires an accuracy measurement")
        mem = c4.number_input("Memory budget (MB peak RSS)", 0.0, 1_000_000.0, 0.0, 1.0, key="rc_mem", help="0 = no limit; compared with HOST peak RSS")
        c5, c6 = st.columns([1, 2])
        prov = c5.selectbox("Preferred execution provider", ["Any"] + providers, key="rc_prov")
        prio = c6.radio("Priority", list(PRIORITY_WEIGHTS), horizontal=True, index=3, key="rc_prio",
                        format_func=lambda p: {"speed": "Speed", "size": "Size", "accuracy": "Accuracy", "balanced": "Balanced"}[p])
        w = PRIORITY_WEIGHTS[prio]
        hint(f"Weights for “{prio}”: speed {w['speed']:.2f} · size {w['size']:.2f} · accuracy {w['accuracy']:.2f} (accuracy dropped when unavailable).")
    k = Constraints(max_size_mb=max_size or None, max_latency_ms=max_lat or None, min_accuracy=(min_acc / 100) if min_acc else None,
                    memory_budget_mb=mem or None, preferred_provider=None if prov == "Any" else prov, priority=prio)
    st.session_state["constraints"] = k.to_dict()
    from core.experiment_manager import ExperimentManager
    rec = ctx.experiments.recommendation_for(pick, k)

    kind = {"constraints_satisfied": "ok", "constraints_not_satisfied": "err", "no_constraints": "info", "no_valid_candidates": "warn"}.get(rec["verdict"], "info")
    notice(kind, {"constraints_satisfied": "Constraints satisfied", "constraints_not_satisfied": "No candidate satisfies all constraints",
                  "no_constraints": "Ranking without hard constraints", "no_valid_candidates": "Not enough valid measurements"}.get(rec["verdict"], "Result"),
           rec.get("summary", ""))
    for n in rec.get("notes", []):
        notice("info", "Note", n)

    if rec["ranking"]:
        with card("rec-rank"):
            card_title("Ranking", "leaderboard", "valid candidates only")
            rows = []
            for i, r in enumerate(rec["ranking"], 1):
                st_ = Raw(pill("meets constraints", "ok") if not r["violations"] and not r["unverified"] else
                          (pill(f"{len(r['violations'])} violated", "err") if r["violations"] else pill("unverified", "warn")))
                rows.append([i, (r["label"], "acc" if i == 1 else ""), f"{r['score']:.3f}",
                             f"{r['score_parts'].get('speed', 0):.2f}", f"{r['score_parts'].get('size', 0):.2f}",
                             f"{r['score_parts']['accuracy']:.2f}" if "accuracy" in r["score_parts"] else ("n/a", "dim"), st_])
            html_table(["#", "Variant", "Score", "Speed", "Size", "Accuracy", "Constraints"], rows, num_cols=(0, 2, 3, 4, 5))
            hint("Sub-scores are min-max normalised across the valid candidates (1 = best of this set, not an absolute quality).")
            if rec["excluded"]:
                for e in rec["excluded"]:
                    notice("warn", f"{e['label']} excluded from ranking", "Insufficient evidence: " + "; ".join(e["reasons"]))

    for r in rec["recommendations"]:
        violated = bool(r["constraints"]["violated"] or r["constraints"]["unverified"])
        m = r["supporting_metrics"]
        body = ["<div class=\"eq-rec " + ("warnrec" if violated else "") + "\">",
                f'<h4>{esc(r["headline"])}</h4>',
                "<ul>" + "".join(f"<li>{esc(x)}</li>" for x in r["why"]) + "</ul>",
                f'<div class="m">median {m["median_ms"]:.3f} ms'
                + (f" · P95 {m['p95_ms']:.3f} ms" if m.get("p95_ms") else "")
                + (f" · {m['throughput_sps']:.0f} samples/s" if m.get("throughput_sps") else "")
                + f" · {m['size_mb']:.2f} MB"
                + (f" · top-1 {m['top1'] * 100:.2f}%" if m.get("top1") is not None else " · accuracy unmeasured")
                + (f" · peak RSS {m['peak_rss_mb']:.0f} MB" if m.get("peak_rss_mb") else "") + "</div>"]
        cons = [pill(c, "ok") for c in r["constraints"]["satisfied"]] + [pill(c, "err") for c in r["constraints"]["violated"]] + \
               [pill(c, "warn") for c in r["constraints"]["unverified"]]
        if cons:
            body.append('<div class="eq-chips" style="margin:.4rem 0">' + "".join(cons) + "</div>")
        if r["tradeoffs"]:
            body.append('<div class="eq-hint"><b>Trade-offs</b></div><ul>' + "".join(f"<li>{esc(t)}</li>" for t in r["tradeoffs"]) + "</ul>")
        lvl = r["evidence"]["level"]
        body.append(f'<div class="eq-chips" style="margin:.3rem 0">{pill("evidence: " + lvl, {"high": "ok", "medium": "warn", "low": "err"}[lvl])}'
                    + "".join(chip(d, "dim") for d in r["evidence"]["details"]) + "</div>")
        body.append('<div class="eq-hint"><b>What would improve confidence</b></div><ul>' + "".join(f"<li>{esc(t)}</li>" for t in r["next_experiments"][:4]) + "</ul>")
        body.append("</div>")
        md("".join(body))

    with st.expander("Scoring method"):
        md(f'<div class="eq-body">{esc(METHOD_TEXT)}</div>')
    if st.button("Save this recommendation to the experiment record", key="rec_save", icon=":material/save:"):
        from utils.serialization import to_jsonable
        ctx.repo.update_experiment(pick, recommendation=to_jsonable(rec))
        st.toast("Saved. Reports now use these constraints.", icon=":material/check:")
