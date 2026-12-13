"""Edge Readiness: host facts + analytical (clearly labelled) suitability for target profiles."""
from __future__ import annotations

import streamlit as st

from core.hardware_detector import TARGET_PROFILES, assess_edge_readiness, int8_hardware_note
from core.model_inspector import estimate_peak_activation_bytes
from ui.components import (Raw, bar_row, card, card_title, check_item, chip, empty_state, esc, hint, html_table, kpi, kpi_grid, kv, md,
                           notice, page_header, pill)
from ui.state import active_model, get_ctx, hardware, latest_experiment
from utils.formatting import fmt_bytes, fmt_ms, MISSING

VERDICTS = {"likely_fits": ("ok", "Likely fits"), "needs_lighter_runtime": ("warn", "Needs lighter runtime"),
            "does_not_fit": ("err", "Does not fit"), "unknown": ("neutral", "Unknown")}


def render() -> None:
    ctx = get_ctx()
    model = active_model()
    hw = hardware()
    page_header("Edge Readiness", "What this host actually reports, and an analytical (not measured) suitability check against edge target profiles.",
                "developer_board", model["name"] if model else None)
    notice("warn", "Edge-device performance has not been verified",
           "Target profiles are analytical memory budgets. Latency and accuracy were measured on THIS host, not on the target hardware. "
           "Treat results as a screening step before testing on the real device.")

    isa = hw.get("isa", {})
    with card("er-host"):
        card_title("Host system (detected)", "computer", "via psutil / OS APIs / ONNX Runtime")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            kv([("Operating system", f"{hw.get('os')} {hw.get('os_release')}"), ("Architecture", hw.get("machine")),
                ("CPU model", hw.get("cpu_model") or "not reported"),
                ("Cores (physical / logical)", f"{hw.get('physical_cpus') or '?'} / {hw.get('logical_cpus')}"),
                ("Max clock", f"{hw['cpu_max_mhz']} MHz" if hw.get("cpu_max_mhz") else "not reported"),
                ("RAM total / available", f"{fmt_bytes(hw.get('ram_total_bytes'))} / {fmt_bytes(hw.get('ram_available_bytes'))}"),
                ("Python", f"{hw.get('python')} ({hw.get('python_impl')})"),
                ("ONNX / ONNX Runtime", f"{hw.get('onnx')} / {hw.get('onnxruntime')}")])
        with c2:
            md('<div class="eq-hint"><b>Execution providers</b> (installed in this ONNX Runtime build)</div>')
            md('<div class="eq-chips" style="margin:.3rem 0 .6rem 0">' + "".join(chip(p, "dim" if p == "AzureExecutionProvider" else "hl") for p in hw.get("providers", [])) + "</div>")
            if "AzureExecutionProvider" in hw.get("providers", []):
                hint("AzureExecutionProvider calls a remote service, so it is never offered for benchmarking (offline-first policy).")
            md('<div class="eq-hint"><b>Integer-SIMD capabilities</b> (queried from the OS, never inferred from the CPU name)</div>')
            tags = []
            for k, v in isa.items():
                tags.append(pill(k.replace("_", "-").upper(), "ok" if v else ("neutral" if v is False else "warn")) +
                            (" " if v is not None else ""))
            md('<div class="eq-chips" style="margin:.3rem 0">' + "".join(tags) + "</div>")
            hint(int8_hardware_note(hw) + ". Grey = absent, amber = could not be determined on this OS.")
            hint(hw.get("gpu_note", ""))

    with card("er-profile"):
        card_title("Target profile", "tune")
        keys = list(TARGET_PROFILES)
        c1, c2, c3 = st.columns([2, 2, 2])
        pk = c1.selectbox("Profile", keys, index=keys.index(st.session_state.get("target_profile", "generic_cpu")),
                          format_func=lambda k: TARGET_PROFILES[k]["label"], key="er_profile")
        st.session_state["target_profile"] = pk
        profile = dict(TARGET_PROFILES[pk])
        if pk == "custom":
            profile["ram_mb"] = c2.number_input("Memory budget (MB)", 16, 1_048_576, 1024, key="er_ram")
        else:
            c2.number_input("Assumed RAM (MB)", value=int(profile["ram_mb"]), disabled=True, key=f"er_ram_{pk}")
        usable = c3.slider("Usable fraction of RAM for inference", 0.2, 0.95, 0.6, 0.05, key="er_usable",
                           help="Share of RAM the inference process may use (rest: OS and other software). An assumption you can change.")
        lat_limit = st.number_input("Optional latency limit (ms, median)", 0.0, 100000.0, 0.0, key="er_lat", help="0 = no limit. Compared with the HOST-measured median.")
        hint(f"{profile['description']}  {profile.get('int8_note', '')}")

    if not model:
        empty_state("developer_board", "No model selected", "Register a model to assess it.")
        return
    exp = latest_experiment(model)
    if not exp:
        empty_state("query_stats", "No benchmark results yet",
                    "Readiness combines model size and shapes with measured host memory/latency. Run a benchmark experiment first.")
        return
    res = exp["results"]
    md(f'<div class="eq-hint" style="margin:.25rem 0 .75rem 0">Using measurements from experiment <code>{esc(exp["id"])}</code> ({esc(exp["created_at"][:16].replace("T", " "))}).</div>')
    summary = []
    details = []
    for vid, v in sorted(res["variants"].items(), key=lambda kv_: (not kv_[1]["is_baseline"], kv_[1]["label"])):
        if v["status"] == "failed":
            continue
        rec = ctx.repo.get_model(vid)
        try:
            full = ctx.library.full_info(vid)
        except Exception:  # noqa: BLE001
            full = {}
        est = estimate_peak_activation_bytes(full) if full else {"peak_bytes": None}
        info = (rec or {}).get("info") or {}
        phys = st.session_state.get(f"er_phys_{vid}", False)
        a = assess_edge_readiness(
            profile, model_size_bytes=v["size_bytes"], activation_estimate_bytes=est.get("peak_bytes"),
            measured_peak_rss_mb=v.get("peak_rss_mb"), measured_rss_increase_mb=v.get("rss_increase_mb"),
            uses_contrib_ops=any(d not in ("ai.onnx", "ai.onnx.ml") for d in (info.get("domain_histogram") or {})),
            has_dynamic_inputs=bool(info.get("has_dynamic_inputs")), usable_fraction=float(usable),
            latency_ms=v["median_ms"], latency_limit_ms=float(lat_limit) or None, physically_tested=phys)
        k, t = VERDICTS[a["verdict"]]
        summary.append([(v["label"], "acc" if v["is_baseline"] else ""), fmt_bytes(v["size_bytes"]),
                        f"{a['activation_estimate_mb']:.2f} MB" if a["activation_estimate_mb"] is not None else MISSING,
                        f"{a['measured_peak_rss_mb']:.0f} MB" if a["measured_peak_rss_mb"] else "n/a",
                        f"{a['budget_mb']:.0f} MB", Raw(pill(t, k)), Raw(pill("estimate", "violet"))])
        details.append((vid, v, a))
    with card("er-summary"):
        card_title("Estimated suitability", "assessment", profile["label"])
        html_table(["Variant", "Model size (measured)", "Activations (est. lower bound)", "Host peak RSS (measured)", "Usable budget (assumed)", "Verdict", "Basis"],
                   summary, num_cols=(1, 2, 3, 4))
        hint("Verdicts compare the lower-bound estimate and the host-measured RSS with the assumed budget. They are screening estimates, not guarantees.")
    for vid, v, a in details:
        with st.expander(f"{v['label']} - checklist & limitations"):
            md("".join(check_item(c["status"], c["item"], c["detail"], c["kind"]) for c in a["checklist"]))
            budget = a["budget_mb"] or 1
            md(bar_row("weights + activation estimate", f"{(a['lower_bound_mb'] or 0):.1f} / {budget:.0f} MB", 100 * (a["lower_bound_mb"] or 0) / budget, "#06b6d4") +
               bar_row("host-measured peak RSS", f"{(a['measured_peak_rss_mb'] or 0):.0f} / {budget:.0f} MB", 100 * (a["measured_peak_rss_mb"] or 0) / budget, "#8b5cf6"))
            st.checkbox("I have validated this variant on the physical target device", key=f"er_phys_{vid}",
                        help="Only tick this if you actually ran it on the target. The app cannot verify it.")
            for lim in a["limitations"]:
                hint("• " + lim)
