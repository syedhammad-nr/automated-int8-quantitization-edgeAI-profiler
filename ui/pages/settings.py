"""Settings & Diagnostics."""
from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import APP_VERSION, save_user_settings
from core.diagnostics import installed_versions, run_diagnostics
from core.isolation import run_task
from ui.components import (Raw, card, card_title, check_item, chip, empty_state, esc, hint, html_table, kv, md, notice, page_header, pill)
from ui.state import active_model, flash, get_ctx, hardware, reset_ctx
from utils.formatting import fmt_bytes
from utils.validation import ValidationError


def render() -> None:
    ctx = get_ctx()
    s = ctx.settings
    model = active_model()
    page_header("Settings & Diagnostics", "Folders, defaults, limits, storage, database health and an actionable environment check. No secrets are needed or stored.",
                "settings_ethernet", model["name"] if model else None)
    t1, t2, t3, t4 = st.tabs(["Settings", "Storage & artifacts", "Database", "Diagnostics"])
    with t1:
        _settings(ctx)
    with t2:
        _storage(ctx)
    with t3:
        _database(ctx)
    with t4:
        _diagnostics(ctx)


def _settings(ctx) -> None:
    s = ctx.settings
    hw = hardware()
    with card("set-form"):
        card_title("Application settings", "tune")
        with st.form("settings_form"):
            c1, c2 = st.columns(2)
            art = c1.text_input("Artifact storage directory", str(s.artifacts_dir), help="Models, quantized variants, uploads and metadata are stored here.")
            rep = c2.text_input("Report output directory", str(s.reports_dir))
            c3, c4, c5 = st.columns(3)
            level = c3.selectbox("Logging level", ["DEBUG", "INFO", "WARNING", "ERROR"], index=["DEBUG", "INFO", "WARNING", "ERROR"].index(s.log_level))
            provs = hw.get("providers") or ["CPUExecutionProvider"]
            prov = c4.selectbox("Default execution provider", provs, index=provs.index(s.default_provider) if s.default_provider in provs else 0)
            max_thr = int(hw.get("logical_cpus") or 1)
            thr = c5.number_input("Default threads", 1, max_thr, min(int(s.default_threads), max_thr))
            st.markdown("**Default benchmark configuration**")
            d1, d2, d3, d4 = st.columns(4)
            batch = d1.number_input("Batch size", 1, 256, int(s.default_batch_size))
            warm = d2.number_input("Warm-up", 0, 5000, int(s.default_warmup))
            its = d3.number_input("Iterations / round", 5, 100000, int(s.default_iterations))
            rnd = d4.number_input("Rounds", 1, 50, int(s.default_rounds))
            st.markdown("**Safety limits**")
            e1, e2 = st.columns(2)
            mm = e1.number_input("Max model size (MB)", 1, 20000, int(s.max_model_mb))
            md_ = e2.number_input("Max dataset size (MB)", 1, 20000, int(s.max_dataset_mb))
            ok = st.form_submit_button("Save settings", type="primary", icon=":material/save:")
        if ok:
            try:
                for label, p in (("artifact", art), ("report", rep)):
                    pp = Path(p).expanduser()
                    pp.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=pp):
                        pass
                save_user_settings({"artifacts_dir": art, "reports_dir": rep, "log_level": level, "default_provider": prov,
                                    "default_threads": int(thr), "default_batch_size": int(batch), "default_warmup": int(warm),
                                    "default_iterations": int(its), "default_rounds": int(rnd), "max_model_mb": int(mm), "max_dataset_mb": int(md_)})
                reset_ctx()
                flash("ok", "Settings saved", "Existing models stay where they are; new files use the new folders.")
                st.rerun()
            except (OSError, ValidationError) as exc:
                notice("err", "Settings not saved", f"A folder is not writable or invalid: {exc}")
    with card("set-theme"):
        card_title("Appearance", "palette")
        md('<div class="eq-body">EdgeQuant Studio ships one dark theme (charcoal/midnight with cyan and violet accents). Fonts (Geist, JetBrains Mono) are bundled, '
           'so the interface renders identically offline. The OS “reduce motion” preference is respected automatically.</div>')
    with card("set-offline"):
        card_title("Network & privacy", "lock")
        md('<div class="eq-body">The app listens on <code>localhost</code> only, sends no telemetry and makes no network requests on its own. Internet is needed only for '
           '(1) the initial <code>pip install</code>, (2) an explicit model download in Model Lab, and (3) optional PyTorch conversion with pretrained weights. '
           'After installation, run it offline.</div>')


def _storage(ctx) -> None:
    usage = ctx.artifacts.disk_usage()
    total = sum(usage.values())
    with card("st-usage"):
        card_title("Disk usage", "hard_drive", f"total {fmt_bytes(total)}")
        rows = [[k, fmt_bytes(v), str({"models": ctx.settings.models_dir, "quantized": ctx.settings.quantized_dir, "uploads": ctx.settings.uploads_dir,
                                       "metadata": ctx.settings.metadata_dir, "tmp": ctx.settings.tmp_dir, "reports": ctx.settings.reports_dir,
                                       "logs": ctx.settings.logs_dir, "samples": ctx.settings.samples_dir, "calibration": ctx.settings.calibration_dir,
                                       "database": ctx.settings.db_path}.get(k, ""))] for k, v in sorted(usage.items(), key=lambda kv_: -kv_[1])]
        html_table(["Area", "Size", "Location"], rows)
        c1, c2 = st.columns([1, 3])
        if c1.button("Clean temporary files", key="st_clean", icon=":material/cleaning_services:"):
            freed = ctx.artifacts.clean_tmp(older_than_s=300)
            st.toast(f"Freed {fmt_bytes(freed)}", icon=":material/check:")
            st.rerun()
        hint("Only the temporary task folder is cleaned; models, variants and reports are never removed automatically.")
    with card("st-art"):
        card_title("Model artifact management", "inventory_2")
        known = set()
        for m in ctx.repo.list_models():
            known.add(m["file_path"])
        orphans = ctx.artifacts.orphan_files(known)
        if not orphans:
            md('<div class="eq-body">No orphaned files: every file in the managed library is referenced by a database record.</div>')
        else:
            notice("warn", f"{len(orphans)} file(s) in the artifacts folder are not referenced by any record",
                   "They may be leftovers from deleted experiments or interrupted runs. Select the ones to delete.")
            names = {str(p): f"{p.name} ({fmt_bytes(p.stat().st_size)})" for p in orphans}
            chosen = st.multiselect("Orphaned files", list(names), format_func=lambda x: names[x], key="st_orph")
            ok = st.checkbox("I understand these files will be permanently deleted", key="st_orph_ok")
            if st.button("Delete selected files", disabled=not (chosen and ok), type="primary", key="st_orph_del", icon=":material/delete:"):
                n = sum(1 for c in chosen if ctx.artifacts.delete_managed_file(c))
                flash("ok", "Files deleted", f"{n} file(s) removed from the managed artifacts folder.")
                st.rerun()
        hint("Only files inside the managed artifacts folder can be deleted here. Files you registered by path are never touched.")


def _database(ctx) -> None:
    repo = ctx.repo
    with card("db-status"):
        card_title("Database status", "database", "SQLite · local")
        counts = {}
        with repo._conn() as c:  # read-only counts
            for t in ("models", "quantizations", "experiments", "experiment_variants", "settings"):
                counts[t] = c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        from database.repository import LATEST_VERSION
        kv([("File", str(repo.db_path)), ("Size", fmt_bytes(repo.db_path.stat().st_size if repo.db_path.exists() else 0)),
            ("Schema version", f"{repo.schema_version()} (latest {LATEST_VERSION})"), ("Integrity check", repo.integrity_check()),
            ("Rows", ", ".join(f"{k}: {v}" for k, v in counts.items()))])
        hint("Schema changes are applied by ordered migrations; a backup copy (<db>.bak-vN) is written before any migration touches an existing database.")
        if st.button("Prepare a database backup", key="db_backup", icon=":material/backup:"):
            tmp = Path(tempfile.mkdtemp(prefix="eq_bk_")) / "edgequant_backup.db"
            src = sqlite3.connect(str(repo.db_path))
            dst = sqlite3.connect(str(tmp))
            src.backup(dst)
            dst.close(); src.close()
            st.session_state["db_bk"] = tmp.read_bytes()
        if st.session_state.get("db_bk"):
            st.download_button("Download backup", st.session_state["db_bk"], file_name="edgequant_backup.db", mime="application/octet-stream",
                               key="db_bk_dl", icon=":material/download:")


def _diagnostics(ctx) -> None:
    hw = hardware()
    with card("dg-ver"):
        card_title("Runtime & dependency versions", "deployed_code", f"EdgeQuant Studio v{APP_VERSION}")
        vers = installed_versions()
        rows = [[k, v or ("not installed", "dim")] for k, v in vers.items()]
        html_table(["Package", "Version"], rows)
        hint(f"Python {hw.get('python')} · {hw.get('os')} {hw.get('os_release')} · ONNX Runtime providers: {', '.join(hw.get('providers') or [])}")
    with card("dg-probe"):
        card_title("Execution providers", "memory")
        model = active_model()
        if not model:
            hint("Register a model to probe which providers can actually create a session.")
        elif st.button("Probe providers with the active model", key="dg_probe", icon=":material/search:"):
            r = run_task("provider_probe", {"probe_model_path": model["file_path"]}, timeout_s=120)
            if r.ok:
                html_table(["Provider", "Usable", "Detail"], [[p["provider"], Raw(pill("yes", "ok") if p["usable"] else pill("no", "err")), p["detail"]] for p in r.data["providers"]])
            else:
                notice("err", "Probe failed", r.error or "")
    with card("dg-run"):
        card_title("Environment check", "health_and_safety")
        if st.button("Run diagnostics", type="primary", key="dg_run", icon=":material/play_arrow:"):
            with st.spinner("Checking environment…"):
                st.session_state["diag"] = run_diagnostics(ctx.settings, ctx.repo)
        diag = st.session_state.get("diag")
        if diag:
            tag = {"pass": "pass", "warn": "warn", "fail": "fail", "info": "unknown"}
            md("".join(check_item(tag[c["status"]], c["item"], c["detail"] + (f"  → {c['action']}" if c["action"] else "")) for c in diag))
            nfail = sum(c["status"] == "fail" for c in diag)
            nwarn = sum(c["status"] == "warn" for c in diag)
            notice("err" if nfail else ("warn" if nwarn else "ok"), f"{nfail} failing · {nwarn} warning(s)" if (nfail or nwarn) else "All checks passed",
                   "Resolve failing items first; each line shows how.")
            st.download_button("Export diagnostics (JSON)", json.dumps(diag, indent=2).encode("utf-8"), file_name="edgequant_diagnostics.json",
                               mime="application/json", key="dg_json", icon=":material/download:")
        else:
            hint("Checks packages, providers, folders, disk space, database integrity and worker-process spawning. Environment variables and secrets are never read or shown.")
