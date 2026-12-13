"""Environment diagnostics: finds missing packages, unusable providers, unwritable folders, low disk space and more.

Every check returns ``{"status": pass|warn|fail|info, "item", "detail", "action"}``; ``action`` says how to fix it.
No network access is performed.
"""
from __future__ import annotations

import importlib
import importlib.metadata as md
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from config.settings import PROJECT_ROOT, AppSettings

REQUIRED = {"streamlit": "1.40", "onnx": "1.16", "onnxruntime": "1.18", "numpy": "1.26", "pandas": "2.0", "plotly": "5.20",
            "psutil": "5.9", "PIL": "10.0", "reportlab": "4.0"}
DIST_NAME = {"PIL": "pillow"}
OPTIONAL = {"torch": "PyTorch (model conversion only)", "torchvision": "torchvision (model conversion only)", "pytest": "pytest (running the test-suite)"}


def _ver(t: tuple[int, ...] | str) -> tuple[int, ...]:
    if isinstance(t, tuple):
        return t
    out = []
    for part in str(t).split("."):
        digits = "".join(c for c in part if c.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def _check(status: str, item: str, detail: str, action: str = "") -> dict[str, str]:
    return {"status": status, "item": item, "detail": detail, "action": action}


def installed_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for mod in [*REQUIRED, *OPTIONAL]:
        try:
            out[DIST_NAME.get(mod, mod)] = md.version(DIST_NAME.get(mod, mod))
        except md.PackageNotFoundError:
            out[DIST_NAME.get(mod, mod)] = None
    return out


def run_diagnostics(settings: AppSettings, repo: Any | None = None) -> list[dict[str, str]]:
    checks: list[dict[str, str]] = []
    v = sys.version_info
    checks.append(_check("pass" if v >= (3, 11) else "warn", "Python version", f"{v.major}.{v.minor}.{v.micro}",
                         "" if v >= (3, 11) else "Python 3.11+ is recommended."))

    for mod, minimum in REQUIRED.items():
        dist = DIST_NAME.get(mod, mod)
        try:
            ver = md.version(dist)
            importlib.import_module(mod)
            ok = _ver(ver) >= _ver(minimum)
            checks.append(_check("pass" if ok else "warn", f"Package {dist}", f"installed {ver} (minimum tested {minimum})",
                                 "" if ok else f"pip install -U {dist}"))
        except md.PackageNotFoundError:
            checks.append(_check("fail", f"Package {dist}", "not installed", f"pip install {dist}  (or: pip install -r requirements.txt)"))
        except Exception as exc:  # noqa: BLE001
            checks.append(_check("fail", f"Package {dist}", f"installed but cannot be imported: {type(exc).__name__}: {exc}",
                                 f"pip install --force-reinstall {dist}"))
    for mod, why in OPTIONAL.items():
        try:
            checks.append(_check("info", f"Optional {mod}", f"installed {md.version(mod)} - {why}"))
        except md.PackageNotFoundError:
            checks.append(_check("info", f"Optional {mod}", f"not installed - {why}",
                                 "Only needed for that feature; the rest of the app works without it."))

    # providers
    try:
        import onnxruntime as ort
        provs = ort.get_available_providers()
        has_cpu = "CPUExecutionProvider" in provs
        checks.append(_check("pass" if has_cpu else "fail", "CPU execution provider", ", ".join(provs),
                             "" if has_cpu else "Reinstall onnxruntime; the CPU provider is required."))
        extra = [p for p in provs if p != "CPUExecutionProvider"]
        if extra:
            checks.append(_check("info", "Accelerator providers", ", ".join(extra) + " are installed; they are offered only if a session can be created with them."))
        else:
            checks.append(_check("info", "Accelerator providers", "none installed (CPU only)", "A GPU build of onnxruntime is optional and not required."))
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("fail", "ONNX Runtime", f"{type(exc).__name__}: {exc}", "pip install onnxruntime"))

    # folders
    for label, d in [("data", settings.data_dir), ("artifacts", settings.artifacts_dir), ("reports", settings.reports_dir), ("logs", settings.logs_dir)]:
        try:
            d.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=d, delete=True):
                pass
            checks.append(_check("pass", f"Folder: {label}", f"writable - {d}"))
        except OSError as exc:
            checks.append(_check("fail", f"Folder: {label}", f"not writable: {exc}", "Choose another folder in Settings or fix permissions."))
    try:
        free = shutil.disk_usage(settings.artifacts_dir).free
        st = "pass" if free > 2 * 1024 ** 3 else ("warn" if free > 300 * 1024 ** 2 else "fail")
        checks.append(_check(st, "Free disk space", f"{free / 1024 ** 3:.1f} GB free on the artifacts drive",
                             "" if st == "pass" else "Free some space; quantization needs several times the model size."))
    except OSError:
        pass

    if repo is not None:
        try:
            ok = repo.integrity_check() == "ok"
            checks.append(_check("pass" if ok else "fail", "Database integrity", f"schema v{repo.schema_version()} · PRAGMA integrity_check = {repo.integrity_check()}",
                                 "" if ok else "Restore from a backup; the database file may be damaged."))
        except Exception as exc:  # noqa: BLE001
            checks.append(_check("fail", "Database", f"{type(exc).__name__}: {exc}", "Check the data folder permissions."))

    # worker
    try:
        from core.isolation import run_task
        r = run_task("ping", {}, timeout_s=60, isolate=True)
        checks.append(_check("pass" if r.ok else "fail", "Isolated worker process",
                             f"spawned OK in {r.duration_s:.2f}s ({(r.data or {}).get('python')})" if r.ok else f"failed: {r.error}",
                             "" if r.ok else "Model operations run in a subprocess; check antivirus/permissions or set EDGEQUANT_ISOLATE_WORKERS=0."))
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("fail", "Isolated worker process", f"{type(exc).__name__}: {exc}"))

    fonts = list((PROJECT_ROOT / "static" / "fonts").glob("*.woff2"))
    checks.append(_check("pass" if len(fonts) >= 8 else "warn", "Bundled UI fonts", f"{len(fonts)} font files in static/fonts (offline use)",
                         "" if len(fonts) >= 8 else "Fonts missing: the UI falls back to system fonts."))
    try:
        import streamlit as st
        serving = bool(st.config.get_option("server.enableStaticServing"))
        checks.append(_check("pass" if serving else "warn", "Static file serving", f"server.enableStaticServing = {serving}",
                             "" if serving else "Enable it in .streamlit/config.toml so bundled fonts load."))
    except Exception:  # noqa: BLE001
        pass
    checks.append(_check("info", "Network", "No network checks are performed; the app makes no outbound requests unless you start a download or a model conversion with pretrained weights."))
    return checks
