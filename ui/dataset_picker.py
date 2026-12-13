"""Reusable dataset selector (calibration or labelled evaluation) with worker-side validation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from core.datasets import PreprocessConfig
from core.isolation import run_task
from ui.components import esc, hint, md, notice, pill
from ui.state import get_ctx
from utils.validation import ValidationError, safe_filename, sha256_bytes, validate_local_dir, validate_local_file


def _sample_paths(ctx) -> dict[str, str]:
    p = ctx.library.sample_dataset_paths()
    return {k: v for k, v in p.items() if Path(v).is_file()}


def dataset_picker(key: str, purpose: str, model_inputs: list[dict[str, Any]], *, n_samples: int, batch_size: int,
                   require_labels: bool = False, allow_none: bool = False) -> dict[str, Any] | None:
    """Render the picker. Returns ``{"path","info","preprocess","check"}`` for a valid dataset, else ``None``.

    ``purpose`` is "calibration" or "evaluation" and only changes the wording / sample choice.
    """
    ctx = get_ctx()
    samples = _sample_paths(ctx)
    sample_key = "calibration" if purpose == "calibration" else "eval"
    options = []
    if allow_none:
        options.append("none")
    if sample_key in samples:
        options.append("sample")
    options += ["path", "upload"]
    labels = {"none": "None", "sample": "Sample set (synthetic)", "path": "Local .npz or image folder", "upload": "Upload .npz"}
    src = st.radio(f"{purpose.capitalize()} data source", options, format_func=lambda o: labels[o], horizontal=True, key=f"{key}_src")
    if src == "none":
        return None
    path: str | None = None
    if src == "sample":
        path = samples[sample_key]
        notice("sample", "Synthetic sample dataset",
               "Procedurally generated shapes with exact labels. Use it to try the workflow; use your own data for real conclusions.")
    elif src == "path":
        raw = st.text_input("Path to an .npz file or an image folder", key=f"{key}_path", placeholder=r"C:\data\calibration.npz  or  C:\data\images")
        if raw.strip():
            try:
                p = Path(raw.strip().strip('"'))
                if p.is_dir():
                    path = str(validate_local_dir(raw))
                else:
                    path = str(validate_local_file(raw, (".npz",), ctx.settings.max_dataset_bytes, "Dataset file"))
            except ValidationError as exc:
                notice("err", "Dataset path rejected", str(exc))
        hint("Formats: .npz with 'images' (+ 'labels'), .npz with one array per model input, or folder/<class>/*.png|jpg.")
    else:
        up = st.file_uploader("Dataset (.npz)", type=["npz"], key=f"{key}_upload", label_visibility="collapsed")
        if up is not None:
            data = up.getvalue()
            try:
                if len(data) > ctx.settings.max_dataset_bytes:
                    raise ValidationError(f"Dataset is larger than the {ctx.settings.max_dataset_mb} MB limit.")
                dest = ctx.settings.calibration_dir / "uploads" / f"{sha256_bytes(data)[:10]}_{safe_filename(up.name, 'dataset.npz')}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    dest.write_bytes(data)
                path = str(dest)
            except ValidationError as exc:
                notice("err", "Upload rejected", str(exc))
    if not path:
        return None

    # ---- preprocessing (image models only) ----------------------------------------------------
    pp: PreprocessConfig | None = PreprocessConfig.from_model_input(model_inputs[0]) if len(model_inputs) == 1 else None
    pp_dict = pp.to_dict() if pp else None
    if pp:
        with st.expander("Preprocessing", expanded=False):
            c1, c2, c3 = st.columns(3)
            auto = c1.checkbox("Auto scale (uint8→/255)", value=True, key=f"{key}_autoscale",
                               help="uint8 images are divided by 255; float arrays are used as they are.")
            scale = None if auto else c1.number_input("Scale factor", value=1.0 / 255.0, format="%.6f", key=f"{key}_scale")
            mean_txt = c2.text_input("Mean per channel", ", ".join(str(m) for m in pp.mean), key=f"{key}_mean")
            std_txt = c3.text_input("Std per channel", ", ".join(str(s) for s in pp.std), key=f"{key}_std")
            try:
                pp = PreprocessConfig(pp.height, pp.width, pp.channels, scale,
                                      tuple(float(x) for x in mean_txt.split(",")), tuple(float(x) for x in std_txt.split(",")))
                pp.validate()
                pp_dict = pp.to_dict()
            except (ValueError, ValidationError) as exc:
                notice("err", "Invalid preprocessing", str(exc))
                return None
            hint(f"Model input is {pp.channels}×{pp.height}×{pp.width}; samples are converted to channels-first float32: (x·scale − mean) / std. "
                 "Mismatched sizes are resized (uint8 only).")

    # ---- validate in a worker (cached per configuration) ------------------------------------------
    sig = json.dumps([path, pp_dict, n_samples, batch_size, require_labels, [i["name"] for i in model_inputs]], sort_keys=True)
    cache = st.session_state.setdefault("_dataset_checks", {})
    if sig not in cache:
        with st.spinner("Validating dataset in an isolated worker…"):
            res = run_task("validate_dataset", {
                "dataset_path": path, "max_bytes": ctx.settings.max_dataset_bytes, "inputs": model_inputs, "preprocess": pp_dict,
                "n_samples": n_samples, "batch_size": batch_size, "require_labels": require_labels}, timeout_s=300)
        cache[sig] = ({"ok": False, "error": res.error} if not res.ok else {"ok": True, "data": res.data})
        if len(cache) > 20:
            cache.pop(next(iter(cache)))
    got = cache[sig]
    if not got["ok"]:
        notice("err", "Dataset could not be read", got["error"] or "")
        return None
    data = got["data"]
    info, check = data["dataset"], data.get("check", {"ok": True, "errors": [], "warnings": []})
    chips = " ".join([pill(info["kind"], "cyan"), pill(f"{info['n_samples']} samples", "neutral"),
                      pill("labelled" if info["labeled"] else "unlabelled", "ok" if info["labeled"] else "warn"),
                      pill("synthetic", "sample") if info["synthetic"] else "", pill(f"id {info['identifier'][:10]}", "neutral")])
    md(f'<div class="eq-chips">{chips}</div>')
    for e in check.get("errors", []):
        notice("err", "Dataset not compatible", e)
    for w in check.get("warnings", []):
        notice("warn", "Dataset note", w)
    for n in info.get("notes", []):
        hint(n)
    if check.get("first_batch_shapes"):
        hint("First batch tensor shapes: " + ", ".join(f"{k} {v}" for k, v in check["first_batch_shapes"].items()))
    if not check.get("ok", True):
        return None
    return {"path": path, "info": info, "preprocess": pp_dict, "check": check}
