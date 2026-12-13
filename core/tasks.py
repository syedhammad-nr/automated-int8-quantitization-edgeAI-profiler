"""Task registry executed inside worker processes (or in-process for tests).

Each task has the signature ``task(params: dict, progress: Callable[[float, str], None]) -> dict`` and must
return JSON-serialisable data. Large inputs are passed by file path, never inline.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from utils.serialization import read_json

ProgressFn = Callable[[float, str], None]


def _inspect_model(params: dict[str, Any], progress: ProgressFn) -> dict[str, Any]:
    from core.model_inspector import inspect_model
    from core.model_validator import validate_model, is_usable
    progress(0.1, "Validating model structure…")
    validation = validate_model(params["path"], int(params["max_bytes"]), try_runtime=True)
    info = None
    if validation["parsed"] and is_usable(validation):
        progress(0.6, "Inspecting graph…")
        info = inspect_model(params["path"], include_nodes=True, infer_shapes=True)
    elif validation["parsed"]:
        # Still extract what we can so the UI can explain *why* it is invalid.
        try:
            info = inspect_model(params["path"], include_nodes=False, infer_shapes=False)
        except Exception:  # noqa: BLE001
            info = None
    progress(1.0, "Done")
    return {"validation": validation, "info": info}


def _quantize(params: dict[str, Any], progress: ProgressFn) -> dict[str, Any]:
    from core.quantization_engine import QuantConfig, quantize_model
    info = read_json(Path(params["info_path"]))
    if not info:
        raise FileNotFoundError("Stored model metadata is missing; re-register the model.")
    cfg = QuantConfig.from_dict(params["config"])
    return quantize_model(params["input_path"], params["output_path"], cfg, info, progress,
                          int(params.get("max_dataset_bytes", 1 << 30)))


def _benchmark_round(params: dict[str, Any], progress: ProgressFn) -> dict[str, Any]:
    from core.benchmark_engine import benchmark_round
    return benchmark_round(params, progress)


def _evaluate_accuracy(params: dict[str, Any], progress: ProgressFn) -> dict[str, Any]:
    from core.accuracy_evaluator import evaluate_model
    return evaluate_model(params, progress)


def _profile_runtime(params: dict[str, Any], progress: ProgressFn) -> dict[str, Any]:
    from core.benchmark_engine import build_input_pool
    from core.inference_engine import create_session, session_io
    from core.layer_profiler import profile_runtime
    sess = create_session(params["model_path"], threads=int(params.get("threads", 1)))
    io = session_io(sess)
    del sess
    pool, meta = build_input_pool(io, params.get("input_source", {"kind": "synthetic"}), int(params.get("batch_size", 1)),
                                  int(params.get("max_dataset_bytes", 1 << 30)))
    progress(0.3, "Profiling operator kernels…")
    res = profile_runtime(params["model_path"], pool[0], provider=params.get("provider", "CPUExecutionProvider"),
                          threads=int(params.get("threads", 1)), runs=int(params.get("runs", 50)),
                          graph_opt=params.get("graph_opt", "all"))
    res["input_meta"] = meta
    return res


def _optimized_graph(params: dict[str, Any], progress: ProgressFn) -> dict[str, Any]:
    from core.layer_profiler import optimized_graph_summary
    return optimized_graph_summary(params["model_path"], graph_opt=params.get("graph_opt", "all"),
                                   threads=int(params.get("threads", 1)))


NETWORK_PROVIDERS = {"AzureExecutionProvider"}


def _provider_probe(params: dict[str, Any], progress: ProgressFn) -> dict[str, Any]:
    from core.inference_engine import available_providers, provider_usable
    import onnxruntime as ort
    out = []
    for p in available_providers():
        if p in NETWORK_PROVIDERS:
            out.append({"provider": p, "usable": False, "detail": "Network-based provider (calls a remote service): excluded by the offline-first policy."})
            continue
        ok, msg = provider_usable(p, params["probe_model_path"]) if params.get("probe_model_path") else (None, "no probe model")
        out.append({"provider": p, "usable": ok, "detail": msg})
    return {"providers": out, "onnxruntime": ort.__version__, "device": getattr(ort, "get_device", lambda: "unknown")()}


def _make_samples(params: dict[str, Any], progress: ProgressFn) -> dict[str, Any]:
    from core.sample_models import ensure_sample_assets
    return ensure_sample_assets(Path(params["samples_dir"]), Path(params["calibration_dir"]),
                                force=bool(params.get("force", False)), progress=progress,
                                width=int(params.get("width", 4)), epochs=int(params.get("epochs", 8)))


def _ping(params: dict[str, Any], progress: ProgressFn) -> dict[str, Any]:
    import platform
    import sys
    return {"python": platform.python_version(), "executable": sys.executable}


def _validate_dataset(params: dict[str, Any], progress: ProgressFn) -> dict[str, Any]:
    """Open a dataset and check it against a model's inputs (runs isolated: datasets are untrusted)."""
    from core.calibration import validate_calibration
    from core.datasets import PreprocessConfig, open_dataset
    ds = open_dataset(params["dataset_path"], int(params["max_bytes"]))
    out: dict[str, Any] = {"dataset": ds.info.to_dict()}
    inputs = params.get("inputs")
    if inputs:
        pp = PreprocessConfig.from_dict(params["preprocess"]) if params.get("preprocess") else (
            PreprocessConfig.from_model_input(inputs[0]) if len(inputs) == 1 else None)
        out["preprocess"] = pp.to_dict() if pp else None
        out["check"] = validate_calibration(ds, inputs, pp, int(params.get("n_samples", 100)), int(params.get("batch_size", 1)))
        if params.get("require_labels") and not ds.info.labeled:
            out["check"]["errors"].append("The dataset has no labels, so it cannot be used for accuracy evaluation.")
            out["check"]["ok"] = False
    return out


def _convert_pytorch(params: dict[str, Any], progress: ProgressFn) -> dict[str, Any]:
    from core.model_converter import convert_torchvision_model
    return convert_torchvision_model(params, progress)


TASKS: dict[str, Callable[[dict[str, Any], ProgressFn], dict[str, Any]]] = {
    "inspect_model": _inspect_model,
    "quantize": _quantize,
    "benchmark_round": _benchmark_round,
    "evaluate_accuracy": _evaluate_accuracy,
    "profile_runtime": _profile_runtime,
    "optimized_graph": _optimized_graph,
    "provider_probe": _provider_probe,
    "make_samples": _make_samples,
    "ping": _ping,
    "validate_dataset": _validate_dataset,
    "convert_pytorch": _convert_pytorch,
}
