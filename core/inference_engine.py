"""ONNX Runtime session creation and input handling shared by every measurement.

All variants of a model must be run through exactly the same code path so FP32 and INT8 are
compared under identical conditions.
"""
from __future__ import annotations

from typing import Any

import numpy as np

CPU = "CPUExecutionProvider"
GRAPH_OPT_LEVELS = ("disabled", "basic", "extended", "all")

_ORT_TO_NP = {
    "tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(double)": np.float64,
    "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8, "tensor(bool)": np.bool_,
}
_ONNX_TO_NP = {
    "FLOAT": np.float32, "FLOAT16": np.float16, "DOUBLE": np.float64, "INT64": np.int64,
    "INT32": np.int32, "INT8": np.int8, "UINT8": np.uint8, "BOOL": np.bool_,
}


class InferenceError(RuntimeError):
    """Raised for failures that should be surfaced to the user with a clear message."""


def available_providers() -> list[str]:
    import onnxruntime as ort
    return list(ort.get_available_providers())


def np_dtype_from_onnx(name: str | None):
    if name not in _ONNX_TO_NP:
        raise InferenceError(f"Unsupported input dtype '{name}'.")
    return _ONNX_TO_NP[name]


def create_session(model_path: str, provider: str = CPU, threads: int = 1, graph_opt: str = "all",
                   profiling: bool = False, optimized_model_path: str | None = None,
                   profile_prefix: str | None = None):
    """Create an ORT session with explicit, reproducible options.

    Raises ``InferenceError`` if the requested non-CPU provider silently fell back to CPU,
    because a benchmark labelled with a provider that did not actually run would be misleading.
    """
    import onnxruntime as ort
    if graph_opt not in GRAPH_OPT_LEVELS:
        raise InferenceError(f"Unknown graph optimisation level '{graph_opt}'.")
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = int(threads)
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = {
        "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }[graph_opt]
    if profiling:
        so.enable_profiling = True
        if profile_prefix:
            so.profile_file_prefix = profile_prefix
    if optimized_model_path:
        so.optimized_model_filepath = optimized_model_path
    providers = [provider] if provider == CPU else [provider, CPU]
    available = ort.get_available_providers()
    if provider not in available:
        raise InferenceError(f"Execution provider '{provider}' is not available in this ONNX Runtime build "
                             f"(available: {', '.join(available)}).")
    try:
        sess = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
    except Exception as exc:  # noqa: BLE001
        raise InferenceError(f"Could not create an inference session for '{model_path}': {exc}") from exc
    if sess.get_providers()[0] != provider:
        raise InferenceError(f"Requested provider '{provider}' but ONNX Runtime selected "
                             f"'{sess.get_providers()[0]}'.")
    return sess


_ORT_TYPE_TO_ONNX = {
    "tensor(float)": "FLOAT", "tensor(float16)": "FLOAT16", "tensor(double)": "DOUBLE",
    "tensor(int64)": "INT64", "tensor(int32)": "INT32", "tensor(int8)": "INT8",
    "tensor(uint8)": "UINT8", "tensor(bool)": "BOOL",
}


def session_io(sess) -> dict[str, list[dict[str, Any]]]:
    def conv(x):
        return {
            "name": x.name, "type": x.type, "dtype": _ORT_TYPE_TO_ONNX.get(x.type),
            "shape": [d if isinstance(d, (int, str)) else None for d in (x.shape or [])],
        }
    return {"inputs": [conv(i) for i in sess.get_inputs()], "outputs": [conv(o) for o in sess.get_outputs()]}


def resolve_input_shapes(inputs: list[dict[str, Any]], batch_size: int,
                         overrides: dict[str, list[int]] | None = None) -> tuple[dict[str, tuple[int, ...]], list[str]]:
    """Fix every dynamic dimension. The leading dynamic dim becomes the batch size; any other
    dynamic dim must be supplied via ``overrides`` or defaults to 1 (reported as a warning)."""
    overrides = overrides or {}
    shapes: dict[str, tuple[int, ...]] = {}
    warnings: list[str] = []
    for inp in inputs:
        shape = inp.get("shape")
        if shape is None:
            if inp["name"] in overrides:
                shapes[inp["name"]] = tuple(int(v) for v in overrides[inp["name"]])
                continue
            raise InferenceError(f"Input '{inp['name']}' has no declared shape; provide one explicitly.")
        resolved: list[int] = []
        for i, d in enumerate(shape):
            if isinstance(d, int) and d > 0:
                resolved.append(d)
            elif inp["name"] in overrides and i < len(overrides[inp["name"]]):
                resolved.append(int(overrides[inp["name"]][i]))
            elif i == 0:
                resolved.append(int(batch_size))
            else:
                resolved.append(1)
                warnings.append(f"Input '{inp['name']}' dim {i} is dynamic ({d!r}); using 1. Override it for realistic timing.")
        if shape and isinstance(shape[0], int) and shape[0] > 0 and shape[0] != batch_size:
            warnings.append(f"Input '{inp['name']}' has a fixed batch dimension of {shape[0]}; "
                            f"requested batch size {batch_size} cannot be applied.")
        shapes[inp["name"]] = tuple(resolved)
    return shapes, warnings


def make_synthetic_feed(inputs: list[dict[str, Any]], shapes: dict[str, tuple[int, ...]], seed: int) -> dict[str, np.ndarray]:
    """Deterministic synthetic input: uniform [0,1) for floats, ones for integers/bool.

    Valid for LATENCY measurement only. It carries no labels, so it can never support accuracy.
    """
    rng = np.random.default_rng(seed)
    feed: dict[str, np.ndarray] = {}
    for inp in inputs:
        dt = np_dtype_from_onnx(inp.get("dtype")) if inp.get("dtype") else _ORT_TO_NP.get(inp.get("type", ""), np.float32)
        shape = shapes[inp["name"]]
        if np.issubdtype(dt, np.floating):
            feed[inp["name"]] = rng.random(shape, dtype=np.float32).astype(dt)
        else:
            feed[inp["name"]] = np.ones(shape, dtype=dt)
    return feed


def check_feed(inputs: list[dict[str, Any]], feed: dict[str, np.ndarray]) -> list[str]:
    """Return human-readable problems between a feed dict and the model's declared inputs."""
    problems: list[str] = []
    declared = {i["name"]: i for i in inputs}
    for name in declared:
        if name not in feed:
            problems.append(f"Missing input '{name}'.")
    for name, arr in feed.items():
        if name not in declared:
            problems.append(f"Unexpected input '{name}' (model inputs: {', '.join(declared)}).")
            continue
        spec = declared[name]
        want = spec.get("dtype")
        if want in _ONNX_TO_NP and arr.dtype != _ONNX_TO_NP[want]:
            problems.append(f"Input '{name}' dtype is {arr.dtype}, model expects {want.lower()}.")
        shape = spec.get("shape")
        if shape is not None:
            if len(shape) != arr.ndim:
                problems.append(f"Input '{name}' has rank {arr.ndim}, model expects rank {len(shape)}.")
            else:
                for i, (d, a) in enumerate(zip(shape, arr.shape)):
                    if isinstance(d, int) and d > 0 and d != a:
                        problems.append(f"Input '{name}' dim {i} is {a}, model expects {d}.")
    return problems


def check_io_compatibility(ref: dict[str, list[dict[str, Any]]], other: dict[str, list[dict[str, Any]]]) -> list[str]:
    """Quantised variants must expose the same inputs/outputs as the baseline to be comparable."""
    problems: list[str] = []
    for kind in ("inputs", "outputs"):
        a, b = ref[kind], other[kind]
        if [x["name"] for x in a] != [x["name"] for x in b]:
            problems.append(f"{kind[:-1].capitalize()} names differ: {[x['name'] for x in a]} vs {[x['name'] for x in b]}.")
            continue
        for x, y in zip(a, b):
            if x["type"] != y["type"]:
                problems.append(f"{kind[:-1].capitalize()} '{x['name']}' type differs: {x['type']} vs {y['type']}.")
            if x["shape"] != y["shape"]:
                problems.append(f"{kind[:-1].capitalize()} '{x['name']}' shape differs: {x['shape']} vs {y['shape']}.")
    return problems


def run_session(sess, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
    return sess.run(None, feed)


def provider_usable(provider: str, probe_model_path: str) -> tuple[bool, str]:
    """Check that a provider can actually create a session for a tiny model."""
    try:
        create_session(probe_model_path, provider=provider, threads=1)
        return True, "ok"
    except InferenceError as exc:
        return False, str(exc)
