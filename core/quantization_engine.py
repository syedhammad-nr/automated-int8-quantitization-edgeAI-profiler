"""Real INT8 post-training quantisation through the ONNX Runtime quantisation API.

Nothing here simulates quantisation: ``quantize_dynamic`` / ``quantize_static`` from
``onnxruntime.quantization`` write a new ONNX file, which is then validated, executed and
compared with the baseline before the run is reported as successful.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np

from core.calibration import CALIBRATION_METHODS, make_calibration_reader, validate_calibration
from core.datasets import PreprocessConfig, open_dataset
from core.inference_engine import (check_feed, check_io_compatibility, create_session, make_synthetic_feed,
                                   resolve_input_shapes, session_io)
from core.layer_profiler import analyze_quantization, optimized_graph_summary
from core.logging_config import get_logger
from utils.metrics import output_deviation, size_reduction_pct
from utils.validation import ValidationError

log = get_logger("quantization")
ProgressFn = Callable[[float, str], None]

WEIGHT_TYPES = ("QInt8", "QUInt8")
ACTIVATION_TYPES = ("QInt8", "QUInt8")
QUANT_FORMATS = ("QDQ", "QOperator")


class QuantizationError(RuntimeError):
    """Raised when quantisation itself fails; the message is the real underlying error."""


@dataclass
class QuantConfig:
    method: str = "static"                     # "dynamic" | "static"
    weight_type: str = "QInt8"
    activation_type: str = "QUInt8"            # static only
    per_channel: bool = False
    reduce_range: bool = False
    quant_format: str = "QDQ"                  # static only
    calibration_method: str = "MinMax"         # static only
    percentile: float = 99.999                 # Percentile method only
    op_types_to_quantize: list[str] | None = None
    nodes_to_exclude: list[str] = field(default_factory=list)
    preprocess: bool = True                    # run ORT shape-inference pre-processing first (static)
    activation_symmetric: bool = False         # static only
    weight_symmetric: bool | None = None       # static only (None = ORT default)
    # calibration (static)
    calibration_dataset: str | None = None
    calibration_samples: int = 100
    calibration_batch_size: int = 1
    calibration_seed: int = 0
    calibration_preprocess: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "QuantConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})

    def label(self) -> str:
        if self.method == "dynamic":
            return f"Dynamic INT8 ({self.weight_type}{', per-channel' if self.per_channel else ''})"
        return (f"Static {self.calibration_method} {self.quant_format} "
                f"(A:{self.activation_type}/W:{self.weight_type}{', per-channel' if self.per_channel else ''})")


# ------------------------------------------------------------------ capabilities ----

@lru_cache(maxsize=1)
def _registries() -> dict[str, list[str]]:
    from onnxruntime.quantization.registry import IntegerOpsRegistry, QDQRegistry, QLinearOpsRegistry
    return {
        "dynamic": sorted(IntegerOpsRegistry),
        "QOperator": sorted(QLinearOpsRegistry),
        "QDQ": sorted(QDQRegistry),
    }


def supported_op_types(method: str, quant_format: str = "QDQ") -> list[str]:
    """Operator types ONNX Runtime's quantiser can process for the given method / format."""
    reg = _registries()
    if method == "dynamic":
        # ORT rewrites a constant-weight Gemm as MatMul+Add before quantising, so Gemm is effectively supported.
        return sorted(set(reg["dynamic"]) | {"Gemm"})
    return reg.get(quant_format, [])


def _ort_op_types(method: str, ops: list[str] | None) -> list[str] | None:
    """Translate the user's operator selection into ORT's vocabulary (dynamic: Gemm -> MatMul)."""
    if not ops:
        return None
    if method == "dynamic":
        return sorted({"MatMul" if o == "Gemm" else o for o in ops})
    return list(ops)


def default_op_types(method: str, quant_format: str = "QDQ") -> list[str] | None:
    """``None`` means 'let ORT use its full registry' (the recommended default)."""
    return None


def runtime_versions() -> dict[str, str]:
    import onnx
    import onnxruntime
    return {"onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__, "numpy": np.__version__}


# ------------------------------------------------------------------- validation ----

def validate_config(cfg: QuantConfig, info: dict[str, Any]) -> dict[str, list[str]]:
    """Check a configuration against the selected model. Returns {'errors','warnings','notes'}."""
    errors: list[str] = []
    warnings: list[str] = []
    notes: list[str] = []

    if cfg.method not in ("dynamic", "static"):
        errors.append(f"Unknown quantisation method '{cfg.method}'.")
        return {"errors": errors, "warnings": warnings, "notes": notes}
    if cfg.weight_type not in WEIGHT_TYPES:
        errors.append(f"Weight type must be one of {WEIGHT_TYPES}.")
    if cfg.method == "static":
        if cfg.activation_type not in ACTIVATION_TYPES:
            errors.append(f"Activation type must be one of {ACTIVATION_TYPES}.")
        if cfg.quant_format not in QUANT_FORMATS:
            errors.append(f"Quantisation format must be one of {QUANT_FORMATS}.")
        if cfg.calibration_method not in CALIBRATION_METHODS:
            errors.append(f"Calibration method must be one of {CALIBRATION_METHODS}.")
        if cfg.calibration_method == "Percentile" and not (50.0 < cfg.percentile <= 100.0):
            errors.append("Percentile must be in (50, 100].")
        if not cfg.calibration_dataset:
            errors.append("Static quantisation requires a calibration dataset. Provide one (or use dynamic quantisation).")
        if cfg.calibration_samples < 1:
            errors.append("Calibration sample count must be at least 1.")
        if cfg.calibration_batch_size < 1:
            errors.append("Calibration batch size must be at least 1.")

    if info.get("already_quantized"):
        errors.append("The selected model already contains quantisation operators; quantise an FP32 baseline instead.")
    if info.get("has_control_flow"):
        warnings.append("Control-flow subgraphs (If/Loop/Scan) are not quantised by ONNX Runtime's standard path.")
    if not info.get("all_float_weights", True):
        warnings.append("Some weights are not floating point; they will be ignored by the quantiser.")

    fmt = cfg.quant_format if cfg.method == "static" else "QDQ"
    supported = set(supported_op_types(cfg.method, fmt))
    present = set(info.get("op_histogram", {}))
    if cfg.op_types_to_quantize:
        unknown = [o for o in cfg.op_types_to_quantize if o not in supported]
        if unknown:
            errors.append(f"Operator type(s) {unknown} cannot be quantised with {cfg.method}"
                          f"{'/' + fmt if cfg.method == 'static' else ''}. Supported: {sorted(supported)}.")
        absent = [o for o in cfg.op_types_to_quantize if o in supported and o not in present]
        if absent:
            warnings.append(f"Operator type(s) {absent} do not occur in this model.")
        chosen = set(cfg.op_types_to_quantize)
        if cfg.method == "dynamic" and chosen & {"MatMul", "Gemm"}:
            chosen |= {"MatMul", "Gemm"}
        if not (chosen & present):
            errors.append("None of the selected operator types occur in the model; nothing would be quantised.")
    elif not (supported & present):
        errors.append("The model contains no operators that this quantisation method can process.")

    names = {n["name"] for n in info.get("nodes", []) if not n.get("synthetic_name")}
    bad = [n for n in cfg.nodes_to_exclude if n not in names]
    if bad:
        errors.append(f"Excluded node name(s) not found in the model: {bad[:5]}{'…' if len(bad) > 5 else ''}.")

    opset = info.get("opset")
    if cfg.per_channel and opset is not None and opset < 13:
        warnings.append(f"Per-channel quantisation needs opset >= 13 for QDQ; the model uses opset {opset}.")
    if cfg.method == "dynamic":
        if "Conv" in (cfg.op_types_to_quantize or present & supported):
            warnings.append("Dynamic quantisation of Conv produces ConvInteger, which is often SLOWER than FP32 on CPUs "
                            "because activations are quantised at run time. Verify with a benchmark; static QDQ is usually better for CNNs.")
        if "Gemm" in present:
            notes.append("Gemm is quantised in dynamic mode through ORT's rewrite to MatMul+Add; selecting Gemm or MatMul enables both.")
        notes.append("Dynamic quantisation stores INT8 weights but computes activation scale/zero-point during every inference, "
                     "which adds run-time overhead (DynamicQuantizeLinear).")
    else:
        if cfg.quant_format == "QOperator" and cfg.activation_type == "QInt8":
            warnings.append("QOperator with INT8 (signed) activations can run much slower on x86 CPUs than UINT8 activations; "
                            "prefer UINT8 activations/INT8 weights, or QDQ.")
        if cfg.activation_type == "QUInt8" and cfg.weight_type == "QInt8" and not cfg.reduce_range:
            notes.append("U8S8 on x86 CPUs without VNNI can saturate in the VPMADDUBSW instruction. If accuracy drops, "
                         "enable 'reduce range'.")
        notes.append("Static quantisation fixes activation ranges from calibration data, so quality depends on how well the "
                     "calibration set represents deployment data.")
    return {"errors": errors, "warnings": warnings, "notes": notes}


def check_resources(model_size_bytes: int, work_dir: Path) -> list[str]:
    """Return warnings about disk / RAM headroom before an expensive operation."""
    out: list[str] = []
    try:
        free = shutil.disk_usage(work_dir).free
        if free < 4 * model_size_bytes + 50 * 1024 * 1024:
            out.append(f"Low disk space: {free / 1024 / 1024:.0f} MB free; quantisation needs several times the model size.")
    except OSError:
        pass
    try:
        import psutil
        avail = psutil.virtual_memory().available
        if model_size_bytes * 6 > avail:
            out.append(f"Available RAM ({avail / 1024 / 1024:.0f} MB) may be too small for a {model_size_bytes / 1024 / 1024:.0f} MB model.")
    except Exception:  # noqa: BLE001
        pass
    return out


# ------------------------------------------------------------------ the real work ----

def _qtype(name: str):
    from onnxruntime.quantization import QuantType
    return {"QInt8": QuantType.QInt8, "QUInt8": QuantType.QUInt8}[name]


def _artifact_validation(baseline_path: str, quant_path: str, probe_feed: dict[str, np.ndarray] | None,
                         probe_kind: str, threads: int = 1) -> dict[str, Any]:
    """Validate the generated file: checker, session creation, IO parity, inference, deviation."""
    import onnx
    res: dict[str, Any] = {"checker_passed": False, "session_created": False, "io_compatible": False,
                           "inference_ok": False, "outputs_finite": None, "probe_kind": probe_kind,
                           "deviation": None, "errors": [], "warnings": []}
    try:
        onnx.checker.check_model(str(quant_path))
        res["checker_passed"] = True
    except Exception as exc:  # noqa: BLE001
        res["errors"].append(f"onnx.checker: {exc}")
        return res
    try:
        base = create_session(baseline_path, threads=threads)
        quant = create_session(quant_path, threads=threads)
        res["session_created"] = True
    except Exception as exc:  # noqa: BLE001
        res["errors"].append(str(exc))
        return res
    bio, qio = session_io(base), session_io(quant)
    problems = check_io_compatibility(bio, qio)
    res["io_compatible"] = not problems
    res["errors"].extend(problems)
    if problems:
        return res
    feed = probe_feed
    if feed is None:
        shapes, _ = resolve_input_shapes(bio["inputs"], 1)
        feed = make_synthetic_feed(bio["inputs"], shapes, seed=0)
        res["probe_kind"] = "synthetic"
    try:
        qout = quant.run(None, feed)
        bout = base.run(None, feed)
    except Exception as exc:  # noqa: BLE001
        res["errors"].append(f"Inference on the quantised model failed: {exc}")
        return res
    res["inference_ok"] = True
    res["outputs_finite"] = bool(all(np.isfinite(o).all() for o in qout if np.issubdtype(o.dtype, np.floating)))
    if not res["outputs_finite"]:
        res["errors"].append("Quantised model produced NaN or infinite outputs.")
    dev = output_deviation(bout[0], qout[0])
    if dev is None:
        res["warnings"].append("Output deviation not computed: outputs are not directly comparable.")
    else:
        res["deviation"] = dev
        res["deviation_note"] = "Numerical deviation between FP32 and INT8 outputs on the probe batch. This is not accuracy."
    return res


def quantize_model(input_path: str, output_path: str, cfg: QuantConfig, info: dict[str, Any],
                   progress: ProgressFn | None = None, max_dataset_bytes: int = 1 << 30) -> dict[str, Any]:
    """Quantise ``input_path`` into ``output_path``; return a full result dict.

    ``info`` is the output of ``inspect_model`` for the baseline (including ``nodes`` and ``tensors``).
    """
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, quantize_dynamic, quantize_static

    def prog(frac: float, msg: str) -> None:
        if progress:
            progress(frac, msg)

    check = validate_config(cfg, info)
    if check["errors"]:
        raise ValidationError(" ".join(check["errors"]))
    warnings: list[str] = list(check["warnings"])
    warnings.extend(check_resources(int(info.get("size_bytes", 0)), Path(output_path).parent))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    t_all = time.perf_counter()
    calibration_summary: dict[str, Any] | None = None
    probe_feed: dict[str, np.ndarray] | None = None
    probe_kind = "synthetic"
    preprocess_note = None
    dataset = None
    pp: PreprocessConfig | None = None
    inputs = info["inputs"]

    tmp_dir = tempfile.mkdtemp(prefix="eq_quant_")
    try:
        src = input_path
        extra: dict[str, Any] = {}
        if cfg.method == "static":
            prog(0.03, "Opening calibration dataset…")
            dataset = open_dataset(cfg.calibration_dataset, max_dataset_bytes)
            if cfg.calibration_preprocess:
                pp = PreprocessConfig.from_dict(cfg.calibration_preprocess)
            elif len(inputs) == 1:
                pp = PreprocessConfig.from_model_input(inputs[0])
            cal_check = validate_calibration(dataset, inputs, pp, cfg.calibration_samples, cfg.calibration_batch_size)
            if not cal_check["ok"]:
                raise ValidationError("Calibration data is not compatible with the model: " + " ".join(cal_check["errors"]))
            warnings.extend(cal_check["warnings"])
            calibration_summary = {
                "dataset": dataset.info.to_dict(), "samples_requested": cfg.calibration_samples,
                "samples_used": cal_check["n_used"], "batch_size": cfg.calibration_batch_size,
                "preprocess": pp.to_dict() if pp else None, "seed": cfg.calibration_seed,
                "first_batch_shapes": cal_check["first_batch_shapes"],
            }
            if cfg.preprocess:
                prog(0.06, "Running ONNX Runtime quantisation pre-processing (shape inference)…")
                try:
                    from onnxruntime.quantization.shape_inference import quant_pre_process
                    pre = os.path.join(tmp_dir, "preprocessed.onnx")
                    quant_pre_process(input_path, pre, skip_optimization=True)
                    src = pre
                    preprocess_note = "ORT shape-inference pre-processing applied (graph optimisation skipped)."
                except Exception as exc:  # noqa: BLE001 - pre-processing is advisory
                    preprocess_note = f"Pre-processing failed and was skipped ({type(exc).__name__}: {exc})."
                    warnings.append(preprocess_note)
            if cfg.calibration_method == "Percentile":
                extra["CalibPercentile"] = float(cfg.percentile)
            if cfg.activation_symmetric:
                extra["ActivationSymmetric"] = True
            if cfg.weight_symmetric is not None:
                extra["WeightSymmetric"] = bool(cfg.weight_symmetric)
            reader = make_calibration_reader(dataset, inputs, pp, cfg.calibration_samples, cfg.calibration_batch_size,
                                             seed=cfg.calibration_seed,
                                             progress=lambda f, m: prog(0.10 + 0.55 * f, m))
            try:
                probe_feed, _ = next(iter(dataset.feeds(inputs, pp, min(8, cfg.calibration_batch_size or 1) or 1, limit=8)))
                probe_kind = "calibration-data"
            except Exception:  # noqa: BLE001
                probe_feed = None
            prog(0.10, f"Calibrating ({cfg.calibration_method}) and quantising to INT8…")
            t_q = time.perf_counter()
            try:
                quantize_static(
                    src, str(out), reader,
                    quant_format=QuantFormat.QDQ if cfg.quant_format == "QDQ" else QuantFormat.QOperator,
                    op_types_to_quantize=cfg.op_types_to_quantize or None,
                    per_channel=cfg.per_channel, reduce_range=cfg.reduce_range,
                    activation_type=_qtype(cfg.activation_type), weight_type=_qtype(cfg.weight_type),
                    nodes_to_exclude=cfg.nodes_to_exclude or None,
                    calibrate_method=getattr(CalibrationMethod, cfg.calibration_method),
                    extra_options=extra or None,
                )
            except Exception as exc:  # noqa: BLE001
                raise QuantizationError(f"quantize_static failed: {type(exc).__name__}: {exc}") from exc
        else:
            prog(0.10, "Quantising weights to INT8 (dynamic)…")
            t_q = time.perf_counter()
            if cfg.weight_symmetric is not None:
                extra["WeightSymmetric"] = bool(cfg.weight_symmetric)
            try:
                quantize_dynamic(
                    input_path, str(out),
                    op_types_to_quantize=_ort_op_types("dynamic", cfg.op_types_to_quantize),
                    per_channel=cfg.per_channel, reduce_range=cfg.reduce_range,
                    weight_type=_qtype(cfg.weight_type),
                    nodes_to_exclude=cfg.nodes_to_exclude or None,
                    extra_options=extra or None,
                )
            except Exception as exc:  # noqa: BLE001
                raise QuantizationError(f"quantize_dynamic failed: {type(exc).__name__}: {exc}") from exc
        quant_seconds = time.perf_counter() - t_q
    except BaseException:
        if out.exists():
            try:
                out.unlink()
            except OSError:
                pass
        raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if not out.is_file() or out.stat().st_size == 0:
        raise QuantizationError("ONNX Runtime reported success but produced no output file.")

    prog(0.72, "Validating the quantised artifact…")
    validation = _artifact_validation(input_path, str(out), probe_feed, probe_kind)
    if validation["errors"]:
        try:
            out.unlink()
        except OSError:
            pass
        raise QuantizationError("Generated artifact failed validation: " + " | ".join(validation["errors"]))

    prog(0.84, "Analysing operator coverage…")
    fmt_eligible = supported_op_types(cfg.method, cfg.quant_format if cfg.method == "static" else "QDQ")
    analysis = analyze_quantization(info, out, cfg.to_dict(), fmt_eligible)
    prog(0.93, "Inspecting ONNX Runtime's optimised graph…")
    try:
        optimized = optimized_graph_summary(out)
    except Exception as exc:  # noqa: BLE001
        optimized = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}

    from core.model_inspector import inspect_model, summarize_for_db
    quantized_info = summarize_for_db(inspect_model(out, include_nodes=False, infer_shapes=False))
    base_size = int(info["size_bytes"])
    new_size = int(out.stat().st_size)
    result = {
        "ok": True,
        "output_path": str(out),
        "label": cfg.label(),
        "config": cfg.to_dict(),
        "size_bytes": new_size,
        "baseline_size_bytes": base_size,
        "size_reduction_pct": size_reduction_pct(base_size, new_size),
        "quantization_seconds": quant_seconds,
        "total_seconds": time.perf_counter() - t_all,
        "preprocess_note": preprocess_note,
        "calibration": calibration_summary,
        "validation": validation,
        "analysis": analysis,
        "optimized_graph": optimized,
        "quantized_info": quantized_info,
        "warnings": warnings,
        "notes": check["notes"],
        "versions": runtime_versions(),
    }
    prog(1.0, "Quantisation complete.")
    log.info("quantized %s -> %s (%s) in %.2fs", input_path, out, cfg.label(), quant_seconds)
    return result
