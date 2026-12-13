"""ONNX model validation: structure, safety and runnability.

Validation is layered so the UI can explain *which* layer failed:

1. file level   - exists, extension, size limit
2. parse level  - protobuf parses as a ModelProto
3. safety level - external-data locations stay inside the model directory
4. checker      - ``onnx.checker.check_model``
5. runtime      - an ONNX Runtime CPU session can be created
6. inputs       - input dtypes are ones the application knows how to feed
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from utils.validation import ALLOWED_MODEL_EXTENSIONS, ValidationError, validate_extension, validate_size

SUPPORTED_FEED_DTYPES = {"FLOAT", "FLOAT16", "DOUBLE", "INT64", "INT32", "INT8", "UINT8", "BOOL"}


def _issue(level: str, code: str, message: str) -> dict[str, str]:
    return {"level": level, "code": code, "message": message}


def check_external_data_safe(model, model_dir: Path) -> list[str]:
    """Return problems with external-data locations (absolute paths or ``..`` traversal)."""
    problems: list[str] = []
    base = Path(model_dir).resolve()
    for init in model.graph.initializer:
        if init.data_location != 1:
            continue
        for kv in init.external_data:
            if kv.key != "location":
                continue
            loc = kv.value
            candidate = Path(loc)
            if candidate.is_absolute() or ".." in candidate.parts:
                problems.append(f"Initializer '{init.name}' references unsafe external path '{loc}'.")
                continue
            try:
                (base / candidate).resolve().relative_to(base)
            except ValueError:
                problems.append(f"Initializer '{init.name}' external path '{loc}' escapes the model directory.")
    return problems


def validate_model(path: str | Path, max_bytes: int, try_runtime: bool = True) -> dict[str, Any]:
    """Validate an ONNX file. Never raises for bad *models*; returns a structured report."""
    issues: list[dict[str, str]] = []
    result: dict[str, Any] = {
        "status": "invalid", "issues": issues, "parsed": False, "checker_passed": False,
        "ort_loadable": None, "ort_error": None,
    }
    p = Path(path)

    # 1. file level
    try:
        if not p.is_file():
            raise ValidationError(f"Model file not found: {p}")
        validate_extension(p, ALLOWED_MODEL_EXTENSIONS)
        validate_size(p.stat().st_size, max_bytes, "Model file")
    except ValidationError as exc:
        issues.append(_issue("error", "file", str(exc)))
        return result

    # 2. parse
    try:
        import onnx
        model = onnx.load(str(p), load_external_data=False)
        result["parsed"] = True
    except Exception as exc:  # noqa: BLE001 - any parse failure means an invalid/malformed model
        issues.append(_issue("error", "parse", f"File is not a valid ONNX protobuf: {type(exc).__name__}: {exc}"))
        return result

    if len(model.graph.node) == 0:
        issues.append(_issue("error", "empty-graph", "The graph contains no nodes."))

    # 3. external-data safety
    for problem in check_external_data_safe(model, p.parent):
        issues.append(_issue("error", "external-data", problem))
    if any(i["code"] == "external-data" for i in issues):
        return result

    # 4. checker
    try:
        import onnx.checker
        onnx.checker.check_model(str(p))
        result["checker_passed"] = True
    except Exception as exc:  # noqa: BLE001
        issues.append(_issue("error", "checker", f"onnx.checker rejected the model: {exc}"))

    # 5. runtime
    if try_runtime and not any(i["level"] == "error" for i in issues):
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.log_severity_level = 3
            ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])
            result["ort_loadable"] = True
        except Exception as exc:  # noqa: BLE001
            result["ort_loadable"] = False
            result["ort_error"] = f"{type(exc).__name__}: {exc}"
            issues.append(_issue("error", "ort-load",
                                 f"ONNX Runtime could not create a CPU session: {exc}"))

    # 6. inputs
    init_names = {i.name for i in model.graph.initializer}
    for inp in model.graph.input:
        if inp.name in init_names:
            continue
        tt = inp.type.tensor_type
        if inp.type.WhichOneof("value") != "tensor_type":
            issues.append(_issue("warning", "input-kind", f"Input '{inp.name}' is not a plain tensor; automatic input generation is unsupported."))
            continue
        from onnx import TensorProto
        dtype = TensorProto.DataType.Name(tt.elem_type) if tt.elem_type else "UNDEFINED"
        if dtype not in SUPPORTED_FEED_DTYPES:
            issues.append(_issue("warning", "input-dtype", f"Input '{inp.name}' has dtype {dtype}, which the built-in input feeder does not support."))
        if not tt.HasField("shape"):
            issues.append(_issue("warning", "input-shape", f"Input '{inp.name}' has no declared shape; a shape must be supplied manually."))

    if any(i["level"] == "error" for i in issues):
        result["status"] = "invalid"
    elif any(i["level"] == "warning" for i in issues):
        result["status"] = "warnings"
    else:
        result["status"] = "valid"
    return result


def is_usable(validation: dict[str, Any] | None) -> bool:
    return bool(validation) and validation.get("status") in {"valid", "warnings"}
