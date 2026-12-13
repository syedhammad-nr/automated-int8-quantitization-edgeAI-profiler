"""Optional PyTorch -> ONNX conversion (guided, whitelisted, optional dependency).

Scope is deliberately narrow and safe:

* Only torchvision *built-in* architectures from ``SUPPORTED_ARCHITECTURES`` can be converted.
  Arbitrary uploaded Python code / pickled modules are never loaded.
* Weights are either randomly initialised (``none`` - useful for pipeline tests, NOT trained), the
  official torchvision weights (``default`` - an explicit download initiated by the user), or a
  ``state_dict`` file loaded with ``torch.load(weights_only=True)``.
* The exported graph is checked with ``onnx.checker`` and its outputs are compared against PyTorch on
  one sample input.

PyTorch/torchvision are NOT required by the rest of the application and are imported lazily.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

ProgressFn = Callable[[float, str], None]

SUPPORTED_ARCHITECTURES = (
    "mobilenet_v2", "mobilenet_v3_small", "mobilenet_v3_large", "resnet18", "resnet34",
    "squeezenet1_1", "shufflenet_v2_x0_5", "mnasnet0_5",
)


class ConversionUnavailable(RuntimeError):
    """PyTorch / torchvision are not installed."""


def torch_available() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        return True, f"torch {torch.__version__}, torchvision {torchvision.__version__}"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def describe_weights(arch: str) -> dict[str, Any]:
    """Return the size of the official pretrained weights as reported by torchvision itself (if installed)."""
    ok, _ = torch_available()
    if not ok or arch not in SUPPORTED_ARCHITECTURES:
        return {"available": False}
    from torchvision import models
    try:
        w = models.get_model_weights(arch).DEFAULT
        meta = w.meta
        return {"available": True, "file_size_mb": meta.get("_file_size"), "num_params": meta.get("num_params"),
                "url": w.url, "license_note": "See the torchvision documentation for the weight licence."}
    except Exception:  # noqa: BLE001
        return {"available": False}


def convert_torchvision_model(params: dict[str, Any], progress: ProgressFn | None = None) -> dict[str, Any]:
    arch = params["arch"]
    if arch not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"Architecture '{arch}' is not in the supported list: {SUPPORTED_ARCHITECTURES}")
    ok, detail = torch_available()
    if not ok:
        raise ConversionUnavailable(
            "PyTorch and torchvision are not installed. Install them with:\n"
            "    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu\n"
            f"(import error: {detail})")
    import numpy as np
    import onnx
    import torch
    from torchvision import models

    def prog(f: float, m: str) -> None:
        if progress:
            progress(f, m)

    shape = [int(v) for v in params.get("input_shape", [1, 3, 224, 224])]
    if len(shape) != 4 or any(v < 1 for v in shape):
        raise ValueError("Input shape must be four positive integers (N, C, H, W).")
    weights_mode = params.get("weights", "none")
    prog(0.05, f"Building {arch} ({weights_mode} weights)…")
    if weights_mode == "default":
        model = models.get_model(arch, weights="DEFAULT")       # explicit user-approved download
    else:
        model = models.get_model(arch, weights=None)
        if weights_mode == "state_dict":
            state = torch.load(params["state_dict_path"], map_location="cpu", weights_only=True)
            model.load_state_dict(state)
    model.eval()
    out_path = Path(params["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(*shape, generator=torch.Generator().manual_seed(0))
    kwargs: dict[str, Any] = dict(opset_version=int(params.get("opset", 17)), input_names=["input"], output_names=["output"],
                                  do_constant_folding=True)
    if params.get("dynamic_batch", True):
        kwargs["dynamic_axes"] = {"input": {0: "N"}, "output": {0: "N"}}
    prog(0.35, "Exporting to ONNX…")
    try:
        torch.onnx.export(model, dummy, str(out_path), dynamo=False, **kwargs)
    except TypeError:                       # older torch without the dynamo flag
        torch.onnx.export(model, dummy, str(out_path), **kwargs)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"torch.onnx.export failed - the model likely contains operators the exporter does not "
                           f"support at opset {kwargs['opset_version']}: {exc}") from exc
    prog(0.7, "Validating exported graph…")
    onnx.checker.check_model(str(out_path))
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    onnx_out = sess.run(None, {"input": dummy.numpy()})[0]
    with torch.no_grad():
        torch_out = model(dummy).numpy()
    diff = float(np.max(np.abs(onnx_out - torch_out)))
    prog(1.0, "Conversion complete.")
    return {"output_path": str(out_path), "arch": arch, "weights": weights_mode, "input_shape": shape,
            "opset": kwargs["opset_version"], "max_abs_diff_vs_pytorch": diff,
            "comparison_ok": bool(diff < 1e-3), "torch_version": torch.__version__,
            "note": ("Random-initialised weights are NOT trained; use them only to test the pipeline."
                     if weights_mode == "none" else "")}
