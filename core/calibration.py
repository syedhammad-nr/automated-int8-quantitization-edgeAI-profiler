"""Calibration data for static quantisation.

``make_calibration_reader`` returns a real ``onnxruntime.quantization.CalibrationDataReader``
that streams batches from a user-supplied dataset, shaped and typed according to the model's
actual input signature. Calibration data is never fabricated: if the user supplies no dataset,
static quantisation is simply unavailable.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from core.datasets import Dataset, PreprocessConfig
from core.inference_engine import check_feed
from utils.validation import ValidationError

CALIBRATION_METHODS = ("MinMax", "Entropy", "Percentile")


def validate_calibration(dataset: Dataset, model_inputs: list[dict[str, Any]],
                         preprocess: PreprocessConfig | None, n_samples: int, batch_size: int) -> dict[str, Any]:
    """Pull the first batch and verify shape / dtype against the model's inputs."""
    result: dict[str, Any] = {"ok": False, "errors": [], "warnings": [], "n_available": dataset.n,
                              "n_used": 0, "batch_size": batch_size, "first_batch_shapes": {}}
    if n_samples < 1:
        result["errors"].append("Calibration sample count must be at least 1.")
        return result
    if dataset.n < n_samples:
        result["warnings"].append(f"Dataset has {dataset.n} samples; fewer than the requested {n_samples}. All will be used.")
    n_used = min(n_samples, dataset.n)
    if n_used < 50:
        result["warnings"].append("Fewer than 50 calibration samples: activation ranges may be unreliable.")
    # The batch dimension must be dynamic to use batch_size > 1.
    for inp in model_inputs:
        shape = inp.get("shape") or []
        if shape and isinstance(shape[0], int) and shape[0] != batch_size:
            result["errors"].append(
                f"Input '{inp['name']}' has a fixed batch dimension of {shape[0]}; calibration batch size must be {shape[0]}.")
    if result["errors"]:
        return result
    try:
        feed, _ = next(iter(dataset.feeds(model_inputs, preprocess, batch_size, limit=batch_size)))
    except StopIteration:
        result["errors"].append("The dataset produced no samples.")
        return result
    except ValidationError as exc:
        result["errors"].append(str(exc))
        return result
    result["first_batch_shapes"] = {k: list(v.shape) for k, v in feed.items()}
    problems = check_feed(model_inputs, feed)
    # dtype mismatches between float64 data and a float32 model are fixed by casting.
    fatal = []
    for p in problems:
        if "dtype" in p:
            result["warnings"].append(p + " Values will be cast.")
        else:
            fatal.append(p)
    result["errors"].extend(fatal)
    for name, arr in feed.items():
        if not np.isfinite(arr.astype(np.float64)).all():
            result["errors"].append(f"Input '{name}' contains NaN or infinite values.")
    result["n_used"] = n_used
    result["ok"] = not result["errors"]
    return result


def make_calibration_reader(dataset: Dataset, model_inputs: list[dict[str, Any]], preprocess: PreprocessConfig | None,
                            n_samples: int, batch_size: int = 1, seed: int | None = 0, progress=None):
    """Create an ORT ``CalibrationDataReader`` over ``n_samples`` samples of ``dataset``."""
    from onnxruntime.quantization import CalibrationDataReader

    wanted = {i["name"]: i for i in model_inputs}
    n_used = min(int(n_samples), dataset.n)
    total_batches = int(np.ceil(n_used / batch_size))

    class _Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self._it = None
            self.consumed = 0
            self.rewind()

        def get_next(self):
            try:
                feed, _ = next(self._it)
            except StopIteration:
                return None
            out = {}
            for k, v in feed.items():
                spec = wanted.get(k)
                dt = {"FLOAT": np.float32, "FLOAT16": np.float16, "DOUBLE": np.float64, "INT64": np.int64,
                      "INT32": np.int32, "UINT8": np.uint8, "INT8": np.int8, "BOOL": np.bool_}.get(
                          (spec or {}).get("dtype"), v.dtype)
                out[k] = np.ascontiguousarray(v, dtype=dt)
            self.consumed += 1
            if progress:
                progress(min(1.0, self.consumed / max(1, total_batches)), f"Calibrating: batch {self.consumed}/{total_batches}")
            return out

        def rewind(self):
            self._it = iter(dataset.feeds(model_inputs, preprocess, batch_size, limit=n_used, seed=seed))
            self.consumed = 0

        def __len__(self):
            return total_batches

    return _Reader()
