"""Accuracy evaluation against ground-truth labels.

Scope: single-label classification (top-1, and top-5 when the model has more than five classes).
Accuracy is only reported when (a) the dataset is labelled, (b) the model output is an ``(N, C)``
score matrix, and (c) every label is a valid class index. Anything else yields ``available=False``
with a reason - never a made-up number.

FP32 and INT8 variants are evaluated on the *same* samples in the *same* order with identical
preprocessing, so the paired comparison (accuracy delta, flips) is meaningful.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from core.datasets import PreprocessConfig, open_dataset
from core.inference_engine import check_feed, create_session, session_io
from core.isolation import run_task
from utils import metrics
from utils.validation import ValidationError

ProgressFn = Callable[[float, str], None]


def evaluate_model(params: dict[str, Any], progress: ProgressFn | None = None) -> dict[str, Any]:
    """Evaluate ONE model file. Runs inside a worker process; saves logits to ``out_dir``."""
    sess = create_session(params["model_path"], provider=params.get("provider", "CPUExecutionProvider"),
                          threads=int(params.get("threads", 1)), graph_opt=params.get("graph_opt", "all"))
    io = session_io(sess)
    ds = open_dataset(params["dataset_path"], int(params.get("max_dataset_bytes", 1 << 30)))
    if not ds.info.labeled:
        return {"available": False, "reason": "The dataset has no labels; accuracy cannot be computed.",
                "dataset": ds.info.to_dict()}
    pp = PreprocessConfig.from_dict(params["preprocess"]) if params.get("preprocess") else (
        PreprocessConfig.from_model_input(io["inputs"][0]) if len(io["inputs"]) == 1 else None)
    batch = int(params.get("batch_size", 32))
    limit = params.get("limit")
    n_total = min(ds.n, int(limit)) if limit else ds.n
    logits_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    done, t0 = 0, time.perf_counter()
    for feed, labels in ds.feeds(io["inputs"], pp, batch, limit=n_total, seed=None):
        if labels is None:
            continue
        problems = check_feed(io["inputs"], feed)
        problems = [p for p in problems if "dtype" not in p]
        if problems:
            raise ValidationError("Dataset does not match the model input: " + "; ".join(problems))
        out = sess.run(None, feed)[0]
        logits_parts.append(np.asarray(out, dtype=np.float32))
        label_parts.append(labels)
        done += len(labels)
        if progress:
            progress(min(1.0, done / max(1, n_total)), f"Evaluating {Path(params['model_path']).name}: {done}/{n_total}")
    if not logits_parts:
        return {"available": False, "reason": "No samples could be evaluated.", "dataset": ds.info.to_dict(),
                "errors": getattr(ds, "errors", [])}
    logits = np.concatenate(logits_parts)
    labels = np.concatenate(label_parts)
    base = {"dataset": ds.info.to_dict(), "n_evaluated": int(labels.shape[0]),
            "errors": list(getattr(ds, "errors", []))[:50], "eval_seconds": time.perf_counter() - t0,
            "preprocess": pp.to_dict() if pp else None}
    if logits.ndim != 2 or logits.shape[1] < 2:
        return {**base, "available": False,
                "reason": f"Model output has shape {list(logits.shape)}; top-k accuracy needs an (N, classes) score matrix."}
    c = logits.shape[1]
    if labels.min() < 0 or labels.max() >= c:
        return {**base, "available": False,
                "reason": f"Labels range {int(labels.min())}..{int(labels.max())} but the model has {c} classes - label mapping mismatch."}
    top1 = metrics.topk_accuracy(logits, labels, 1)
    top5 = metrics.topk_accuracy(logits, labels, 5) if c > 5 else None
    result = {**base, "available": True, "top1": top1, "top5": top5, "n_classes": int(c)}
    out_dir = params.get("out_dir")
    if out_dir:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        tag = params.get("tag", "model")
        np.save(d / f"{tag}_logits.npy", logits, allow_pickle=False)
        np.save(d / f"{tag}_labels.npy", labels, allow_pickle=False)
        result["logits_path"] = str(d / f"{tag}_logits.npy")
        result["labels_path"] = str(d / f"{tag}_labels.npy")
    return result


def evaluate_variants(variants: list[dict[str, Any]], dataset_path: str, config: dict[str, Any],
                      work_dir: Path, progress: ProgressFn | None = None, isolate: bool | None = None) -> dict[str, Any]:
    """Evaluate every variant on identical samples and derive paired comparisons vs the baseline."""
    baselines = [v for v in variants if v.get("is_baseline")]
    if len(baselines) != 1:
        raise ValueError("Exactly one baseline variant is required.")
    results: dict[str, dict[str, Any]] = {}
    for i, v in enumerate(variants):
        params = {
            "model_path": v["path"], "dataset_path": dataset_path, "preprocess": config.get("preprocess"),
            "batch_size": config.get("eval_batch_size", 32), "limit": config.get("eval_limit"),
            "provider": config.get("provider", "CPUExecutionProvider"), "threads": config.get("threads", 1),
            "graph_opt": config.get("graph_opt", "all"), "out_dir": str(work_dir), "tag": f"v{i}",
            "max_dataset_bytes": config.get("max_dataset_bytes", 1 << 30),
        }
        res = run_task("evaluate_accuracy", params, isolate=isolate,
                       on_progress=(lambda f, m, i=i: progress((i + f) / len(variants), m)) if progress else None)
        if res.ok and res.data is not None:
            results[v["variant_id"]] = res.data
        else:
            results[v["variant_id"]] = {"available": False, "reason": f"Evaluation failed: {res.error}",
                                        "error_type": res.error_type}
    base = results[baselines[0]["variant_id"]]
    summary: dict[str, Any] = {"variants": {}, "dataset": base.get("dataset"), "available": bool(base.get("available"))}
    base_logits = base_labels = None
    if base.get("available"):
        base_logits = np.load(base["logits_path"], allow_pickle=False)
        base_labels = np.load(base["labels_path"], allow_pickle=False)
        base_correct = base_logits.argmax(1) == base_labels
    for v in variants:
        r = results[v["variant_id"]]
        entry: dict[str, Any] = {"available": bool(r.get("available")), "reason": r.get("reason"),
                                 "top1": r.get("top1"), "top5": r.get("top5"), "n_evaluated": r.get("n_evaluated"),
                                 "errors": r.get("errors", []), "dataset_id": (r.get("dataset") or {}).get("identifier")}
        if r.get("available") and n_ok(r):
            lo, hi = metrics.wilson_interval(r["top1"], r["n_evaluated"])
            entry["top1_ci95"] = [lo, hi]
        if not v.get("is_baseline") and r.get("available") and base_logits is not None:
            q_logits = np.load(r["logits_path"], allow_pickle=False)
            q_labels = np.load(r["labels_path"], allow_pickle=False)
            if q_logits.shape == base_logits.shape and np.array_equal(q_labels, base_labels):
                q_correct = q_logits.argmax(1) == base_labels
                entry["top1_delta_abs"] = r["top1"] - base["top1"]
                entry["top1_delta_rel_pct"] = metrics.percent_change(r["top1"], base["top1"])
                entry["regressions"] = int((base_correct & ~q_correct).sum())    # baseline right, INT8 wrong
                entry["improvements"] = int((~base_correct & q_correct).sum())   # baseline wrong, INT8 right
                entry["output_deviation"] = metrics.output_deviation(base_logits, q_logits)
                entry["comparable"] = True
            else:
                entry["comparable"] = False
                entry["reason"] = "Outputs/labels are not comparable with the baseline (different shape or sample order)."
        summary["variants"][v["variant_id"]] = entry
    for r in results.values():  # remove temporary tensors
        for k in ("logits_path", "labels_path"):
            if r.get(k):
                try:
                    os.remove(r[k])
                except OSError:
                    pass
    return summary


def n_ok(r: dict[str, Any]) -> bool:
    return bool(r.get("n_evaluated")) and r.get("top1") is not None
