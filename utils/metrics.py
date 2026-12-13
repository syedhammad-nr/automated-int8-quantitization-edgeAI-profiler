"""Metric formulas used across the application.

Every function documents its formula and returns ``None`` (never 0) when the
inputs make the quantity undefined, so a missing measurement can never be
mistaken for a real zero.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

# Minimum sample counts before a percentile is considered meaningful.
MIN_SAMPLES_FOR_PERCENTILE = {90: 10, 95: 20, 99: 100}


def _valid(x: float | None) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x)) and np.isfinite(x)


def percent_change(new: float | None, base: float | None) -> float | None:
    """(new - base) / base * 100. Positive means ``new`` is larger than ``base``."""
    if not (_valid(new) and _valid(base)) or base == 0:
        return None
    return (float(new) - float(base)) / float(base) * 100.0


def size_reduction_pct(base_bytes: float | None, new_bytes: float | None) -> float | None:
    """(base - new) / base * 100. Negative when the new model is *larger* than the baseline."""
    if not (_valid(base_bytes) and _valid(new_bytes)) or base_bytes == 0:
        return None
    return (float(base_bytes) - float(new_bytes)) / float(base_bytes) * 100.0


def latency_improvement_pct(base_ms: float | None, new_ms: float | None) -> float | None:
    """(base - new) / base * 100. Positive = faster than baseline, negative = slower."""
    if not (_valid(base_ms) and _valid(new_ms)) or base_ms <= 0:
        return None
    return (float(base_ms) - float(new_ms)) / float(base_ms) * 100.0


def throughput_improvement_pct(base_tp: float | None, new_tp: float | None) -> float | None:
    """(new - base) / base * 100. Positive = more samples/s than baseline."""
    if not (_valid(base_tp) and _valid(new_tp)) or base_tp <= 0:
        return None
    return (float(new_tp) - float(base_tp)) / float(base_tp) * 100.0


def speedup_factor(base_ms: float | None, new_ms: float | None) -> float | None:
    """base / new. 1.5 means 1.5x faster; 0.8 means 20 % slower."""
    if not (_valid(base_ms) and _valid(new_ms)) or new_ms <= 0:
        return None
    return float(base_ms) / float(new_ms)


def throughput_sps(batch_size: int, latency_ms: float | None) -> float | None:
    """Samples per second = batch_size / latency_seconds."""
    if not _valid(latency_ms) or latency_ms <= 0 or batch_size <= 0:
        return None
    return batch_size * 1000.0 / float(latency_ms)


def coefficient_of_variation(values: Sequence[float]) -> float | None:
    """std / mean (sample std, ddof=1). ``None`` with fewer than 2 values."""
    arr = np.asarray([v for v in values if _valid(v)], dtype=float)
    if arr.size < 2 or arr.mean() == 0:
        return None
    return float(arr.std(ddof=1) / arr.mean())


def percentile(samples: Sequence[float], p: float) -> float | None:
    """Percentile with linear interpolation, or ``None`` when too few samples exist."""
    arr = np.asarray([v for v in samples if _valid(v)], dtype=float)
    need = MIN_SAMPLES_FOR_PERCENTILE.get(int(p), 1)
    if arr.size < need:
        return None
    return float(np.percentile(arr, p))


def latency_stats(samples_ms: Iterable[float]) -> dict:
    """Summary statistics of raw per-inference latencies in milliseconds.

    Percentiles that would be dominated by one or two samples are reported as ``None``.
    """
    arr = np.asarray([v for v in samples_ms if _valid(v)], dtype=float)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "median_ms": None, "mean_ms": None, "std_ms": None, "min_ms": None,
                "max_ms": None, "p90_ms": None, "p95_ms": None, "p99_ms": None}
    return {
        "n": n,
        "median_ms": float(np.median(arr)),
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std(ddof=1)) if n > 1 else None,
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "p90_ms": percentile(arr, 90),
        "p95_ms": percentile(arr, 95),
        "p99_ms": percentile(arr, 99),
    }


def aggregate_rounds(rounds_ms: Sequence[Sequence[float]]) -> dict:
    """Aggregate several benchmark rounds.

    ``median_ms`` is the median of all samples pooled across rounds; ``round_medians_ms``
    exposes the per-round medians so run-to-run variability can be judged separately.
    """
    clean = [[float(v) for v in r if _valid(v)] for r in rounds_ms]
    clean = [r for r in clean if r]
    pooled = [v for r in clean for v in r]
    stats = latency_stats(pooled)
    round_medians = [float(np.median(r)) for r in clean]
    stats["rounds"] = len(clean)
    stats["round_medians_ms"] = round_medians
    stats["round_cv"] = coefficient_of_variation(round_medians)
    stats["round_median_std_ms"] = (
        float(np.std(round_medians, ddof=1)) if len(round_medians) > 1 else None
    )
    return stats


def difference_within_noise(base_stats: dict, new_stats: dict, k: float = 2.0) -> bool | None:
    """Heuristic: is |median difference| smaller than ``k`` x the larger round-to-round std?

    Returns ``None`` when run-to-run variability cannot be estimated (fewer than 2 rounds).
    """
    a, b = base_stats.get("median_ms"), new_stats.get("median_ms")
    sa, sb = base_stats.get("round_median_std_ms"), new_stats.get("round_median_std_ms")
    if not (_valid(a) and _valid(b)) or sa is None or sb is None:
        return None
    noise = max(float(sa), float(sb))
    return abs(float(a) - float(b)) < k * noise


# ---------------------------------------------------------------- accuracy ----

def topk_accuracy(logits: np.ndarray, labels: np.ndarray, k: int = 1) -> float | None:
    """Fraction of samples whose true label is among the ``k`` highest-scoring classes."""
    logits = np.asarray(logits)
    labels = np.asarray(labels).reshape(-1)
    if logits.ndim != 2 or logits.shape[0] != labels.shape[0] or labels.size == 0:
        return None
    c = logits.shape[1]
    if k < 1 or k > c:
        return None
    if k == 1:
        hits = np.argmax(logits, axis=1) == labels
    else:
        top = np.argpartition(-logits, kth=k - 1, axis=1)[:, :k]
        hits = (top == labels[:, None]).any(axis=1)
    return float(hits.mean())


def output_deviation(reference: np.ndarray, other: np.ndarray) -> dict | None:
    """Numerical deviation between two output tensors. This is *not* accuracy.

    Returns ``None`` for incompatible shapes / non-numeric dtypes so incompatible outputs are
    never compared silently.
    """
    a, b = np.asarray(reference), np.asarray(other)
    if a.shape != b.shape or a.size == 0:
        return None
    if not (np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number)):
        return None
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    diff = np.abs(a64 - b64)
    flat_a, flat_b = a64.reshape(a64.shape[0], -1), b64.reshape(b64.shape[0], -1)
    na, nb = np.linalg.norm(flat_a, axis=1), np.linalg.norm(flat_b, axis=1)
    denom = na * nb
    ok = denom > 0
    cos = float(np.mean(np.sum(flat_a[ok] * flat_b[ok], axis=1) / denom[ok])) if ok.any() else None
    result = {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "cosine_similarity": cos,
        "top1_agreement": None,
    }
    if a.ndim == 2 and a.shape[1] > 1:
        result["top1_agreement"] = float(np.mean(np.argmax(a, axis=1) == np.argmax(b, axis=1)))
    return result


def wilson_interval(p: float | None, n: int | None, z: float = 1.96) -> tuple[float | None, float | None]:
    """95 % Wilson score interval for a proportion (accuracy) measured on ``n`` samples."""
    if p is None or not n or n <= 0:
        return None, None
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)
