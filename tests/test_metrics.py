"""Metric formulas: correctness, sign conventions and undefined-value handling."""
import math

import numpy as np
import pytest

from utils import metrics as m


def test_percent_change_and_division_by_zero():
    assert m.percent_change(120, 100) == pytest.approx(20.0)
    assert m.percent_change(80, 100) == pytest.approx(-20.0)
    assert m.percent_change(5, 0) is None
    assert m.percent_change(None, 10) is None
    assert m.percent_change(float("nan"), 10) is None


def test_size_reduction_is_negative_when_model_grows():
    assert m.size_reduction_pct(1000, 250) == pytest.approx(75.0)
    assert m.size_reduction_pct(1000, 1200) == pytest.approx(-20.0)
    assert m.size_reduction_pct(0, 10) is None


def test_latency_improvement_sign_convention():
    assert m.latency_improvement_pct(10.0, 5.0) == pytest.approx(50.0)     # faster -> positive
    assert m.latency_improvement_pct(10.0, 20.0) == pytest.approx(-100.0)  # slower -> negative
    assert m.latency_improvement_pct(0.0, 5.0) is None
    assert m.speedup_factor(10.0, 5.0) == pytest.approx(2.0)
    assert m.speedup_factor(10.0, 0.0) is None


def test_throughput_and_improvement():
    assert m.throughput_sps(4, 2.0) == pytest.approx(2000.0)   # 4 samples per 2 ms
    assert m.throughput_sps(1, 0.0) is None
    assert m.throughput_improvement_pct(100.0, 150.0) == pytest.approx(50.0)
    assert m.throughput_improvement_pct(100.0, 50.0) == pytest.approx(-50.0)


def test_latency_stats_percentiles_need_enough_samples():
    few = m.latency_stats([1.0, 2.0, 3.0])
    assert few["median_ms"] == 2.0 and few["n"] == 3
    assert few["p95_ms"] is None and few["p99_ms"] is None and few["p90_ms"] is None
    many = m.latency_stats(list(range(1, 201)))
    assert many["p95_ms"] == pytest.approx(np.percentile(np.arange(1, 201), 95))
    assert many["p99_ms"] is not None
    assert many["std_ms"] == pytest.approx(np.std(np.arange(1, 201), ddof=1))


def test_latency_stats_ignores_invalid_values_and_handles_empty():
    s = m.latency_stats([1.0, float("nan"), None, 3.0])
    assert s["n"] == 2 and s["mean_ms"] == 2.0
    empty = m.latency_stats([])
    assert empty["n"] == 0 and empty["median_ms"] is None


def test_aggregate_rounds_exposes_run_to_run_variability():
    agg = m.aggregate_rounds([[1.0] * 50, [1.2] * 50, [0.8] * 50])
    assert agg["rounds"] == 3 and agg["n"] == 150
    assert agg["round_medians_ms"] == [1.0, 1.2, 0.8]
    assert agg["round_median_std_ms"] == pytest.approx(0.2)
    assert agg["round_cv"] == pytest.approx(0.2)


def test_difference_within_noise():
    a = {"median_ms": 1.00, "round_median_std_ms": 0.10}
    b = {"median_ms": 1.05, "round_median_std_ms": 0.08}
    assert m.difference_within_noise(a, b) is True          # 0.05 < 2*0.10
    c = {"median_ms": 2.0, "round_median_std_ms": 0.01}
    assert m.difference_within_noise(a, c) is False
    assert m.difference_within_noise({"median_ms": 1.0, "round_median_std_ms": None}, c) is None


def test_topk_accuracy():
    logits = np.array([[0.1, 0.9, 0.0], [0.8, 0.1, 0.1], [0.2, 0.3, 0.5], [0.4, 0.35, 0.25]])
    labels = np.array([1, 0, 1, 2])
    assert m.topk_accuracy(logits, labels, 1) == pytest.approx(0.5)
    assert m.topk_accuracy(logits, labels, 2) == pytest.approx(0.75)
    assert m.topk_accuracy(logits, labels, 4) is None          # k larger than classes
    assert m.topk_accuracy(logits[:3], labels, 1) is None      # length mismatch


def test_output_deviation_refuses_incompatible_outputs():
    a = np.random.default_rng(0).normal(size=(5, 4)).astype(np.float32)
    assert m.output_deviation(a, a[:, :3]) is None             # different shapes
    assert m.output_deviation(a, np.array([["x"] * 4] * 5)) is None
    d = m.output_deviation(a, a + 0.01)
    assert d["max_abs_diff"] == pytest.approx(0.01, abs=1e-5)
    assert d["cosine_similarity"] > 0.999 and d["top1_agreement"] == 1.0


def test_wilson_interval_brackets_the_estimate():
    lo, hi = m.wilson_interval(0.9, 1000)
    assert lo < 0.9 < hi and 0.87 < lo and hi < 0.93
    assert m.wilson_interval(None, 10) == (None, None)
    assert m.wilson_interval(0.5, 0) == (None, None)
    assert not math.isnan(m.wilson_interval(1.0, 5)[0])
