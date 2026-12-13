"""Benchmarking and accuracy evaluation on real models (small iteration counts keep it fast)."""
import numpy as np
import pytest

from core.accuracy_evaluator import evaluate_variants
from core.benchmark_engine import PROTOCOL, benchmark_round, build_input_pool, run_benchmark
from core.inference_engine import create_session, session_io
from core.isolation import run_task
from core.quantization_engine import QuantConfig

CFG = {"provider": "CPUExecutionProvider", "threads": 1, "graph_opt": "all", "batch_size": 1, "warmup": 3, "iterations": 25, "rounds": 3,
       "input_source": {"kind": "synthetic", "seed": 0}}


def _variants(ctx, rec, assets, with_int8=True):
    vs = [{"variant_id": rec["id"], "label": "FP32 baseline", "path": rec["file_path"], "is_baseline": True, "size_bytes": rec["size_bytes"]}]
    if with_int8:
        out = ctx.artifacts.quantized_output_path(rec["name"], "b")
        r = run_task("quantize", {"input_path": rec["file_path"], "output_path": str(out), "config": QuantConfig(method="static", calibration_dataset=str(assets["calib"]), calibration_samples=30).to_dict(),
                                  "info_path": str(ctx.artifacts.metadata_path(rec["id"]))}, isolate=False)
        assert r.ok, r.error
        vs.append({"variant_id": "q1", "label": "Static QDQ", "path": str(out), "is_baseline": False, "size_bytes": out.stat().st_size})
    return vs


def test_benchmark_round_measures_inference_only_and_is_structurally_valid(assets):
    r = benchmark_round({"model_path": str(assets["model"]), **{k: CFG[k] for k in ("provider", "threads", "graph_opt", "batch_size", "warmup", "iterations")},
                         "input_source": CFG["input_source"]})
    assert len(r["samples_ms"]) == 25 and all(s > 0 for s in r["samples_ms"])
    assert r["provider"] == "CPUExecutionProvider" and r["batch_size"] == 1
    assert r["session_init_ms"] > 0                                          # reported separately from inference
    assert r["input_meta"]["kind"] == "synthetic" and "latency only" in r["input_meta"]["note"]
    assert r["peak_rss_bytes"] is None or r["peak_rss_bytes"] > 1_000_000


def test_inputs_are_identical_for_every_variant(assets):
    sess = create_session(str(assets["model"]))
    io = session_io(sess)
    a, _ = build_input_pool(io, {"kind": "synthetic", "seed": 7}, 4, 1 << 30)
    b, _ = build_input_pool(io, {"kind": "synthetic", "seed": 7}, 4, 1 << 30)
    c, _ = build_input_pool(io, {"kind": "synthetic", "seed": 8}, 4, 1 << 30)
    assert np.array_equal(a[0]["input"], b[0]["input"]) and not np.array_equal(a[0]["input"], c[0]["input"])
    assert a[0]["input"].shape == (4, 1, 28, 28) and a[0]["input"].dtype == np.float32
    d, meta = build_input_pool(io, {"kind": "dataset", "path": str(assets["eval"]), "pool_batches": 3, "seed": 0}, 8, 1 << 30)
    assert len(d) == 3 and meta["synthetic_dataset"] is True and d[0]["input"].shape == (8, 1, 28, 28)


def test_run_benchmark_aggregates_and_compares_to_baseline(registered, assets):
    ctx, rec = registered
    res = run_benchmark(_variants(ctx, rec, assets), CFG, isolate=False)
    base, q = res["variants"][rec["id"]], res["variants"]["q1"]
    assert base["status"] == q["status"] == "completed" and base["latency"]["n"] == 75 and base["latency"]["rounds"] == 3
    assert base["median_ms"] > 0 and base["throughput_sps"] == pytest.approx(1000.0 / base["median_ms"])
    assert base["p95_ms"] is not None and base["p95_ms"] >= base["median_ms"]      # 75 samples are enough for P95
    cmp_ = res["comparisons"]["q1"]
    assert cmp_["latency_improvement_pct"] == pytest.approx((base["median_ms"] - q["median_ms"]) / base["median_ms"] * 100)
    assert cmp_["size_reduction_pct"] > 50 and cmp_["speedup_x"] == pytest.approx(base["median_ms"] / q["median_ms"])
    assert len(base["rounds_ms"]) == 3 and len(base["rounds_ms"][0]) == 25
    assert any("fresh worker process" in p for p in PROTOCOL) and res["protocol"] == PROTOCOL


def test_failed_model_is_recorded_as_failed_never_as_zero_latency(registered, assets, tmp_path):
    ctx, rec = registered
    broken = tmp_path / "broken.onnx"
    broken.write_bytes(b"garbage")
    vs = _variants(ctx, rec, assets, with_int8=False) + [{"variant_id": "bad", "label": "Broken", "path": str(broken), "is_baseline": False, "size_bytes": 7}]
    res = run_benchmark(vs, {**CFG, "rounds": 2}, isolate=False)
    bad = res["variants"]["bad"]
    assert bad["status"] == "failed" and bad["median_ms"] is None and bad["throughput_sps"] is None and bad["latency"] is None
    assert len(bad["errors"]) == 2 and res["comparisons"]["bad"]["latency_improvement_pct"] is None
    assert res["variants"][rec["id"]]["status"] == "completed"


def test_benchmark_requires_exactly_one_baseline(registered, assets):
    ctx, rec = registered
    vs = _variants(ctx, rec, assets, with_int8=False)
    with pytest.raises(ValueError):
        run_benchmark([{**vs[0], "is_baseline": False}], CFG, isolate=False)
    with pytest.raises(ValueError):
        run_benchmark([], CFG, isolate=False)


def test_benchmark_in_isolated_worker_process(registered, assets, monkeypatch):
    """Exercises the real subprocess path (JSON request/result files, progress protocol)."""
    ctx, rec = registered
    seen = []
    res = run_benchmark(_variants(ctx, rec, assets, with_int8=False), {**CFG, "rounds": 1, "iterations": 10}, progress=lambda f, m: seen.append(m), isolate=True)
    assert res["variants"][rec["id"]]["status"] == "completed" and seen


def test_worker_timeout_and_crash_are_reported(assets):
    r = run_task("benchmark_round", {"model_path": str(assets["model"]), "warmup": 0, "iterations": 10_000_000, "batch_size": 1,
                                     "input_source": {"kind": "synthetic"}}, timeout_s=3, isolate=True)
    assert not r.ok and r.timed_out and "time limit" in r.error
    r2 = run_task("no_such_task", {}, isolate=True)
    assert not r2.ok and r2.error_type == "KeyError"


# ---------------------------------------------------------------------------------- accuracy ----

def test_accuracy_is_computed_from_real_labels_and_compared_pairwise(registered, assets, tmp_path):
    ctx, rec = registered
    acc = evaluate_variants(_variants(ctx, rec, assets), str(assets["eval"]), {"eval_batch_size": 50, "max_dataset_bytes": 1 << 30}, tmp_path, isolate=False)
    b, q = acc["variants"][rec["id"]], acc["variants"]["q1"]
    assert acc["available"] and b["n_evaluated"] == q["n_evaluated"] == 160 and b["dataset_id"] == q["dataset_id"]
    # independent recomputation with plain ONNX Runtime + NumPy
    from core.datasets import PreprocessConfig, open_dataset
    ds = open_dataset(assets["eval"], 1 << 30)
    x = np.concatenate([f["input"] for f, _ in ds.feeds([{"name": "input"}], PreprocessConfig(28, 28, 1), 160)])
    ref = ort_top1(rec["file_path"], x, ds.labels())
    assert b["top1"] == pytest.approx(ref)
    assert b["top1"] > 0.5                                                      # a trained net beats 12.5 % chance
    assert q["comparable"] and q["top1_delta_abs"] == pytest.approx(q["top1"] - b["top1"])
    assert q["regressions"] >= 0 and q["improvements"] >= 0 and q["output_deviation"]["cosine_similarity"] > 0.95
    assert q["top1_ci95"][0] <= q["top1"] <= q["top1_ci95"][1]


def ort_top1(path, x, labels):
    import onnxruntime as ort
    out = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    return float((out.argmax(1) == labels).mean())


def test_accuracy_unavailable_without_labels_or_with_bad_label_mapping(registered, assets, tmp_path):
    ctx, rec = registered
    vs = _variants(ctx, rec, assets, with_int8=False)
    nolabel = evaluate_variants(vs, str(assets["unlabelled"]), {"max_dataset_bytes": 1 << 30}, tmp_path, isolate=False)
    assert nolabel["available"] is False and "no labels" in nolabel["variants"][rec["id"]]["reason"]
    assert nolabel["variants"][rec["id"]]["top1"] is None                           # never a fabricated number
    bad = tmp_path / "bad_labels.npz"
    from core.sample_models import make_shapes_dataset
    xs, ys = make_shapes_dataset(5, 1)
    np.savez(bad, images=xs, labels=ys + 100)
    res = evaluate_variants(vs, str(bad), {"max_dataset_bytes": 1 << 30}, tmp_path, isolate=False)
    assert res["available"] is False and "label mapping" in res["variants"][rec["id"]]["reason"]


def test_npz_with_pickled_objects_is_rejected(tmp_path):
    from core.datasets import open_dataset
    from utils.validation import ValidationError
    p = tmp_path / "evil.npz"
    np.savez(p, images=np.array([{"a": 1}, {"b": 2}], dtype=object))
    with pytest.raises(ValidationError):
        open_dataset(p, 1 << 30)
