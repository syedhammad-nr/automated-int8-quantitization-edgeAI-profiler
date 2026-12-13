"""Quantization: configuration validation, real dynamic/static quantization, artifact validation, coverage analysis."""
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest

from core.calibration import make_calibration_reader, validate_calibration
from core.datasets import PreprocessConfig, open_dataset
from core.isolation import run_task
from core.quantization_engine import QuantConfig, QuantizationError, quantize_model, supported_op_types, validate_config
from utils.validation import ValidationError

BIG = 1 << 30


def _q(ctx, rec, cfg: QuantConfig, tag="t"):
    out = ctx.artifacts.quantized_output_path(rec["name"], tag)
    res = run_task("quantize", {"input_path": rec["file_path"], "output_path": str(out), "config": cfg.to_dict(),
                                "info_path": str(ctx.artifacts.metadata_path(rec["id"]))}, isolate=False)
    return out, res


def _static(assets, **kw):
    return QuantConfig(method="static", calibration_dataset=str(assets["calib"]), calibration_samples=40, **kw)


# ---------------------------------------------------------------------------------- validation ----

def test_registry_support_matches_onnxruntime():
    assert "Conv" in supported_op_types("dynamic") and "Gemm" in supported_op_types("dynamic")
    assert "Conv" in supported_op_types("static", "QDQ") and "Softmax" not in supported_op_types("static", "QDQ")
    assert "Softmax" in supported_op_types("static", "QOperator")


def test_validate_config_rejects_bad_choices(registered):
    ctx, rec = registered
    info = ctx.library.full_info(rec["id"])
    cases = [
        (QuantConfig(method="static"), "calibration dataset"),                                       # static without data
        (QuantConfig(method="magic"), "Unknown quantisation method"),
        (QuantConfig(method="dynamic", weight_type="QFLOAT8E4M3FN"), "Weight type"),
        (QuantConfig(method="dynamic", op_types_to_quantize=["Softmax"]), "cannot be quantised"),
        (QuantConfig(method="dynamic", nodes_to_exclude=["no_such_node"]), "not found in the model"),
        (QuantConfig(method="static", calibration_dataset="x", calibration_method="Percentile", percentile=10), "Percentile"),
    ]
    for cfg, needle in cases:
        errs = validate_config(cfg, info)["errors"]
        assert any(needle in e for e in errs), (needle, errs)
    ok = validate_config(QuantConfig(method="dynamic"), info)
    assert ok["errors"] == []


def test_validate_config_warns_about_known_pitfalls(registered):
    ctx, rec = registered
    info = ctx.library.full_info(rec["id"])
    w = validate_config(QuantConfig(method="dynamic"), info)["warnings"]
    assert any("ConvInteger" in x for x in w)                               # dynamic Conv can be slower
    w2 = validate_config(QuantConfig(method="static", quant_format="QOperator", activation_type="QInt8", calibration_dataset="x"), info)["warnings"]
    assert any("slower" in x for x in w2)


def test_already_quantized_model_cannot_be_quantized_again(registered, assets):
    ctx, rec = registered
    out, res = _q(ctx, rec, QuantConfig(method="dynamic"))
    assert res.ok
    q_info = ctx.library
    from core.model_inspector import inspect_model
    info = inspect_model(out)
    errs = validate_config(QuantConfig(method="dynamic"), info)["errors"]
    assert any("already contains quantisation" in e for e in errs)


# ------------------------------------------------------------------------------------ dynamic ----

def test_dynamic_quantization_creates_real_int8_model(registered):
    ctx, rec = registered
    out, res = _q(ctx, rec, QuantConfig(method="dynamic", weight_type="QUInt8"), "dyn")
    assert res.ok, res.error
    d = res.data
    ops = Counter(n.op_type for n in onnx.load(str(out)).graph.node)
    assert ops["ConvInteger"] == 3 and ops["MatMulInteger"] == 1          # genuine integer operators were written
    assert ops["DynamicQuantizeLinear"] >= 1
    assert d["size_bytes"] == out.stat().st_size < d["baseline_size_bytes"]
    assert d["size_reduction_pct"] == pytest.approx((1 - d["size_bytes"] / d["baseline_size_bytes"]) * 100)
    v = d["validation"]
    assert v["checker_passed"] and v["session_created"] and v["io_compatible"] and v["inference_ok"] and v["outputs_finite"]
    assert d["analysis"]["counts"]["quantized"] == 4                        # 3 Conv + Gemm (via MatMul rewrite)
    assert d["optimized_graph"]["integer_kernel_count"] >= 4


def test_dynamic_quantization_output_runs_and_stays_close_to_fp32(registered, assets):
    ctx, rec = registered
    out, res = _q(ctx, rec, QuantConfig(method="dynamic", weight_type="QUInt8"), "dyn2")
    assert res.ok
    ds = open_dataset(assets["eval"], BIG)
    feed, labels = next(iter(ds.feeds([{"name": "input"}], PreprocessConfig(28, 28, 1), 64, limit=64)))
    fp = ort.InferenceSession(rec["file_path"], providers=["CPUExecutionProvider"]).run(None, feed)[0]
    q8 = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, feed)[0]
    assert fp.shape == q8.shape == (64, 8)
    assert (fp.argmax(1) == q8.argmax(1)).mean() > 0.9
    assert np.isfinite(q8).all()


def test_exclusion_keeps_node_in_fp32(registered):
    ctx, rec = registered
    cfg = QuantConfig(method="dynamic", weight_type="QUInt8", nodes_to_exclude=["conv1"])
    out, res = _q(ctx, rec, cfg, "excl")
    assert res.ok, res.error
    rows = {r["name"]: r for r in res.data["analysis"]["rows"]}
    assert rows["conv1"]["status"] == "excluded"
    assert rows["conv2"]["status"] == "quantized"
    ops = Counter(n.op_type for n in onnx.load(str(out)).graph.node)
    assert ops["ConvInteger"] == 2 and ops["Conv"] == 1                       # conv1 stayed floating point


# ------------------------------------------------------------------------------------- static ----

def test_static_qdq_quantization_with_calibration(registered, assets):
    ctx, rec = registered
    out, res = _q(ctx, rec, _static(assets, quant_format="QDQ"), "qdq")
    assert res.ok, res.error
    d = res.data
    ops = Counter(n.op_type for n in onnx.load(str(out)).graph.node)
    assert ops["QuantizeLinear"] >= 1 and ops["DequantizeLinear"] >= 3 and ops["Conv"] == 3  # QDQ keeps float Conv between Q/DQ
    assert d["calibration"]["samples_used"] == 40 and d["calibration"]["dataset"]["synthetic"] is True
    cov = d["analysis"]
    assert cov["counts"]["folded"] == 3                                        # the three Relu nodes are folded into ranges
    assert cov["coverage_pct"] == pytest.approx(100.0)
    assert cov["quantized_graph"]["weights_quantized"] and cov["quantized_graph"]["has_qdq_nodes"]
    # QDQ nodes alone are not claimed as integer execution: that evidence comes from the optimised graph
    assert d["optimized_graph"]["integer_kernel_ops"].get("QLinearConv") == 3
    wrow = next(r for r in cov["rows"] if r["name"] == "conv2")
    assert wrow["weight"]["dtype"] == "INT8" and wrow["weight"]["per_channel"] is False


def test_static_qoperator_per_channel_entropy(registered, assets):
    ctx, rec = registered
    out, res = _q(ctx, rec, _static(assets, quant_format="QOperator", per_channel=True, calibration_method="Entropy"), "qop")
    assert res.ok, res.error
    ops = Counter(n.op_type for n in onnx.load(str(out)).graph.node)
    assert ops["QLinearConv"] == 3 and ops["QGemm"] == 1
    row = next(r for r in res.data["analysis"]["rows"] if r["name"] == "conv1")
    assert row["status"] == "quantized" and row["weight"]["per_channel"] is True and row["weight"]["channels"] == 8


def test_percentile_calibration_runs(registered, assets):
    ctx, rec = registered
    out, res = _q(ctx, rec, _static(assets, calibration_method="Percentile", percentile=99.9), "pct")
    assert res.ok, res.error


def test_failed_quantization_preserves_original_and_reports_real_error(registered, assets):
    ctx, rec = registered
    before = Path(rec["file_path"]).read_bytes()
    cfg = QuantConfig(method="static", calibration_dataset=str(assets["wrong_size"]), calibration_samples=4)
    out, res = _q(ctx, rec, cfg, "bad")
    assert not res.ok and ("float arrays are not resized" in res.error or "not compatible" in res.error)
    assert not out.exists()                                                     # no half-written artifact is left behind
    assert Path(rec["file_path"]).read_bytes() == before                        # original untouched
    q = ctx.library.record_quantization(rec, cfg.to_dict(), None, res.error)
    stored = ctx.repo.list_quantizations(baseline_id=rec["id"])[0]
    assert stored["status"] == "failed" and stored["variant_id"] is None and stored["error"] == res.error


def test_static_requires_a_calibration_dataset(registered):
    ctx, rec = registered
    out, res = _q(ctx, rec, QuantConfig(method="static"), "nodata")
    assert not res.ok and "calibration dataset" in res.error and not out.exists()


# ------------------------------------------------------------------------ calibration reader ----

def test_calibration_reader_is_a_real_ort_reader_with_correct_shapes(assets):
    from onnxruntime.quantization import CalibrationDataReader
    ds = open_dataset(assets["calib"], BIG)
    inputs = [{"name": "input", "dtype": "FLOAT", "shape": ["N", 1, 28, 28]}]
    reader = make_calibration_reader(ds, inputs, PreprocessConfig(28, 28, 1), n_samples=10, batch_size=4)
    assert isinstance(reader, CalibrationDataReader) and len(reader) == 3
    shapes = []
    while (b := reader.get_next()) is not None:
        assert b["input"].dtype == np.float32 and 0.0 <= b["input"].min() and b["input"].max() <= 1.0
        shapes.append(b["input"].shape)
    assert shapes == [(4, 1, 28, 28), (4, 1, 28, 28), (2, 1, 28, 28)]
    reader.rewind()
    assert reader.get_next()["input"].shape[0] == 4


def test_validate_calibration_reports_incompatibilities(assets):
    inputs = [{"name": "input", "dtype": "FLOAT", "shape": ["N", 1, 28, 28]}]
    ok = validate_calibration(open_dataset(assets["calib"], BIG), inputs, PreprocessConfig(28, 28, 1), 50, 1)
    assert ok["ok"] and ok["first_batch_shapes"] == {"input": [1, 1, 28, 28]}
    fixed = [{"name": "input", "dtype": "FLOAT", "shape": [1, 1, 28, 28]}]
    bad = validate_calibration(open_dataset(assets["calib"], BIG), fixed, PreprocessConfig(28, 28, 1), 50, 8)
    assert not bad["ok"] and "fixed batch" in bad["errors"][0]
    few = validate_calibration(open_dataset(assets["calib"], BIG), inputs, PreprocessConfig(28, 28, 1), 500, 1)
    assert few["ok"] and any("fewer than the requested" in w for w in few["warnings"]) and few["n_used"] == 80
    wrong = validate_calibration(open_dataset(assets["wrong_size"], BIG), inputs, PreprocessConfig(28, 28, 1), 4, 1)
    assert not wrong["ok"]
