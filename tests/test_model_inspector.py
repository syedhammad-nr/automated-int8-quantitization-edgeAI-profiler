"""Model metadata extraction and validation against real ONNX files."""
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from core.model_inspector import estimate_peak_activation_bytes, inspect_model
from core.model_validator import check_external_data_safe, validate_model
from utils.validation import sha256_file

BIG = 1 << 30


def test_inspect_extracts_real_graph_metadata(assets):
    info = inspect_model(assets["model"])
    assert info["format"] == "ONNX" and info["opset"] == 13
    assert info["node_count"] == 11
    assert info["op_histogram"] == {"Conv": 3, "Relu": 3, "MaxPool": 2, "GlobalAveragePool": 1, "Flatten": 1, "Gemm": 1}
    assert info["inputs"] == [{"name": "input", "kind": "tensor", "dtype": "FLOAT", "shape": ["N", 1, 28, 28], "dynamic_dims": [0]}]
    assert info["outputs"][0]["shape"] == ["N", 8]
    assert info["has_dynamic_inputs"] is True
    assert info["sha256"] == sha256_file(assets["model"])           # reproducibility hash is the file hash
    assert info["size_bytes"] == Path(assets["model"]).stat().st_size
    assert info["already_quantized"] is False and info["all_float_weights"] is True


def test_parameter_count_equals_sum_of_initializer_elements(assets):
    info = inspect_model(assets["model"])
    model = onnx.load(str(assets["model"]))
    expected = sum(int(np.prod(numpy_helper.to_array(i).shape)) for i in model.graph.initializer)
    assert info["parameter_count"] == expected > 0
    assert info["initializer_count"] == len(model.graph.initializer)
    assert info["weight_dtype_elements"] == {"FLOAT": expected}


def test_architecture_name_is_never_invented(assets):
    info = inspect_model(assets["model"])
    # graph name comes from the file; unknown producers stay None
    assert info["graph_name"] == "shapes_cnn"
    bare = helper.make_model(helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
                                               [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])]))
    p = Path(assets["dir"]) / "bare.onnx"
    onnx.save(bare, str(p))
    info2 = inspect_model(p)
    assert info2["graph_name"] is None and info2["parameter_count"] == 0
    assert any("no name" in w for w in info2["warnings"])           # unnamed node warning
    assert info2["nodes"][0]["synthetic_name"] is True


def test_already_quantized_model_is_flagged(registered, assets):
    ctx, rec = registered
    from core.isolation import run_task
    from core.quantization_engine import QuantConfig
    out = ctx.artifacts.quantized_output_path("m.onnx", "dyn")
    r = run_task("quantize", {"input_path": rec["file_path"], "output_path": str(out), "config": QuantConfig(method="dynamic").to_dict(),
                              "info_path": str(ctx.artifacts.metadata_path(rec["id"]))}, isolate=False)
    assert r.ok, r.error
    info = inspect_model(out)
    assert info["already_quantized"] is True and "DynamicQuantizeLinear" in info["quant_ops_present"]


def test_validator_accepts_good_model_and_reports_runtime_load(assets):
    rep = validate_model(assets["model"], BIG)
    assert rep["status"] in ("valid", "warnings")
    assert rep["parsed"] and rep["checker_passed"] and rep["ort_loadable"] is True


def test_validator_rejects_garbage_file(tmp_path):
    bad = tmp_path / "broken.onnx"
    bad.write_bytes(b"this is definitely not a protobuf \x00\x01\x02" * 10)
    rep = validate_model(bad, BIG)
    assert rep["status"] == "invalid"
    assert any(i["code"] in ("parse", "checker") for i in rep["issues"])


def test_validator_rejects_wrong_extension_empty_and_oversize(tmp_path, assets):
    txt = tmp_path / "model.txt"
    txt.write_bytes(b"x")
    assert validate_model(txt, BIG)["status"] == "invalid"
    empty = tmp_path / "e.onnx"
    empty.write_bytes(b"")
    assert any("empty" in i["message"].lower() for i in validate_model(empty, BIG)["issues"])
    rep = validate_model(assets["model"], 100)                      # limit far below the file size
    assert rep["status"] == "invalid" and any("exceeds" in i["message"] for i in rep["issues"])


def test_validator_rejects_missing_file(tmp_path):
    assert validate_model(tmp_path / "nope.onnx", BIG)["status"] == "invalid"


def test_external_data_path_traversal_is_rejected(tmp_path):
    w = numpy_helper.from_array(np.ones((2, 2), dtype=np.float32), "w")
    w.data_location = TensorProto.EXTERNAL
    for k, v in (("location", "../../secret.bin"), ("offset", "0"), ("length", "16")):
        e = w.external_data.add()
        e.key, e.value = k, v
    g = helper.make_graph([helper.make_node("Identity", ["w"], ["y"])], "g", [], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])], initializer=[w])
    model = helper.make_model(g)
    problems = check_external_data_safe(model, tmp_path)
    assert problems and "unsafe" in problems[0]
    p = tmp_path / "evil.onnx"
    p.write_bytes(model.SerializeToString())
    rep = validate_model(p, BIG)
    assert rep["status"] == "invalid" and any(i["code"] == "external-data" for i in rep["issues"])


def test_activation_estimate_is_a_labelled_lower_bound(assets):
    info = inspect_model(assets["model"])
    est = estimate_peak_activation_bytes(info)
    # dynamic batch dimension "N" makes shapes non-static, so the estimate must NOT pretend to know them
    assert est["peak_bytes"] is None or est["known_nodes"] < est["total_nodes"]
    static = dict(info)
    static["tensors"] = {k: ({**v, "shape": [1 if (isinstance(d, str)) else d for d in v["shape"]]} if v.get("shape") else v) for k, v in info["tensors"].items()}
    est2 = estimate_peak_activation_bytes(static)
    assert est2["peak_bytes"] and est2["known_nodes"] == est2["total_nodes"]
    assert "lower-bound" in est2["note"].lower()
