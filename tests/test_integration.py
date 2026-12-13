"""End-to-end flow: register -> quantize -> evaluate -> benchmark -> persist -> recommend -> export, with real files."""
import csv
import io
import json
import zipfile
from pathlib import Path

import pytest

from core.hardware_detector import TARGET_PROFILES, assess_edge_readiness, detect_hardware
from core.isolation import run_task
from core.quantization_engine import QuantConfig
from core.recommendation_engine import Constraints
from core.report_generator import ReportGenerator
from utils.validation import ValidationError

FAST = {"rounds": 3, "iterations": 25, "warmup": 3, "profile_runtime": True, "profile_runs": 10}


def _make_variants(ctx, rec, assets):
    ids = []
    for cfg in (QuantConfig(method="static", calibration_dataset=str(assets["calib"]), calibration_samples=40),
                QuantConfig(method="dynamic", weight_type="QUInt8")):
        out = ctx.artifacts.quantized_output_path(rec["name"], cfg.method)
        r = run_task("quantize", {"input_path": rec["file_path"], "output_path": str(out), "config": cfg.to_dict(),
                                  "info_path": str(ctx.artifacts.metadata_path(rec["id"]))}, isolate=False)
        assert r.ok, r.error
        ids.append(ctx.library.record_quantization(rec, cfg.to_dict(), r.data, None)["variant_id"])
    return ids


@pytest.fixture
def finished(registered, assets):
    ctx, rec = registered
    vids = _make_variants(ctx, rec, assets)
    eid = ctx.experiments.run_experiment(name="it", baseline_id=rec["id"], variant_ids=vids,
                                         config={**FAST, "accuracy": {"enabled": True, "dataset_path": str(assets["eval"])}})
    return ctx, rec, vids, eid


def test_full_pipeline_produces_a_completed_experiment_with_real_numbers(finished):
    ctx, rec, vids, eid = finished
    exp = ctx.repo.get_experiment(eid)
    assert exp["status"] == "completed" and exp["errors"] == []
    assert exp["model_hash"] == rec["sha256"] and exp["environment"]["onnxruntime"] and exp["config"]["rounds"] == 3
    rows = ctx.repo.get_experiment_variants(eid)
    assert len(rows) == 3 and sum(r["is_baseline"] for r in rows) == 1
    base = next(r for r in rows if r["is_baseline"])
    for r in rows:
        assert r["status"] == "completed" and r["median_ms"] > 0 and r["throughput_sps"] > 0 and r["top1"] is not None
        if not r["is_baseline"]:
            assert r["size_reduction_pct"] == pytest.approx((1 - r["size_bytes"] / base["size_bytes"]) * 100)
            assert r["latency_improvement_pct"] == pytest.approx((base["median_ms"] - r["median_ms"]) / base["median_ms"] * 100)
    assert exp["accuracy"]["available"] and exp["accuracy"]["dataset"]["synthetic"] is True
    assert any("SYNTHETIC" in w for w in exp["warnings"])                           # sample data is labelled as such
    assert set(exp["results"]["profiles"]) == {rec["id"], *vids}                      # real ORT profiler output, not estimates
    assert exp["recommendation"]["ranking"]


def test_stats_reflect_only_stored_results(finished):
    ctx, rec, vids, eid = finished
    s = ctx.repo.dashboard_stats()
    assert s["models"] == 1 and s["quantizations_ok"] == 2 and s["experiments_completed"] == 1
    best = max(v["latency_improvement_pct"] for v in ctx.repo.get_experiment_variants(eid) if not v["is_baseline"])
    assert s["best_latency_improvement"] == pytest.approx(best)
    assert s["latest_experiment"]["id"] == eid


def test_exports_agree_with_the_database(finished):
    ctx, rec, vids, eid = finished
    gen = ReportGenerator(ctx.settings, ctx.repo, ctx.artifacts)
    rows = list(csv.DictReader(io.StringIO(gen.metrics_csv(eid))))
    db = {v["label"]: v for v in ctx.repo.get_experiment_variants(eid)}
    assert {r["variant"] for r in rows} == set(db)
    for r in rows:
        d = db[r["variant"]]
        assert float(r["median_ms"]) == pytest.approx(d["median_ms"]) and int(r["size_bytes"]) == d["size_bytes"]
        assert float(r["top1_accuracy"]) == pytest.approx(d["top1"])
    meta = json.loads(gen.experiment_json(eid))
    assert meta["id"] == eid and meta["status"] == "completed" and len(meta["variants"]) == 3
    ops = list(csv.DictReader(io.StringIO(gen.operators_csv(eid))))
    kinds = {o["kind"] for o in ops}
    assert kinds == {"static-graph", "runtime-kernel"} and any(o["status_or_provider"] == "quantized" for o in ops)


def test_pdf_report_contains_real_experiment_data(finished, monkeypatch):
    import reportlab.rl_config as rl
    monkeypatch.setattr(rl, "pageCompression", 0)                                     # make text searchable in the raw PDF
    ctx, rec, vids, eid = finished
    gen = ReportGenerator(ctx.settings, ctx.repo, ctx.artifacts)
    pdf = gen.build_pdf(eid)
    raw = pdf.read_bytes()
    assert raw.startswith(b"%PDF") and raw.count(b"/Type /Page\n") + raw.count(b"/Type /Page ") >= 3
    base = next(v for v in ctx.repo.get_experiment_variants(eid) if v["is_baseline"])
    for needle in (eid, rec["sha256"][:16], "Reproducibility", "Benchmark methodology", "measured locally, not on a physical edge device", f"{base['median_ms']:.3f} ms"):
        assert needle.encode() in raw, needle
    assert pdf.parent == ctx.settings.reports_dir.resolve() or pdf.parent == ctx.settings.reports_dir


def test_bundle_excludes_models_unless_selected(finished):
    ctx, rec, vids, eid = finished
    gen = ReportGenerator(ctx.settings, ctx.repo, ctx.artifacts)
    plain = zipfile.ZipFile(gen.build_bundle(eid)).namelist()
    assert {"experiment.json", "benchmark_metrics.csv", "operators.csv", "README.txt"} <= set(plain) and any(n.endswith(".pdf") for n in plain)
    assert not any(n.endswith(".onnx") or n.endswith(".npz") for n in plain)         # no models or datasets unless asked
    chosen = ctx.repo.get_model(vids[0])["file_path"]
    withm = zipfile.ZipFile(gen.build_bundle(eid, include_models=[chosen])).namelist()
    assert [n for n in withm if n.endswith(".onnx")] == [f"models/{Path(chosen).name}"]


def test_recommendation_for_stored_experiment_honours_constraints(finished):
    ctx, rec, vids, eid = finished
    free = ctx.experiments.recommendation_for(eid, Constraints())
    assert free["verdict"] == "no_constraints" and {r["category"] for r in free["recommendations"]} >= {"best_overall", "fastest", "smallest", "most_accurate"}
    tight = ctx.experiments.recommendation_for(eid, Constraints(max_size_mb=0.0001))
    assert tight["verdict"] == "constraints_not_satisfied"


def test_rerun_and_compare_experiments(finished):
    ctx, rec, vids, eid = finished
    new_id = ctx.experiments.rerun(eid)
    assert new_id != eid and ctx.repo.get_experiment(new_id)["rerun_of"] == eid
    cmp_ = ctx.experiments.compare([eid, new_id])
    assert len(cmp_["rows"]) == 6 and cmp_["compatible"] is True and cmp_["warnings"] == []
    with pytest.raises(ValidationError):
        ctx.experiments.compare([eid])


def test_deleting_an_experiment_keeps_models_and_artifacts(finished):
    ctx, rec, vids, eid = finished
    paths = [ctx.repo.get_model(v)["file_path"] for v in vids] + [rec["file_path"]]
    assert ctx.experiments.delete(eid)
    assert ctx.repo.get_experiment(eid) is None and all(Path(p).exists() for p in paths)


def test_experiment_with_missing_model_file_is_refused_not_faked(finished):
    ctx, rec, vids, eid = finished
    Path(ctx.repo.get_model(vids[0])["file_path"]).unlink()
    with pytest.raises(ValidationError, match="missing on disk"):
        ctx.experiments.run_experiment(name=None, baseline_id=rec["id"], variant_ids=vids, config=FAST)
    assert len(ctx.repo.list_experiments()) == 1                                       # nothing half-recorded


def test_failed_experiment_is_kept_for_diagnostics(registered, assets, monkeypatch):
    ctx, rec = registered
    from core import experiment_manager as em
    def boom(*a, **k):
        raise RuntimeError("synthetic failure")
    monkeypatch.setattr(em, "run_benchmark", boom)
    eid = ctx.experiments.run_experiment(name="x", baseline_id=rec["id"], variant_ids=[], config=FAST)
    exp = ctx.repo.get_experiment(eid)
    assert exp["status"] == "failed" and any("synthetic failure" in e for e in exp["errors"]) and exp["results"] is None
    assert ctx.repo.dashboard_stats()["best_latency_improvement"] is None              # a failed run never contributes a metric
    with pytest.raises(ValidationError):
        ReportGenerator(ctx.settings, ctx.repo, ctx.artifacts).build_pdf(eid)


def test_remove_quantization_deletes_variant_file_but_not_baseline(finished):
    ctx, rec, vids, eid = finished
    q = ctx.repo.get_quantization_for_variant(vids[0])
    vp = Path(ctx.repo.get_model(vids[0])["file_path"])
    out = ctx.library.remove_quantization(q["id"])
    assert out["removed"] and not vp.exists() and Path(rec["file_path"]).exists()
    assert ctx.repo.get_model(vids[0]) is None and ctx.repo.get_quantization(q["id"]) is None


def test_duplicate_registration_is_deduplicated_by_hash(registered, assets):
    ctx, rec = registered
    again, created = ctx.library.register_path(assets["model"], source="local")
    assert not created and again["id"] == rec["id"] and len(ctx.library.baselines()) == 1


def test_sample_assets_generate_valid_model_and_labelled_data(home):
    """The documented 'Load sample model' flow, at reduced training size."""
    from core.context import AppContext
    from core.sample_models import ensure_sample_assets
    ctx = AppContext.create()
    manifest = ensure_sample_assets(ctx.settings.samples_dir, ctx.settings.calibration_dir, width=1, epochs=1)
    assert manifest["synthetic"] is True and manifest["eval_samples"] == 1000 and manifest["calibration_samples"] == 200
    rec, created = ctx.library.register_path(ctx.settings.samples_dir / manifest["model_file"], source="sample", is_sample=True)
    assert created and rec["validation"]["status"] in ("valid", "warnings") and rec["info"]["op_histogram"]["Conv"] == 3
    again = ensure_sample_assets(ctx.settings.samples_dir, ctx.settings.calibration_dir)       # second call re-uses the files
    assert again == manifest


def test_empty_application_state_is_honest(ctx):
    s = ctx.repo.dashboard_stats()
    assert s["models"] == 0 and s["best_latency_improvement"] is None and s["latest_experiment"] is None
    assert ctx.library.baselines() == [] and ctx.repo.list_experiments() == []
    with pytest.raises(ValidationError):
        ReportGenerator(ctx.settings, ctx.repo, ctx.artifacts).build_pdf("exp_nope")


def test_edge_assessment_is_labelled_and_never_claims_device_validation():
    p = TARGET_PROFILES["constrained"]
    a = assess_edge_readiness(p, model_size_bytes=100 * 1024 * 1024, activation_estimate_bytes=300 * 1024 * 1024, measured_peak_rss_mb=900.0,
                              measured_rss_increase_mb=500.0, uses_contrib_ops=True, has_dynamic_inputs=False, usable_fraction=0.6,
                              latency_ms=5.0, latency_limit_ms=None)
    assert a["verdict"] == "does_not_fit" and a["budget_mb"] == pytest.approx(512 * 0.6)
    phys = next(c for c in a["checklist"] if c["item"].startswith("Physical"))
    assert phys["status"] == "pending" and "NOT VERIFIED" in phys["detail"]
    assert any(c["status"] == "warn" and "contrib" in c["detail"] for c in a["checklist"])
    small = assess_edge_readiness(TARGET_PROFILES["x86_64"], model_size_bytes=1 << 20, activation_estimate_bytes=1 << 20, measured_peak_rss_mb=70.0,
                                  measured_rss_increase_mb=5.0, uses_contrib_ops=False, has_dynamic_inputs=False, usable_fraction=0.6,
                                  latency_ms=2.0, latency_limit_ms=1.0)
    assert small["verdict"] == "likely_fits" and any(c["item"].startswith("Latency") and c["status"] == "fail" for c in small["checklist"])


def test_hardware_detection_reports_only_queryable_facts():
    hw = detect_hardware()
    assert hw["logical_cpus"] >= 1 and hw["ram_total_bytes"] > 0 and "CPUExecutionProvider" in hw["providers"]
    assert all(v in (True, False, None) for v in hw["isa"].values())                    # unknown stays None, never guessed
