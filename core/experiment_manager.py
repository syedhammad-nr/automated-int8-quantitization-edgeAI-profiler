"""Runs and manages experiments (accuracy + benchmark + profiling) and their history.

An experiment is only marked ``completed`` when the baseline and every selected variant produced all
requested benchmark rounds. Anything less is stored as ``incomplete`` or ``failed`` - never as a
zero-latency success.
"""
from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any, Callable

from config.settings import AppSettings
from core.accuracy_evaluator import evaluate_variants
from core.benchmark_engine import run_benchmark
from core.hardware_detector import detect_hardware
from core.isolation import run_task
from core.logging_config import get_logger
from core.model_loader import ModelLibrary
from core.recommendation_engine import Constraints, candidates_from_experiment, recommend
from database.repository import Repository
from utils import metrics
from utils.formatting import now_iso
from utils.serialization import to_jsonable
from utils.validation import ValidationError

log = get_logger("experiments")
ProgressFn = Callable[[float, str], None]


def compare_io(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Compare input/output signatures of two inspected models (names, dtypes, shapes)."""
    problems: list[str] = []
    for kind in ("inputs", "outputs"):
        la, lb = a.get(kind, []), b.get(kind, [])
        if [(x["name"], x["dtype"]) for x in la] != [(x["name"], x["dtype"]) for x in lb]:
            problems.append(f"{kind[:-1].capitalize()} names/dtypes differ between '{a.get('name')}' and '{b.get('name')}'.")
        elif [x["shape"] for x in la] != [x["shape"] for x in lb]:
            problems.append(f"{kind[:-1].capitalize()} shapes differ between '{a.get('name')}' and '{b.get('name')}'.")
    return problems


def default_config() -> dict[str, Any]:
    return {
        "provider": "CPUExecutionProvider", "threads": 1, "graph_opt": "all", "batch_size": 1,
        "warmup": 20, "iterations": 100, "rounds": 5,
        "input_source": {"kind": "synthetic", "seed": 0},
        "accuracy": {"enabled": False, "dataset_path": None, "preprocess": None, "limit": None, "eval_batch_size": 32},
        "profile_runtime": True, "profile_runs": 30, "pin_cpu": None, "raise_priority": True,
    }


class ExperimentManager:
    def __init__(self, settings: AppSettings, repo: Repository, library: ModelLibrary):
        self.s, self.repo, self.library = settings, repo, library

    # ------------------------------------------------------------------- running ----
    def run_experiment(self, *, name: str | None, baseline_id: str, variant_ids: list[str], config: dict[str, Any],
                       progress: ProgressFn | None = None, rerun_of: str | None = None) -> str:
        base = self.repo.get_model(baseline_id)
        if not base:
            raise ValidationError("Baseline model not found.")
        var_recs = [self.repo.get_model(v) for v in variant_ids]
        if any(v is None for v in var_recs):
            raise ValidationError("A selected quantised variant no longer exists.")
        records = [base] + var_recs  # type: ignore[operator]
        missing = [r["name"] for r in records if not Path(r["file_path"]).is_file()]
        if missing:
            raise ValidationError(f"Model file(s) missing on disk: {', '.join(missing)}. Re-register or re-create them.")
        for v in var_recs:
            probs = compare_io(base["info"], v["info"])  # type: ignore[index]
            if probs:
                raise ValidationError("Variant is not comparable with the baseline: " + " ".join(probs))

        cfg = default_config()
        for k, v in config.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k] = {**cfg[k], **v}
            else:
                cfg[k] = v
        if cfg["iterations"] < 1 or cfg["rounds"] < 1 or cfg["warmup"] < 0 or cfg["batch_size"] < 1:
            raise ValidationError("Warm-up must be >= 0; iterations, rounds and batch size must be >= 1.")

        variants_meta = []
        for r in records:
            q = self.repo.get_quantization_for_variant(r["id"]) if r["role"] == "quantized" else None
            label = "FP32 baseline" if r["role"] == "baseline" else (q["label"] if q and q.get("label") else r["name"])
            variants_meta.append({"variant_id": r["id"], "label": label, "path": r["file_path"],
                                  "is_baseline": r["role"] == "baseline", "size_bytes": r["size_bytes"],
                                  "sha256": r["sha256"], "name": r["name"],
                                  "quantization_config": (q or {}).get("config")})
        # disambiguate identical labels
        seen: dict[str, int] = {}
        for v in variants_meta:
            seen[v["label"]] = seen.get(v["label"], 0) + 1
            if seen[v["label"]] > 1:
                v["label"] = f"{v['label']} #{seen[v['label']]}"

        env = detect_hardware()
        snapshot = {**cfg, "variants": variants_meta, "baseline_name": base["name"],
                    "max_dataset_bytes": self.s.max_dataset_bytes}
        snapshot.pop("max_dataset_bytes")
        exp_id = self.repo.create_experiment(
            name=name, baseline_id=baseline_id, model_hash=base["sha256"], model_name=base["name"],
            is_sample=bool(base.get("is_sample")), config=snapshot, environment=env, rerun_of=rerun_of)
        warnings: list[str] = []
        errors: list[str] = []

        def prog(f: float, m: str) -> None:
            if progress:
                progress(min(1.0, max(0.0, f)), m)

        try:
            accuracy = None
            acc_cfg = cfg["accuracy"]
            work_dir = self.s.tmp_dir / f"acc_{exp_id}"
            if acc_cfg.get("enabled") and acc_cfg.get("dataset_path"):
                prog(0.02, "Evaluating accuracy…")
                accuracy = evaluate_variants(
                    variants_meta, acc_cfg["dataset_path"],
                    {"preprocess": acc_cfg.get("preprocess"), "eval_batch_size": acc_cfg.get("eval_batch_size", 32),
                     "eval_limit": acc_cfg.get("limit"), "provider": cfg["provider"], "threads": cfg["threads"],
                     "graph_opt": cfg["graph_opt"], "max_dataset_bytes": self.s.max_dataset_bytes},
                    work_dir, progress=lambda f, m: prog(0.02 + 0.28 * f, m))
                if not accuracy["available"]:
                    warnings.append("Accuracy unavailable: " + str(accuracy["variants"][baseline_id].get("reason")))
                if accuracy["dataset"] and accuracy["dataset"].get("synthetic"):
                    warnings.append("Accuracy was measured on a SYNTHETIC dataset; it demonstrates the workflow, not real-world accuracy.")
            else:
                warnings.append("Accuracy was not evaluated (no labelled dataset selected).")
            import shutil
            shutil.rmtree(work_dir, ignore_errors=True)

            bench_cfg = {k: cfg[k] for k in ("provider", "threads", "graph_opt", "batch_size", "warmup", "iterations", "rounds",
                                             "input_source", "pin_cpu", "raise_priority")}
            bench_cfg["max_dataset_bytes"] = self.s.max_dataset_bytes
            if bench_cfg["input_source"].get("kind") == "synthetic":
                warnings.append("Benchmark inputs are synthetic random tensors (valid for latency only).")
            results = run_benchmark(variants_meta, bench_cfg, progress=lambda f, m: prog(0.30 + 0.55 * f, m),
                                    timeout_s=self.s.worker_timeout_s)

            # optional graph + runtime profiling for each variant (evidence for layer analysis)
            results["profiles"], results["optimized_graphs"] = {}, {}
            if cfg.get("profile_runtime") and results["baseline_ok"]:
                for i, v in enumerate(variants_meta):
                    if results["variants"][v["variant_id"]]["status"] == "failed":
                        continue
                    prog(0.86 + 0.12 * i / len(variants_meta), f"Profiling operators · {v['label']}")
                    pr = run_task("profile_runtime", {
                        "model_path": v["path"], "threads": cfg["threads"], "provider": cfg["provider"],
                        "batch_size": cfg["batch_size"], "input_source": cfg["input_source"] if cfg["input_source"].get("kind") == "synthetic" else {"kind": "synthetic", "seed": 0},
                        "runs": cfg.get("profile_runs", 30), "graph_opt": cfg["graph_opt"]}, timeout_s=300)
                    if pr.ok:
                        d = pr.data or {}
                        d["kernel_rows"] = (d.get("kernel_rows") or [])[:200]
                        results["profiles"][v["variant_id"]] = d
                    else:
                        warnings.append(f"Runtime operator profiling failed for {v['label']}: {pr.error}")
                    og = run_task("optimized_graph", {"model_path": v["path"], "threads": cfg["threads"], "graph_opt": cfg["graph_opt"]}, timeout_s=120)
                    if og.ok:
                        results["optimized_graphs"][v["variant_id"]] = og.data
            for vid, e in results["variants"].items():
                for err in e["errors"]:
                    errors.append(f"{e['label']} round {err['round']}: {err['error']}")

            # attach accuracy + comparisons for the stored variant rows
            rows = []
            for vid, e in results["variants"].items():
                comp = results["comparisons"].get(vid, {})
                acc = (accuracy or {}).get("variants", {}).get(vid, {})
                rows.append({
                    "variant_id": vid, "label": e["label"], "is_baseline": e["is_baseline"], "status": e["status"],
                    "median_ms": e["median_ms"], "mean_ms": e["mean_ms"], "p95_ms": e["p95_ms"],
                    "throughput_sps": e["throughput_sps"], "size_bytes": e["size_bytes"],
                    "top1": acc.get("top1") if acc.get("available") else None, "peak_rss_mb": e["peak_rss_mb"],
                    "latency_improvement_pct": comp.get("latency_improvement_pct"),
                    "size_reduction_pct": comp.get("size_reduction_pct"),
                    "metrics": {"comparison": comp, "accuracy": acc, "rounds_completed": e["rounds_completed"]},
                })
            self.repo.save_variant_rows(exp_id, rows)

            statuses = {e["status"] for e in results["variants"].values()}
            base_status = results["variants"][baseline_id]["status"]
            if base_status == "failed":
                status = "failed"
            elif statuses == {"completed"}:
                status = "completed"
            else:
                status = "incomplete"
            rec = recommend(candidates_from_experiment(results, accuracy), Constraints(priority="balanced"))
            self.repo.update_experiment(
                exp_id, status=status, finished_at=now_iso(), results=to_jsonable(results), accuracy=to_jsonable(accuracy),
                warnings=warnings, errors=errors, recommendation=to_jsonable(rec),
                artifacts={"variants": [{"variant_id": v["variant_id"], "path": v["path"]} for v in variants_meta]})
            prog(1.0, "Experiment saved.")
            log.info("experiment %s finished with status %s", exp_id, status)
        except BaseException as exc:  # noqa: BLE001 - always persist the failure, then re-raise control-flow exits
            log.exception("experiment %s failed", exp_id)
            self.repo.update_experiment(exp_id, status="failed", finished_at=now_iso(),
                                        errors=errors + [f"{type(exc).__name__}: {exc}"],
                                        warnings=warnings, notes=traceback.format_exc()[-4000:])
            if not isinstance(exc, Exception):
                raise
        return exp_id

    # ------------------------------------------------------------------ querying ----
    def rerun(self, exp_id: str, progress: ProgressFn | None = None) -> str:
        exp = self.repo.get_experiment(exp_id)
        if not exp:
            raise ValidationError("Experiment not found.")
        cfg = exp["config"]
        variants = [v for v in cfg["variants"] if not v["is_baseline"]]
        return self.run_experiment(
            name=f"Re-run of {exp.get('name') or exp_id}", baseline_id=exp["baseline_id"],
            variant_ids=[v["variant_id"] for v in variants],
            config={k: v for k, v in cfg.items() if k in default_config()}, progress=progress, rerun_of=exp_id)

    def compare(self, exp_ids: list[str]) -> dict[str, Any]:
        """Tabular comparison of experiments with compatibility warnings."""
        if len(exp_ids) < 2:
            raise ValidationError("Select at least two experiments to compare.")
        exps = [self.repo.get_experiment(e) for e in exp_ids]
        if any(e is None for e in exps):
            raise ValidationError("An experiment no longer exists.")
        warnings: list[str] = []
        hashes = {e["model_hash"] for e in exps}  # type: ignore[index]
        if len(hashes) > 1:
            warnings.append("Experiments use different baseline models; compare relative metrics (improvement %), not absolute ones.")
        keyfn = lambda e: (e["config"].get("provider"), e["config"].get("threads"), e["config"].get("batch_size"))  # noqa: E731
        if len({keyfn(e) for e in exps}) > 1:  # type: ignore[arg-type]
            warnings.append("Experiments used different provider / thread / batch settings; absolute latencies are not directly comparable.")
        envs = {(e["environment"] or {}).get("cpu_model") for e in exps}  # type: ignore[index]
        if len(envs) > 1:
            warnings.append("Experiments ran on different CPUs.")
        rows = []
        for e in exps:
            for v in self.repo.get_experiment_variants(e["id"]):  # type: ignore[index]
                rows.append({"experiment": e["id"], "created_at": e["created_at"], "model": e["model_name"],
                             "variant": v["label"], "status": v["status"], "median_ms": v["median_ms"], "p95_ms": v["p95_ms"],
                             "throughput_sps": v["throughput_sps"], "size_mb": (v["size_bytes"] or 0) / 1048576 if v["size_bytes"] else None,
                             "top1": v["top1"], "latency_improvement_pct": v["latency_improvement_pct"],
                             "size_reduction_pct": v["size_reduction_pct"], "peak_rss_mb": v["peak_rss_mb"]})
        return {"rows": rows, "warnings": warnings, "compatible": not warnings}

    def export_dict(self, exp_id: str) -> dict[str, Any]:
        exp = self.repo.get_experiment(exp_id)
        if not exp:
            raise ValidationError("Experiment not found.")
        exp["variants"] = self.repo.get_experiment_variants(exp_id)
        return to_jsonable(exp)

    def delete(self, exp_id: str) -> bool:
        """Delete only the DB record. Model files are untouched."""
        return self.repo.delete_experiment(exp_id)

    def recommendation_for(self, exp_id: str, constraints: Constraints) -> dict[str, Any]:
        exp = self.repo.get_experiment(exp_id)
        if not exp or not exp.get("results"):
            raise ValidationError("Experiment has no stored results.")
        return recommend(candidates_from_experiment(exp["results"], exp.get("accuracy")), constraints)
