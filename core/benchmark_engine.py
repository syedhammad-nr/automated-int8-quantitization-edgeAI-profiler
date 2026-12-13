"""Repeatable latency / throughput / memory benchmarking.

MEASUREMENT PROTOCOL (also written into every experiment record)
------------------------------------------------------------------
1. All model files are validated and must expose identical input/output signatures.
2. Every (variant, round) runs in its OWN fresh worker process, so memory numbers are attributable
   and no variant benefits from another's warmed caches or allocator state.
3. Rounds are interleaved across variants and the variant order is rotated every round, so slow
   drift (thermal throttling, background load) does not systematically favour one variant.
4. In each worker: create the session (timed separately as "session init"), run ``warmup``
   untimed inferences, then ``iterations`` timed inferences with ``time.perf_counter_ns``
   (monotonic, high resolution). Garbage collection is disabled during the timed loop.
5. All variants receive byte-identical inputs: a pool of pre-built batches (either a fixed-seed
   synthetic tensor set or real dataset batches) cycled in the same order.
6. TIMED REGION = ``session.run`` only. It INCLUDES ONNX Runtime's input copy and output
   materialisation and any dynamic-quantisation work inside the graph. It EXCLUDES model loading,
   session initialisation, dataset I/O, preprocessing and postprocessing.
"""
from __future__ import annotations

import gc
import time
from typing import Any, Callable

import numpy as np

from core.datasets import PreprocessConfig, open_dataset
from core.inference_engine import (check_feed, create_session, make_synthetic_feed, resolve_input_shapes,
                                   session_io)
from core.isolation import TaskResult, run_task
from core.logging_config import get_logger
from core.memory_profiler import RssSampler, os_peak_rss_bytes, process_rss_bytes, stabilize_process
from utils import metrics

log = get_logger("benchmark")
ProgressFn = Callable[[float, str], None]

PROTOCOL = [
    "Each (variant, round) executes in a fresh worker process; rounds are interleaved and the variant order is rotated each round.",
    "Warm-up inferences are run and discarded before timing starts.",
    "Latency = wall-clock time of session.run() measured with time.perf_counter_ns (monotonic); garbage collection is paused during timing.",
    "Timed region includes ONNX Runtime input copy, execution and output materialisation; it excludes model loading, session initialisation, data loading, preprocessing and postprocessing.",
    "All variants receive identical inputs (same pool of batches, same order).",
    "Throughput = batch size / median latency.  Percentiles are only reported when enough samples exist (P90>=10, P95>=20, P99>=100).",
    "Optional noise control: each worker may be pinned to one logical CPU and run at slightly raised (above-normal, never real-time) priority; the applied values are recorded.",
    "Peak memory is the OS-reported peak working set of the worker process (includes the Python + ONNX Runtime baseline, reported separately).",
    "Measurements are CPU-host measurements; they are not measurements on a physical edge device.",
]


# ------------------------------------------------------------------ worker side ----

def build_input_pool(io: dict[str, Any], source: dict[str, Any], batch_size: int,
                     max_dataset_bytes: int) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    """Create the identical-for-all-variants input batches used for timing."""
    meta: dict[str, Any] = {"kind": source.get("kind", "synthetic")}
    inputs = io["inputs"]
    if meta["kind"] == "dataset":
        ds = open_dataset(source["path"], max_dataset_bytes)
        pp = PreprocessConfig.from_dict(source["preprocess"]) if source.get("preprocess") else (
            PreprocessConfig.from_model_input(inputs[0]) if len(inputs) == 1 else None)
        pool_n = int(source.get("pool_batches", 8))
        pool: list[dict[str, np.ndarray]] = []
        for feed, _ in ds.feeds(inputs, pp, batch_size, limit=pool_n * batch_size, seed=source.get("seed", 0)):
            if next(iter(feed.values())).shape[0] == batch_size:   # drop a ragged final batch
                pool.append(feed)
        if not pool:
            raise ValueError("The dataset produced no full batches; lower the batch size or add samples.")
        meta.update({"dataset_id": ds.info.identifier, "dataset_name": ds.info.name, "pool_batches": len(pool),
                     "synthetic_dataset": ds.info.synthetic})
        return pool, meta
    shapes, warns = resolve_input_shapes(inputs, batch_size, source.get("shape_overrides"))
    feed = make_synthetic_feed(inputs, shapes, seed=int(source.get("seed", 0)))
    meta.update({"seed": int(source.get("seed", 0)), "input_shapes": {k: list(v) for k, v in shapes.items()},
                 "warnings": warns, "pool_batches": 1,
                 "note": "Synthetic input: valid for latency only; carries no labels."})
    return [feed], meta


def benchmark_round(params: dict[str, Any], progress: ProgressFn | None = None) -> dict[str, Any]:
    """Run ONE round for ONE model file. Executed inside a worker process."""
    stab = stabilize_process(params.get("pin_cpu"), bool(params.get("raise_priority", True)))
    rss_start = process_rss_bytes()
    t0 = time.perf_counter()
    sess = create_session(params["model_path"], provider=params.get("provider", "CPUExecutionProvider"),
                          threads=int(params.get("threads", 1)), graph_opt=params.get("graph_opt", "all"))
    session_init_ms = (time.perf_counter() - t0) * 1000.0
    io = session_io(sess)
    batch = int(params.get("batch_size", 1))
    pool, meta = build_input_pool(io, params.get("input_source", {"kind": "synthetic"}), batch,
                                  int(params.get("max_dataset_bytes", 1 << 30)))
    for feed in pool:
        problems = check_feed(io["inputs"], feed)
        if problems:
            raise ValueError("Input data does not match the model: " + "; ".join(problems))
    effective_batch = int(next(iter(pool[0].values())).shape[0])
    warmup, iters = int(params.get("warmup", 20)), int(params.get("iterations", 100))
    if iters < 1:
        raise ValueError("iterations must be >= 1")
    n_pool = len(pool)
    run = sess.run
    rss_before_timing = process_rss_bytes()
    with RssSampler(interval_s=0.005) as sampler:
        for i in range(warmup):
            run(None, pool[i % n_pool])
        gc.collect()
        gc.disable()
        samples: list[float] = []
        try:
            for i in range(iters):
                feed = pool[i % n_pool]
                a = time.perf_counter_ns()
                run(None, feed)
                b = time.perf_counter_ns()
                samples.append((b - a) / 1e6)
        finally:
            gc.enable()
    os_peak = os_peak_rss_bytes()
    return {
        "samples_ms": samples,
        "session_init_ms": session_init_ms,
        "provider": sess.get_providers()[0],
        "threads": int(params.get("threads", 1)),
        "graph_opt": params.get("graph_opt", "all"),
        "batch_size": effective_batch,
        "warmup": warmup,
        "iterations": iters,
        "input_meta": meta,
        "rss_start_bytes": rss_start,
        "rss_before_timing_bytes": rss_before_timing,
        "peak_rss_bytes": os_peak or sampler.peak_bytes or None,
        "stabilization": stab,
        "peak_rss_source": "os-peak-working-set" if os_peak else ("sampled-rss" if sampler.peak_bytes else None),
    }


# ----------------------------------------------------------------- parent side ----

def run_benchmark(variants: list[dict[str, Any]], config: dict[str, Any], progress: ProgressFn | None = None,
                  isolate: bool | None = None, timeout_s: int | None = None) -> dict[str, Any]:
    """Orchestrate interleaved rounds for all variants and aggregate the results.

    ``variants``: ``[{"variant_id", "label", "path", "is_baseline", "size_bytes"}]`` with exactly one baseline.
    ``config``: provider, threads, graph_opt, batch_size, warmup, iterations, rounds, input_source,
    max_dataset_bytes.
    """
    if not variants:
        raise ValueError("No variants selected.")
    baselines = [v for v in variants if v.get("is_baseline")]
    if len(baselines) != 1:
        raise ValueError("Exactly one baseline (FP32) variant is required.")
    rounds = int(config.get("rounds", 5))
    total_steps = rounds * len(variants)
    state: dict[str, dict[str, Any]] = {
        v["variant_id"]: {"rounds_ms": [], "init_ms": [], "peak_rss": [], "rss_start": [], "errors": [],
                          "meta": None, "provider": None, "batch": None, "stab": None} for v in variants}
    step = 0
    t_start = time.perf_counter()
    for r in range(rounds):
        order = variants[r % len(variants):] + variants[:r % len(variants)]
        for v in order:
            msg = f"Round {r + 1}/{rounds} · {v['label']}"
            if progress:
                progress(step / total_steps, msg)
            params = {
                "model_path": v["path"], "provider": config.get("provider", "CPUExecutionProvider"),
                "threads": config.get("threads", 1), "graph_opt": config.get("graph_opt", "all"),
                "batch_size": config.get("batch_size", 1), "warmup": config.get("warmup", 20),
                "iterations": config.get("iterations", 100), "input_source": config.get("input_source", {"kind": "synthetic"}),
                "max_dataset_bytes": config.get("max_dataset_bytes", 1 << 30),
                "pin_cpu": config.get("pin_cpu"), "raise_priority": config.get("raise_priority", True),
            }
            res: TaskResult = run_task("benchmark_round", params, timeout_s=timeout_s, isolate=isolate)
            st = state[v["variant_id"]]
            if res.ok and res.data:
                d = res.data
                st["rounds_ms"].append(d["samples_ms"])
                st["init_ms"].append(d["session_init_ms"])
                st["peak_rss"].append(d.get("peak_rss_bytes"))
                st["rss_start"].append(d.get("rss_start_bytes"))
                st["meta"] = d["input_meta"]
                st["provider"] = d["provider"]
                st["batch"] = d.get("batch_size")
                st["stab"] = d.get("stabilization")
            else:
                st["errors"].append({"round": r + 1, "error": res.error, "type": res.error_type})
                log.error("benchmark round failed for %s: %s", v["label"], res.error)
            step += 1
    if progress:
        progress(1.0, "Aggregating results…")

    out_variants: dict[str, dict[str, Any]] = {}
    for v in variants:
        st = state[v["variant_id"]]
        n_ok = len(st["rounds_ms"])
        status = "completed" if n_ok == rounds else ("incomplete" if n_ok > 0 else "failed")
        agg = metrics.aggregate_rounds(st["rounds_ms"]) if n_ok else None
        peak = [p for p in st["peak_rss"] if p]
        start = [p for p in st["rss_start"] if p]
        entry: dict[str, Any] = {
            "variant_id": v["variant_id"], "label": v["label"], "path": v["path"],
            "is_baseline": bool(v.get("is_baseline")), "status": status,
            "rounds_completed": n_ok, "rounds_requested": rounds, "errors": st["errors"],
            "size_bytes": v.get("size_bytes"), "provider": st["provider"],
            "latency": agg,
            "rounds_ms": [[round(x, 5) for x in r] for r in st["rounds_ms"]] if sum(len(r) for r in st["rounds_ms"]) <= 50_000 else None,
            "median_ms": agg["median_ms"] if agg else None,
            "mean_ms": agg["mean_ms"] if agg else None,
            "p95_ms": agg["p95_ms"] if agg else None,
            "batch_size": st["batch"],
            "throughput_sps": metrics.throughput_sps(int(st["batch"] or config.get("batch_size", 1)), agg["median_ms"]) if agg else None,
            "session_init_ms": float(np.median(st["init_ms"])) if st["init_ms"] else None,
            "peak_rss_mb": float(np.median(peak)) / 1048576.0 if peak else None,
            "baseline_rss_mb": float(np.median(start)) / 1048576.0 if start else None,
            "input_meta": st["meta"],
            "stabilization": st["stab"],
        }
        if entry["peak_rss_mb"] is not None and entry["baseline_rss_mb"] is not None:
            entry["rss_increase_mb"] = entry["peak_rss_mb"] - entry["baseline_rss_mb"]
        else:
            entry["rss_increase_mb"] = None
        out_variants[v["variant_id"]] = entry

    base = out_variants[baselines[0]["variant_id"]]
    comparisons: dict[str, dict[str, Any]] = {}
    for vid, e in out_variants.items():
        if e["is_baseline"]:
            continue
        ok = base["status"] != "failed" and e["status"] != "failed"
        comparisons[vid] = {
            "latency_improvement_pct": metrics.latency_improvement_pct(base["median_ms"], e["median_ms"]) if ok else None,
            "speedup_x": metrics.speedup_factor(base["median_ms"], e["median_ms"]) if ok else None,
            "throughput_improvement_pct": metrics.throughput_improvement_pct(base["throughput_sps"], e["throughput_sps"]) if ok else None,
            "size_reduction_pct": metrics.size_reduction_pct(base["size_bytes"], e["size_bytes"]),
            "within_noise": metrics.difference_within_noise(base["latency"], e["latency"]) if ok and base["latency"] and e["latency"] else None,
            "peak_rss_change_pct": metrics.percent_change(e["peak_rss_mb"], base["peak_rss_mb"]),
        }
    return {
        "protocol": PROTOCOL,
        "config": {k: v for k, v in config.items() if k != "max_dataset_bytes"},
        "variants": out_variants,
        "comparisons": comparisons,
        "wall_seconds": time.perf_counter() - t_start,
        "baseline_ok": base["status"] != "failed",
    }
