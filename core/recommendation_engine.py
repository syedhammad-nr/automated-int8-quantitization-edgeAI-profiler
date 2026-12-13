"""Deterministic, explainable recommendation engine.

The engine never assumes INT8 is better. It ranks *measured* candidates under explicit constraints:

1. EVIDENCE GATE  - a candidate is ranked only if it completed with a measured median latency, a known
   size and at least ``MIN_SAMPLES`` pooled latency samples over ``MIN_ROUNDS`` rounds.
2. HARD CONSTRAINTS - size, latency, accuracy, memory and execution-provider limits are checked per
   candidate. A violated (or unverifiable) constraint is always reported; it is never hidden by a high
   score and a violating candidate is never returned as "best satisfying constraints".
3. SCORE - each available metric is min-max normalised across the valid candidates (1 = best),
   then combined with priority-dependent weights. Unavailable dimensions (e.g. accuracy without a
   labelled dataset) are dropped and the weights re-normalised, and the report says so.
4. NOISE AWARENESS - if two medians differ by less than 2x the larger run-to-run standard deviation,
   the difference is called "within measurement noise" instead of being presented as a win.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

MIN_ROUNDS = 3
MIN_SAMPLES = 30

PRIORITY_WEIGHTS = {
    "speed": {"speed": 0.60, "size": 0.20, "accuracy": 0.20},
    "size": {"speed": 0.20, "size": 0.60, "accuracy": 0.20},
    "accuracy": {"speed": 0.20, "size": 0.20, "accuracy": 0.60},
    "balanced": {"speed": 1 / 3, "size": 1 / 3, "accuracy": 1 / 3},
}

METHOD_TEXT = (
    "Candidates are gated on evidence (completed run, measured median latency, known size, >= "
    f"{MIN_SAMPLES} samples in >= {MIN_ROUNDS} rounds). Each metric is min-max normalised over the valid candidates "
    "(latency & size: lower is better; accuracy: higher is better) and combined with priority weights "
    "(speed 0.6/0.2/0.2, size 0.2/0.6/0.2, accuracy 0.2/0.2/0.6, balanced 1/3 each for speed/size/accuracy). "
    "Dimensions without data are dropped and weights re-normalised. Hard constraints are evaluated separately and never "
    "folded into the score; only candidates with no violated or unverifiable constraint can be the 'best satisfying' pick."
)


@dataclass
class Constraints:
    max_size_mb: float | None = None
    max_latency_ms: float | None = None
    min_accuracy: float | None = None        # fraction, e.g. 0.95
    memory_budget_mb: float | None = None    # compared against HOST-measured peak RSS
    preferred_provider: str | None = None
    priority: str = "balanced"

    def any_set(self) -> bool:
        return any(v is not None for v in (self.max_size_mb, self.max_latency_ms, self.min_accuracy,
                                           self.memory_budget_mb, self.preferred_provider))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _norm(values: dict[str, float], higher_is_better: bool) -> dict[str, float]:
    lo, hi = min(values.values()), max(values.values())
    if hi == lo:
        return {k: 1.0 for k in values}
    return {k: ((v - lo) / (hi - lo) if higher_is_better else (hi - v) / (hi - lo)) for k, v in values.items()}


def candidates_from_experiment(results: dict[str, Any], accuracy: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Flatten stored experiment results into the candidate dicts this engine consumes."""
    out = []
    acc_variants = (accuracy or {}).get("variants", {})
    for vid, v in results.get("variants", {}).items():
        lat = v.get("latency") or {}
        acc = acc_variants.get(vid, {})
        out.append({
            "variant_id": vid, "label": v["label"], "is_baseline": v.get("is_baseline", False), "status": v.get("status"),
            "median_ms": v.get("median_ms"), "mean_ms": v.get("mean_ms"), "p95_ms": v.get("p95_ms"),
            "throughput_sps": v.get("throughput_sps"), "size_bytes": v.get("size_bytes"),
            "peak_rss_mb": v.get("peak_rss_mb"), "provider": v.get("provider"),
            "n_samples": lat.get("n"), "rounds": lat.get("rounds"), "round_cv": lat.get("round_cv"),
            "round_median_std_ms": lat.get("round_median_std_ms"),
            "iterations_per_round": (v.get("input_meta") or {}).get("iterations") or results.get("config", {}).get("iterations"),
            "top1": acc.get("top1") if acc.get("available") else None, "accuracy_n": acc.get("n_evaluated"),
        })
    return out


def _evidence_gate(c: dict[str, Any]) -> list[str]:
    problems = []
    if c.get("status") not in ("completed",):
        problems.append(f"run status is '{c.get('status')}'")
    if c.get("median_ms") is None:
        problems.append("no measured median latency")
    if not c.get("size_bytes"):
        problems.append("model size unknown")
    if (c.get("n_samples") or 0) < MIN_SAMPLES:
        problems.append(f"only {c.get('n_samples') or 0} latency samples (< {MIN_SAMPLES})")
    if (c.get("rounds") or 0) < MIN_ROUNDS:
        problems.append(f"only {c.get('rounds') or 0} rounds (< {MIN_ROUNDS})")
    return problems


def _check_constraints(c: dict[str, Any], k: Constraints) -> dict[str, list[str]]:
    sat, vio, unv = [], [], []
    if k.max_size_mb is not None:
        mb = c["size_bytes"] / 1048576
        (sat if mb <= k.max_size_mb else vio).append(f"size {mb:.2f} MB {'≤' if mb <= k.max_size_mb else '>'} limit {k.max_size_mb:g} MB")
    if k.max_latency_ms is not None:
        ms = c["median_ms"]
        (sat if ms <= k.max_latency_ms else vio).append(f"median latency {ms:.3f} ms {'≤' if ms <= k.max_latency_ms else '>'} limit {k.max_latency_ms:g} ms")
    if k.min_accuracy is not None:
        if c.get("top1") is None:
            unv.append("minimum accuracy cannot be verified (no labelled-dataset result)")
        else:
            ok = c["top1"] >= k.min_accuracy
            (sat if ok else vio).append(f"top-1 {c['top1'] * 100:.2f}% {'≥' if ok else '<'} minimum {k.min_accuracy * 100:g}%")
    if k.memory_budget_mb is not None:
        if c.get("peak_rss_mb") is None:
            unv.append("memory budget cannot be verified (peak RSS not measured)")
        else:
            ok = c["peak_rss_mb"] <= k.memory_budget_mb
            (sat if ok else vio).append(f"host peak RSS {c['peak_rss_mb']:.0f} MB {'≤' if ok else '>'} budget {k.memory_budget_mb:g} MB")
    if k.preferred_provider:
        ok = c.get("provider") == k.preferred_provider
        (sat if ok else vio).append(f"execution provider {c.get('provider')} {'=' if ok else '≠'} preferred {k.preferred_provider}")
    return {"satisfied": sat, "violated": vio, "unverified": unv}


def _evidence_level(c: dict[str, Any]) -> dict[str, Any]:
    rounds, per_round = c.get("rounds") or 0, c.get("iterations_per_round") or 0
    details = [f"{c.get('n_samples') or 0} latency samples in {rounds} round(s)"]
    if c.get("round_cv") is not None:
        details.append(f"run-to-run variability (CV of round medians) {c['round_cv'] * 100:.1f}%")
    if c.get("top1") is not None:
        details.append(f"accuracy measured on {c.get('accuracy_n')} labelled samples")
    else:
        details.append("no accuracy measurement")
    level = "low"
    if rounds >= 3 and (c.get("n_samples") or 0) >= 100:
        level = "medium"
    if rounds >= 5 and per_round >= 100 and (c.get("accuracy_n") or 0) >= 500:
        level = "high"
    if c.get("top1") is None and level == "high":
        level = "medium"
    return {"level": level, "details": details}


def _tradeoffs(c: dict[str, Any], base: dict[str, Any] | None) -> list[str]:
    out: list[str] = []
    if not base or c["variant_id"] == base["variant_id"]:
        return out
    if base.get("median_ms") and c.get("median_ms"):
        d = (base["median_ms"] - c["median_ms"]) / base["median_ms"] * 100
        noise = None
        sa, sb = base.get("round_median_std_ms"), c.get("round_median_std_ms")
        if sa is not None and sb is not None:
            noise = abs(base["median_ms"] - c["median_ms"]) < 2 * max(sa, sb)
        if noise:
            out.append(f"Latency differs by {d:+.1f}% vs the FP32 baseline, which is within run-to-run measurement noise - no reliable speed difference.")
        elif d < 0:
            out.append(f"Slower than the FP32 baseline by {-d:.1f}% (median latency).")
    if base.get("size_bytes") and c.get("size_bytes") and c["size_bytes"] > base["size_bytes"]:
        out.append("Model file is larger than the baseline.")
    if base.get("top1") is not None and c.get("top1") is not None and c["top1"] < base["top1"]:
        out.append(f"Top-1 accuracy is {(base['top1'] - c['top1']) * 100:.2f} percentage points below the baseline.")
    if base.get("peak_rss_mb") and c.get("peak_rss_mb") and c["peak_rss_mb"] > base["peak_rss_mb"] * 1.05:
        out.append(f"Host peak RSS is {(c['peak_rss_mb'] / base['peak_rss_mb'] - 1) * 100:.0f}% higher than the baseline.")
    if c.get("top1") is None:
        out.append("Accuracy impact has not been measured.")
    return out


def _next_steps(c: dict[str, Any], base: dict[str, Any] | None, violations: list[str], evidence: dict[str, Any]) -> list[str]:
    steps: list[str] = []
    if c.get("top1") is None:
        steps.append("Provide a labelled evaluation dataset to measure accuracy impact.")
    if (c.get("rounds") or 0) < 5:
        steps.append("Run at least 5 rounds to tighten the run-to-run variability estimate.")
    if base and c["variant_id"] != base["variant_id"]:
        if base.get("median_ms") and c.get("median_ms") and c["median_ms"] > base["median_ms"]:
            steps.append("INT8 was not faster: try static QDQ with UINT8 activations/INT8 weights, check CPU integer-SIMD (VNNI/dot-product) support, "
                         "and test with more threads; small models often do not benefit.")
        if base.get("top1") is not None and c.get("top1") is not None and base["top1"] - c["top1"] > 0.01:
            steps.append("Accuracy dropped >1 pt: try Entropy/Percentile calibration, more calibration samples, per-channel weights, or exclude sensitive layers.")
    if any("latency" in v for v in violations):
        steps.append("Latency limit missed on this host: increase threads, shrink the model, or measure on the real target device.")
    if any("size" in v for v in violations):
        steps.append("Size limit missed: quantise additional operator types or choose a smaller architecture.")
    steps.append("Validate on the physical target device - host measurements do not transfer exactly.")
    return steps


def recommend(candidates: list[dict[str, Any]], constraints: Constraints) -> dict[str, Any]:
    base = next((c for c in candidates if c.get("is_baseline")), None)
    valid: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for c in candidates:
        problems = _evidence_gate(c)
        if problems:
            excluded.append({"variant_id": c["variant_id"], "label": c["label"], "reasons": problems})
        else:
            valid.append(c)
    result: dict[str, Any] = {"constraints": constraints.to_dict(), "method": METHOD_TEXT, "recommendations": [],
                              "ranking": [], "excluded": excluded, "notes": [], "weights": None, "verdict": None}
    if not valid:
        result["verdict"] = "no_valid_candidates"
        result["summary"] = "No variant has sufficient valid measurements to be ranked."
        return result

    weights = dict(PRIORITY_WEIGHTS.get(constraints.priority, PRIORITY_WEIGHTS["balanced"]))
    speed = _norm({c["variant_id"]: c["median_ms"] for c in valid}, higher_is_better=False)
    size = _norm({c["variant_id"]: float(c["size_bytes"]) for c in valid}, higher_is_better=False)
    have_acc = all(c.get("top1") is not None for c in valid)
    acc = _norm({c["variant_id"]: c["top1"] for c in valid}, higher_is_better=True) if have_acc else None
    if not have_acc:
        weights.pop("accuracy")
        result["notes"].append("Accuracy is unavailable for at least one candidate, so accuracy was excluded from the score "
                               "(weights re-normalised). Accuracy-based claims are therefore unverified.")
    wsum = sum(weights.values())
    for c in valid:
        parts = {"speed": speed[c["variant_id"]], "size": size[c["variant_id"]]}
        if acc is not None:
            parts["accuracy"] = acc[c["variant_id"]]
        c["score"] = sum(weights[k] * parts[k] for k in weights) / wsum
        c["score_parts"] = parts
        c["constraint_check"] = _check_constraints(c, constraints)
        c["evidence"] = _evidence_level(c)
    result["weights"] = {k: v / wsum for k, v in weights.items()}
    result["ranking"] = [{"variant_id": c["variant_id"], "label": c["label"], "score": round(c["score"], 4),
                          "score_parts": {k: round(v, 3) for k, v in c["score_parts"].items()},
                          "violations": c["constraint_check"]["violated"], "unverified": c["constraint_check"]["unverified"]}
                         for c in sorted(valid, key=lambda x: -x["score"])]
    if len(valid) == 1:
        result["notes"].append("Only one candidate has valid measurements, so normalised scores are trivially 1.0 and no comparison is possible.")

    def metrics_for(c: dict[str, Any]) -> dict[str, Any]:
        return {"median_ms": c["median_ms"], "p95_ms": c.get("p95_ms"), "throughput_sps": c.get("throughput_sps"),
                "size_mb": c["size_bytes"] / 1048576, "top1": c.get("top1"), "peak_rss_mb": c.get("peak_rss_mb")}

    def make(category: str, c: dict[str, Any], headline: str, why: list[str]) -> dict[str, Any]:
        cc = c["constraint_check"]
        return {"category": category, "variant_id": c["variant_id"], "label": c["label"], "headline": headline, "why": why,
                "supporting_metrics": metrics_for(c), "constraints": cc,
                "tradeoffs": _tradeoffs(c, base), "evidence": c["evidence"],
                "next_experiments": _next_steps(c, base, cc["violated"], c["evidence"]), "score": round(c["score"], 4)}

    best = max(valid, key=lambda c: c["score"])
    why = [f"Highest weighted score ({best['score']:.3f}) under the '{constraints.priority}' priority "
           f"(weights: {', '.join(f'{k} {v / wsum:.2f}' for k, v in weights.items())})."]
    if best["constraint_check"]["violated"]:
        why.append("WARNING: this candidate violates a constraint - see below; it is not the best satisfying choice.")
    result["recommendations"].append(make("best_overall", best, f"Best overall: {best['label']}", why))

    fastest = min(valid, key=lambda c: c["median_ms"])
    result["recommendations"].append(make("fastest", fastest, f"Fastest measured: {fastest['label']}",
                                          [f"Lowest median latency ({fastest['median_ms']:.3f} ms) among {len(valid)} valid candidates."]))
    smallest = min(valid, key=lambda c: c["size_bytes"])
    result["recommendations"].append(make("smallest", smallest, f"Smallest model: {smallest['label']}",
                                          [f"Smallest file ({smallest['size_bytes'] / 1048576:.2f} MB)."]))
    if have_acc:
        most_acc = max(valid, key=lambda c: c["top1"])
        result["recommendations"].append(make("most_accurate", most_acc, f"Most accurate: {most_acc.get('label')}",
                                              [f"Highest top-1 accuracy ({most_acc['top1'] * 100:.2f}%) on {most_acc.get('accuracy_n')} labelled samples."]))
    balanced_w = PRIORITY_WEIGHTS["balanced"]
    bw = {k: balanced_w[k] for k in weights}
    bsum = sum(bw.values())
    bal = max(valid, key=lambda c: sum(bw[k] * c["score_parts"][k] for k in bw) / bsum)
    result["recommendations"].append(make("best_balanced", bal, f"Best balanced: {bal['label']}",
                                          ["Highest equal-weight score across speed, size" + (", accuracy." if have_acc else ".")]))

    if constraints.any_set():
        ok = [c for c in valid if not c["constraint_check"]["violated"] and not c["constraint_check"]["unverified"]]
        if ok:
            pick = max(ok, key=lambda c: c["score"])
            result["recommendations"].append(make("best_satisfying", pick, f"Best satisfying all constraints: {pick['label']}",
                                                  [f"Meets every constraint and has the highest score ({pick['score']:.3f}) among {len(ok)} compliant candidate(s)."]))
            result["verdict"] = "constraints_satisfied"
            result["summary"] = f"{len(ok)} of {len(valid)} valid candidate(s) satisfy all constraints; best: {pick['label']}."
        else:
            result["verdict"] = "constraints_not_satisfied"
            reasons = []
            for c in valid:
                cc = c["constraint_check"]
                reasons.append(f"{c['label']}: " + ("; ".join(cc["violated"] + cc["unverified"]) or "no violation"))
            nearest = min(valid, key=lambda c: (len(c["constraint_check"]["violated"]) + len(c["constraint_check"]["unverified"]), -c["score"]))
            result["no_candidate_explanation"] = reasons
            result["summary"] = ("No candidate satisfies all constraints. Closest: " + nearest["label"] + ". Details: " + " | ".join(reasons))
    else:
        result["verdict"] = "no_constraints"
        result["summary"] = f"Best overall under '{constraints.priority}' priority: {best['label']} (no hard constraints set)."
    return result
