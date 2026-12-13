"""Recommendation engine: determinism, constraint handling, evidence gating and honesty about missing data."""
import copy

import pytest

from core.recommendation_engine import Constraints, MIN_ROUNDS, MIN_SAMPLES, recommend


def cand(vid, label, ms, size_kb, top1=None, base=False, rounds=5, n=500, rss=60.0, provider="CPUExecutionProvider", std=0.001, status="completed"):
    return {"variant_id": vid, "label": label, "is_baseline": base, "status": status, "median_ms": ms, "mean_ms": ms, "p95_ms": ms * 1.2 if ms else None,
            "throughput_sps": 1000 / ms if ms else None, "size_bytes": size_kb * 1024, "peak_rss_mb": rss, "provider": provider,
            "n_samples": n, "rounds": rounds, "round_cv": 0.01, "round_median_std_ms": std, "iterations_per_round": 100,
            "top1": top1, "accuracy_n": 1000 if top1 is not None else None}


def field():
    return [cand("fp32", "FP32", 1.0, 1000, 0.95, base=True), cand("qdq", "Static QDQ", 0.7, 260, 0.945),
            cand("dyn", "Dynamic", 1.6, 270, 0.93)]


def pick(rec, category):
    return next(r for r in rec["recommendations"] if r["category"] == category)


def test_fastest_smallest_and_most_accurate_follow_the_measurements():
    rec = recommend(field(), Constraints())
    assert pick(rec, "fastest")["variant_id"] == "qdq"
    assert pick(rec, "smallest")["variant_id"] == "qdq"
    assert pick(rec, "most_accurate")["variant_id"] == "fp32"
    assert rec["verdict"] == "no_constraints" and [r["variant_id"] for r in rec["ranking"]][0] == "qdq"


def test_int8_is_not_assumed_better_when_it_is_slower():
    c = field()
    c[1]["median_ms"], c[1]["round_median_std_ms"] = 2.0, 0.001            # INT8 now clearly slower
    rec = recommend(c, Constraints(priority="speed"))
    assert pick(rec, "fastest")["variant_id"] == "fp32"
    assert rec["ranking"][0]["variant_id"] != "dyn"
    qdq = pick(rec, "smallest")
    assert any("Slower than the FP32 baseline" in t for t in qdq["tradeoffs"])


def test_hard_constraints_are_never_hidden_by_score():
    rec = recommend(field(), Constraints(max_size_mb=0.2, priority="speed"))
    assert rec["verdict"] == "constraints_not_satisfied"
    assert all(r["category"] != "best_satisfying" for r in rec["recommendations"])
    assert "No candidate satisfies all constraints" in rec["summary"]
    best = pick(rec, "best_overall")
    assert best["constraints"]["violated"] or best["constraints"]["satisfied"]      # constraint status is always reported
    assert any("size" in v for r in rec["ranking"] for v in r["violations"])


def test_best_satisfying_respects_every_constraint():
    rec = recommend(field(), Constraints(max_size_mb=0.5, max_latency_ms=1.0, min_accuracy=0.94))
    s = pick(rec, "best_satisfying")
    assert s["variant_id"] == "qdq" and not s["constraints"]["violated"] and len(s["constraints"]["satisfied"]) == 3
    assert rec["verdict"] == "constraints_satisfied"
    rec2 = recommend(field(), Constraints(min_accuracy=0.99))
    assert rec2["verdict"] == "constraints_not_satisfied"


def test_unverifiable_constraints_count_as_not_satisfied():
    c = field()
    for x in c:
        x["top1"], x["accuracy_n"] = None, None
    rec = recommend(c, Constraints(min_accuracy=0.9))
    assert rec["verdict"] == "constraints_not_satisfied"
    assert all(r["unverified"] for r in rec["ranking"])
    assert any("cannot be verified" in u for u in rec["ranking"][0]["unverified"])
    assert any("Accuracy is unavailable" in n for n in rec["notes"])                  # accuracy dropped from the score, and said so
    assert rec["weights"].keys() == {"speed", "size"}


def test_insufficient_evidence_is_excluded_not_ranked():
    c = field()
    c.append(cand("thin", "Thin", 0.1, 100, rounds=1, n=5))
    c.append(cand("fail", "Failed", None, 100, status="failed"))
    rec = recommend(c, Constraints())
    ids = {r["variant_id"] for r in rec["ranking"]}
    assert "thin" not in ids and "fail" not in ids
    reasons = {e["variant_id"]: " ".join(e["reasons"]) for e in rec["excluded"]}
    assert f"< {MIN_SAMPLES}" in reasons["thin"] and f"< {MIN_ROUNDS}" in reasons["thin"] and "status" in reasons["fail"]


def test_no_valid_candidates():
    rec = recommend([cand("a", "A", None, 100, base=True, status="failed")], Constraints())
    assert rec["verdict"] == "no_valid_candidates" and rec["recommendations"] == []


def test_differences_within_noise_are_not_called_a_win():
    c = field()
    c[1]["median_ms"] = 0.98
    for x in c:
        x["round_median_std_ms"] = 0.05                                                  # 0.02 difference << 2 sigma
    rec = recommend(c, Constraints())
    t = pick(rec, "fastest")["tradeoffs"]
    assert any("within run-to-run measurement noise" in x for x in t)


def test_evidence_levels_and_next_steps():
    rec = recommend(field(), Constraints())
    assert pick(rec, "fastest")["evidence"]["level"] == "high"
    low = field()
    for x in low:
        x["rounds"], x["n_samples"], x["top1"] = 3, 40, None
    r2 = recommend(low, Constraints())
    lvl = pick(r2, "fastest")
    assert lvl["evidence"]["level"] == "low"
    assert any("labelled evaluation dataset" in s for s in lvl["next_experiments"])
    assert any("physical target" in s for s in lvl["next_experiments"])


def test_priority_changes_the_weights_and_is_deterministic():
    def f():
        c = field()
        c[1]["top1"] = 0.90                                  # INT8 loses 5 points of accuracy
        return c
    a = recommend(f(), Constraints(priority="accuracy"))
    b = recommend(copy.deepcopy(f()), Constraints(priority="accuracy"))
    assert a == b
    assert a["weights"]["accuracy"] == pytest.approx(0.6)
    assert a["ranking"][0]["variant_id"] == "fp32"
    s = recommend(field(), Constraints(priority="size"))
    assert s["weights"]["size"] == pytest.approx(0.6) and s["ranking"][0]["variant_id"] in ("qdq", "dyn")


def test_provider_and_memory_constraints():
    c = field()
    c[2]["provider"] = "OtherProvider"
    c[0]["peak_rss_mb"] = 500.0
    rec = recommend(c, Constraints(preferred_provider="CPUExecutionProvider", memory_budget_mb=100))
    by = {r["variant_id"]: r for r in rec["ranking"]}
    assert any("execution provider" in v for v in by["dyn"]["violations"])
    assert any("peak RSS" in v for v in by["fp32"]["violations"]) and not by["qdq"]["violations"]
