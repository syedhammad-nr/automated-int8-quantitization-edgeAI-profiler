"""SQLite persistence, migrations, experiment history queries and empty-database behaviour."""
import sqlite3
from pathlib import Path

import pytest

from database.repository import LATEST_VERSION, Repository
from utils.serialization import to_jsonable


@pytest.fixture
def repo(tmp_path):
    return Repository(tmp_path / "t.db")


def _model(repo, name="m.onnx", sha="abc", role="baseline", parent=None, **kw):
    return repo.add_model(name=name, role=role, source="local", file_path=f"/x/{name}", managed=False, is_sample=False, sha256=sha,
                          size_bytes=1000, info={"opset": 13}, validation={"status": "valid"}, parent_id=parent, **kw)


def _exp(repo, mid, status="completed", name=None, lat=None, size=None, sample=False):
    eid = repo.create_experiment(name=name, baseline_id=mid, model_hash="abc", model_name="m.onnx", is_sample=sample, config={"rounds": 3}, environment={"cpu": "x"})
    rows = [{"variant_id": mid, "label": "FP32", "is_baseline": True, "status": "completed", "median_ms": 2.0, "size_bytes": 1000},
            {"variant_id": "v1", "label": "INT8", "is_baseline": False, "status": "completed", "median_ms": 1.0, "size_bytes": 300,
             "latency_improvement_pct": lat, "size_reduction_pct": size}]
    repo.save_variant_rows(eid, rows)
    repo.update_experiment(eid, status=status, results={"variants": {}}, warnings=["w"], errors=[])
    return eid


def test_empty_database_has_zero_stats_and_no_fabricated_values(repo):
    s = repo.dashboard_stats()
    assert s["models"] == s["experiments_total"] == s["quantizations_ok"] == 0
    assert s["best_latency_improvement"] is None and s["best_size_reduction"] is None and s["latest_experiment"] is None
    assert repo.list_experiments() == [] and repo.list_models() == []


def test_schema_version_and_integrity(repo):
    assert repo.schema_version() == LATEST_VERSION
    assert repo.integrity_check() == "ok"


def test_data_persists_across_reopen(tmp_path):
    p = tmp_path / "p.db"
    r1 = Repository(p)
    mid = _model(r1)
    eid = _exp(r1, mid, lat=50.0, size=70.0)
    r2 = Repository(p)                                                   # simulates an application restart
    assert r2.get_model(mid)["info"] == {"opset": 13}
    e = r2.get_experiment(eid)
    assert e["status"] == "completed" and e["config"] == {"rounds": 3} and e["warnings"] == ["w"]
    assert [v["label"] for v in r2.get_experiment_variants(eid)] == ["FP32", "INT8"]


def test_migration_from_legacy_database_backs_up_and_upgrades(tmp_path):
    p = tmp_path / "legacy.db"
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE legacy_marker (x INTEGER)")
    con.execute("PRAGMA user_version = 0")
    con.commit(); con.close()
    repo = Repository(p)
    assert repo.schema_version() == LATEST_VERSION
    _model(repo)                                                         # new schema is usable
    assert repo.list_models()


def test_newer_schema_is_refused(tmp_path):
    p = tmp_path / "future.db"
    con = sqlite3.connect(p)
    con.execute(f"PRAGMA user_version = {LATEST_VERSION + 5}")
    con.commit(); con.close()
    with pytest.raises(RuntimeError):
        Repository(p)


def test_filtering_searching_and_sorting(repo):
    m = _model(repo)
    a = _exp(repo, m, name="alpha run", lat=10.0, size=60.0)
    b = _exp(repo, m, name="beta run", lat=40.0, size=50.0, status="failed")
    c = _exp(repo, m, name="gamma", lat=-20.0, size=80.0, sample=True)
    assert {e["id"] for e in repo.list_experiments(status="failed")} == {b}
    assert {e["id"] for e in repo.list_experiments(search="run")} == {a, b}
    by_lat = [e["id"] for e in repo.list_experiments(sort_by="best_latency_improvement", descending=True)]
    assert by_lat == [b, a, c]
    by_size = [e["id"] for e in repo.list_experiments(sort_by="best_size_reduction", descending=False)]
    assert by_size == [b, a, c]
    assert {e["id"] for e in repo.list_experiments(include_samples=False)} == {a, b}
    assert repo.list_experiments(sort_by="'; DROP TABLE experiments;--")                # unknown sort keys fall back safely
    s = repo.dashboard_stats()
    assert s["experiments_completed"] == 2 and s["experiments_failed"] == 1
    assert s["best_latency_improvement"] == 10.0 and s["best_size_reduction"] == 80.0      # failed runs never count as "best"


def test_deleting_experiment_removes_rows_but_not_models(repo, tmp_path):
    f = tmp_path / "keep.onnx"
    f.write_bytes(b"data")
    m = repo.add_model(name="keep.onnx", role="baseline", source="local", file_path=str(f), managed=False, is_sample=False, sha256="s",
                       size_bytes=4, info={}, validation=None)
    e = _exp(repo, m)
    assert repo.delete_experiment(e) is True
    assert repo.get_experiment(e) is None and repo.get_experiment_variants(e) == []
    assert repo.get_model(m) is not None and f.exists()                              # record deletion never touches files


def test_delete_model_returns_records_and_keeps_user_file(repo, tmp_path):
    f = tmp_path / "orig.onnx"
    f.write_bytes(b"x")
    m = repo.add_model(name="orig.onnx", role="baseline", source="local", file_path=str(f), managed=False, is_sample=False, sha256="s", size_bytes=1, info={}, validation=None)
    v = repo.add_model(name="v.onnx", role="quantized", source="quantized", file_path=str(tmp_path / "v.onnx"), managed=True, is_sample=False, sha256="t",
                       size_bytes=1, info={}, validation=None, parent_id=m)
    removed = repo.delete_model(m)
    assert {r["id"] for r in removed} == {m, v} and f.exists()


def test_stale_running_experiments_become_incomplete(repo):
    m = _model(repo)
    eid = repo.create_experiment(name=None, baseline_id=m, model_hash="abc", model_name="m", is_sample=False, config={}, environment={})
    assert repo.get_experiment(eid)["status"] == "running"
    assert repo.mark_stale_running() == 1
    assert repo.get_experiment(eid)["status"] == "incomplete"


def test_json_columns_never_store_nan(repo):
    m = _model(repo)
    eid = _exp(repo, m)
    repo.update_experiment(eid, results={"v": float("nan"), "inf": float("inf"), "ok": 1.5})
    assert repo.get_experiment(eid)["results"] == {"v": None, "inf": None, "ok": 1.5}
    assert to_jsonable({"a": float("nan")}) == {"a": None}


def test_update_rejects_unknown_fields(repo):
    m = _model(repo)
    eid = _exp(repo, m)
    with pytest.raises(KeyError):
        repo.update_experiment(eid, id="hacked")


def test_settings_roundtrip(repo):
    assert repo.get_setting("k", "default") == "default"
    repo.set_setting("k", {"a": [1, 2]})
    repo.set_setting("k", {"a": [3]})
    assert repo.get_setting("k") == {"a": [3]}
