"""SQLite persistence.

* One short-lived connection per operation (safe under Streamlit's multi-threaded reruns).
* Schema versioning through ``PRAGMA user_version`` and an ordered ``MIGRATIONS`` list; the database
  file is copied to ``<name>.bak-v<old>`` before any migration touches an existing database.
* JSON columns are written with strict JSON (NaN -> null) via ``utils.serialization``.
* Deleting records never deletes user files; file removal is a separate, explicit call in the
  artifact manager.
"""
from __future__ import annotations

import shutil
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from utils.formatting import now_iso
from utils.serialization import dumps, loads

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

# (target_version, callable(conn)). Version 1 = schema.sql. Add future migrations below.
MIGRATIONS: list[tuple[int, Any]] = [
    (1, lambda conn: conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))),
]
LATEST_VERSION = MIGRATIONS[-1][0]


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


class Repository:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._migrate()

    # ----------------------------------------------------------------- plumbing ----
    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def schema_version(self) -> int:
        with self._conn() as c:
            return int(c.execute("PRAGMA user_version").fetchone()[0])

    def _migrate(self) -> None:
        current = self.schema_version()
        if current > LATEST_VERSION:
            raise RuntimeError(f"Database schema v{current} is newer than this application supports (v{LATEST_VERSION}).")
        pending = [(v, fn) for v, fn in MIGRATIONS if v > current]
        if not pending:
            return
        if current > 0 and self.db_path.exists():
            shutil.copy2(self.db_path, self.db_path.with_name(f"{self.db_path.name}.bak-v{current}"))
        for version, fn in pending:
            with self._conn() as c:
                fn(c)
                c.execute(f"PRAGMA user_version = {int(version)}")

    def integrity_check(self) -> str:
        with self._conn() as c:
            return str(c.execute("PRAGMA integrity_check").fetchone()[0])

    @staticmethod
    def _row(row: sqlite3.Row | None, json_cols: tuple[str, ...] = ()) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        for col in json_cols:
            if col in d:
                d[col.removesuffix("_json")] = loads(d.pop(col))
        return d

    # ------------------------------------------------------------------- models ----
    MODEL_JSON = ("info_json", "validation_json")

    def add_model(self, *, name: str, role: str, source: str, file_path: str, managed: bool, is_sample: bool,
                  sha256: str | None, size_bytes: int | None, info: dict, validation: dict | None,
                  parent_id: str | None = None, model_id: str | None = None) -> str:
        mid = model_id or new_id("mdl" if role == "baseline" else "var")
        with self._conn() as c:
            c.execute(
                "INSERT INTO models (id,name,role,parent_id,source,file_path,managed,is_sample,sha256,size_bytes,"
                "info_json,validation_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (mid, name, role, parent_id, source, str(file_path), int(managed), int(is_sample), sha256, size_bytes,
                 dumps(info), dumps(validation) if validation is not None else None, now_iso()))
        return mid

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        with self._conn() as c:
            return self._row(c.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone(), self.MODEL_JSON)

    def find_model_by_hash(self, sha256: str, role: str = "baseline") -> dict[str, Any] | None:
        with self._conn() as c:
            return self._row(c.execute("SELECT * FROM models WHERE sha256=? AND role=? ORDER BY created_at LIMIT 1",
                                       (sha256, role)).fetchone(), self.MODEL_JSON)

    def list_models(self, role: str | None = None, parent_id: str | None = None) -> list[dict[str, Any]]:
        q, args = "SELECT * FROM models WHERE 1=1", []
        if role:
            q += " AND role=?"; args.append(role)
        if parent_id:
            q += " AND parent_id=?"; args.append(parent_id)
        q += " ORDER BY created_at DESC"
        with self._conn() as c:
            return [self._row(r, self.MODEL_JSON) for r in c.execute(q, args).fetchall()]

    def delete_model(self, model_id: str, include_variants: bool = True) -> list[dict[str, Any]]:
        """Delete the DB record(s) only. Returns the removed records so the caller can decide about files."""
        removed: list[dict[str, Any]] = []
        with self._conn() as c:
            ids = [model_id]
            if include_variants:
                ids += [r["id"] for r in c.execute("SELECT id FROM models WHERE parent_id=?", (model_id,)).fetchall()]
            for mid in ids:
                row = self._row(c.execute("SELECT * FROM models WHERE id=?", (mid,)).fetchone(), self.MODEL_JSON)
                if row:
                    removed.append(row)
                    c.execute("DELETE FROM models WHERE id=?", (mid,))
        return removed

    # ------------------------------------------------------------ quantizations ----
    QUANT_JSON = ("config_json", "calibration_json", "result_json")

    def add_quantization(self, *, baseline_id: str, variant_id: str | None, method: str, status: str, label: str,
                         config: dict, calibration: dict | None, result: dict | None, error: str | None,
                         duration_s: float | None, is_sample: bool) -> str:
        qid = new_id("qnt")
        with self._conn() as c:
            c.execute(
                "INSERT INTO quantizations (id,baseline_id,variant_id,method,status,label,config_json,calibration_json,"
                "result_json,error,duration_s,is_sample,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (qid, baseline_id, variant_id, method, status, label, dumps(config),
                 dumps(calibration) if calibration is not None else None,
                 dumps(result) if result is not None else None, error, duration_s, int(is_sample), now_iso()))
        return qid

    def list_quantizations(self, baseline_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        q, args = "SELECT * FROM quantizations WHERE 1=1", []
        if baseline_id:
            q += " AND baseline_id=?"; args.append(baseline_id)
        if status:
            q += " AND status=?"; args.append(status)
        q += " ORDER BY created_at DESC"
        with self._conn() as c:
            return [self._row(r, self.QUANT_JSON) for r in c.execute(q, args).fetchall()]

    def get_quantization(self, quantization_id: str) -> dict[str, Any] | None:
        with self._conn() as c:
            return self._row(c.execute("SELECT * FROM quantizations WHERE id=?", (quantization_id,)).fetchone(), self.QUANT_JSON)

    def delete_quantization(self, quantization_id: str) -> bool:
        with self._conn() as c:
            return c.execute("DELETE FROM quantizations WHERE id=?", (quantization_id,)).rowcount > 0

    def get_quantization_for_variant(self, variant_id: str) -> dict[str, Any] | None:
        with self._conn() as c:
            return self._row(c.execute("SELECT * FROM quantizations WHERE variant_id=? ORDER BY created_at DESC LIMIT 1",
                                       (variant_id,)).fetchone(), self.QUANT_JSON)

    # -------------------------------------------------------------- experiments ----
    EXP_JSON = ("config_json", "environment_json", "results_json", "accuracy_json", "warnings_json",
                "errors_json", "artifacts_json", "recommendation_json")

    def create_experiment(self, *, name: str | None, baseline_id: str | None, model_hash: str | None,
                          model_name: str | None, is_sample: bool, config: dict, environment: dict,
                          rerun_of: str | None = None) -> str:
        eid = new_id("exp")
        with self._conn() as c:
            c.execute(
                "INSERT INTO experiments (id,name,created_at,status,baseline_id,model_hash,model_name,is_sample,rerun_of,"
                "config_json,environment_json) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (eid, name, now_iso(), "running", baseline_id, model_hash, model_name, int(is_sample), rerun_of,
                 dumps(config), dumps(environment)))
        return eid

    def update_experiment(self, exp_id: str, **fields: Any) -> None:
        allowed = {"name", "status", "finished_at", "results", "accuracy", "warnings", "errors", "artifacts",
                   "recommendation", "notes", "environment", "config"}
        cols, vals = [], []
        for k, v in fields.items():
            if k not in allowed:
                raise KeyError(f"Cannot update experiment field '{k}'")
            if k in {"results", "accuracy", "warnings", "errors", "artifacts", "recommendation", "environment", "config"}:
                cols.append(f"{k}_json=?"); vals.append(dumps(v) if v is not None else None)
            else:
                cols.append(f"{k}=?"); vals.append(v)
        if not cols:
            return
        with self._conn() as c:
            c.execute(f"UPDATE experiments SET {', '.join(cols)} WHERE id=?", (*vals, exp_id))

    def save_variant_rows(self, exp_id: str, rows: list[dict[str, Any]]) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM experiment_variants WHERE experiment_id=?", (exp_id,))
            for r in rows:
                c.execute(
                    "INSERT INTO experiment_variants (experiment_id,variant_id,label,is_baseline,status,median_ms,mean_ms,"
                    "p95_ms,throughput_sps,size_bytes,top1,peak_rss_mb,latency_improvement_pct,size_reduction_pct,metrics_json)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (exp_id, r["variant_id"], r["label"], int(bool(r.get("is_baseline"))), r["status"], r.get("median_ms"),
                     r.get("mean_ms"), r.get("p95_ms"), r.get("throughput_sps"), r.get("size_bytes"), r.get("top1"),
                     r.get("peak_rss_mb"), r.get("latency_improvement_pct"), r.get("size_reduction_pct"),
                     dumps(r.get("metrics", {}))))

    def get_experiment(self, exp_id: str) -> dict[str, Any] | None:
        with self._conn() as c:
            return self._row(c.execute("SELECT * FROM experiments WHERE id=?", (exp_id,)).fetchone(), self.EXP_JSON)

    def get_experiment_variants(self, exp_id: str) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM experiment_variants WHERE experiment_id=? ORDER BY is_baseline DESC, label",
                             (exp_id,)).fetchall()
        return [self._row(r, ("metrics_json",)) for r in rows]

    def list_experiments(self, *, status: str | None = None, search: str | None = None, model_hash: str | None = None,
                         sort_by: str = "created_at", descending: bool = True, limit: int = 500,
                         include_samples: bool = True) -> list[dict[str, Any]]:
        sortable = {"created_at", "name", "status", "model_name", "best_latency_improvement", "best_size_reduction"}
        if sort_by not in sortable:
            sort_by = "created_at"
        order_expr = {
            "best_latency_improvement": "(SELECT MAX(latency_improvement_pct) FROM experiment_variants v WHERE v.experiment_id=e.id AND v.is_baseline=0)",
            "best_size_reduction": "(SELECT MAX(size_reduction_pct) FROM experiment_variants v WHERE v.experiment_id=e.id AND v.is_baseline=0)",
        }.get(sort_by, f"e.{sort_by}")
        q = ("SELECT e.*, "
             "(SELECT MAX(latency_improvement_pct) FROM experiment_variants v WHERE v.experiment_id=e.id AND v.is_baseline=0) AS best_latency_improvement, "
             "(SELECT MAX(size_reduction_pct) FROM experiment_variants v WHERE v.experiment_id=e.id AND v.is_baseline=0) AS best_size_reduction, "
             "(SELECT COUNT(*) FROM experiment_variants v WHERE v.experiment_id=e.id) AS n_variants "
             "FROM experiments e WHERE 1=1")
        args: list[Any] = []
        if status:
            q += " AND e.status=?"; args.append(status)
        if model_hash:
            q += " AND e.model_hash=?"; args.append(model_hash)
        if not include_samples:
            q += " AND e.is_sample=0"
        if search:
            q += " AND (e.name LIKE ? OR e.model_name LIKE ? OR e.id LIKE ?)"
            args += [f"%{search}%"] * 3
        q += f" ORDER BY {order_expr} {'DESC' if descending else 'ASC'} NULLS LAST LIMIT ?"
        args.append(int(limit))
        with self._conn() as c:
            return [self._row(r, self.EXP_JSON) for r in c.execute(q, args).fetchall()]

    def delete_experiment(self, exp_id: str) -> bool:
        with self._conn() as c:
            return c.execute("DELETE FROM experiments WHERE id=?", (exp_id,)).rowcount > 0

    def mark_stale_running(self) -> int:
        """Experiments left in 'running' after a crash/restart become 'incomplete'."""
        with self._conn() as c:
            return c.execute("UPDATE experiments SET status='incomplete', finished_at=? WHERE status='running'",
                             (now_iso(),)).rowcount

    # --------------------------------------------------------------------- stats ----
    def dashboard_stats(self) -> dict[str, Any]:
        with self._conn() as c:
            def one(sql: str, *a: Any) -> Any:
                return c.execute(sql, a).fetchone()[0]
            stats = {
                "models": one("SELECT COUNT(*) FROM models WHERE role='baseline'"),
                "variants": one("SELECT COUNT(*) FROM models WHERE role='quantized'"),
                "quantizations_ok": one("SELECT COUNT(*) FROM quantizations WHERE status='completed'"),
                "quantizations_failed": one("SELECT COUNT(*) FROM quantizations WHERE status='failed'"),
                "experiments_completed": one("SELECT COUNT(*) FROM experiments WHERE status='completed'"),
                "experiments_failed": one("SELECT COUNT(*) FROM experiments WHERE status IN ('failed','incomplete')"),
                "experiments_total": one("SELECT COUNT(*) FROM experiments"),
                "best_latency_improvement": one(
                    "SELECT MAX(v.latency_improvement_pct) FROM experiment_variants v JOIN experiments e ON e.id=v.experiment_id "
                    "WHERE e.status='completed' AND v.is_baseline=0 AND v.status='completed'"),
                "best_size_reduction": one(
                    "SELECT MAX(v.size_reduction_pct) FROM experiment_variants v JOIN experiments e ON e.id=v.experiment_id "
                    "WHERE e.status='completed' AND v.is_baseline=0 AND v.status='completed'"),
            }
            latest = c.execute("SELECT id,name,status,created_at,model_name,is_sample FROM experiments ORDER BY created_at DESC LIMIT 1").fetchone()
            stats["latest_experiment"] = dict(latest) if latest else None
        return stats

    # ------------------------------------------------------------------ settings ----
    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._conn() as c:
            row = c.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return loads(row[0], default) if row else default

    def set_setting(self, key: str, value: Any) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                      (key, dumps(value)))
