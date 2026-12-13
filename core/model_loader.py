"""Model library: registering, inspecting and removing models; recording quantised variants.

Every model file is validated and inspected in an isolated worker process before it is
accepted. Models registered *by path* are never copied or deleted; uploads and downloads are
stored in the managed artifacts folder.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from config.settings import AppSettings
from core.artifact_manager import ArtifactManager
from core.isolation import run_task
from core.logging_config import get_logger
from core.model_inspector import summarize_for_db
from database.repository import Repository
from utils.serialization import read_json, write_json
from utils.validation import ALLOWED_MODEL_EXTENSIONS, ValidationError, sha256_file, validate_local_file

log = get_logger("model_library")
ProgressFn = Callable[[float, str], None]


class ModelRejected(ValidationError):
    """The file is not a usable model. ``report`` holds the structured validation result."""

    def __init__(self, message: str, report: dict[str, Any] | None = None):
        super().__init__(message)
        self.report = report or {}


class ModelLibrary:
    def __init__(self, settings: AppSettings, repo: Repository, artifacts: ArtifactManager):
        self.s, self.repo, self.artifacts = settings, repo, artifacts

    # ------------------------------------------------------------- registration ----
    def register_path(self, raw_path: str | Path, *, source: str = "local", copy: bool = False,
                      is_sample: bool = False, display_name: str | None = None,
                      progress: ProgressFn | None = None) -> tuple[dict[str, Any], bool]:
        """Validate + inspect + record a model. Returns ``(record, created)``; ``created`` is False when the
        same file content was already registered."""
        path = validate_local_file(raw_path, ALLOWED_MODEL_EXTENSIONS, self.s.max_model_bytes, "Model file")
        if progress:
            progress(0.05, "Hashing model file…")
        sha = sha256_file(path)
        existing = self.repo.find_model_by_hash(sha)
        if existing:
            return existing, False
        res = run_task("inspect_model", {"path": str(path), "max_bytes": self.s.max_model_bytes},
                       timeout_s=300, on_progress=(lambda f, m: progress(0.1 + 0.8 * f, m)) if progress else None)
        if not res.ok:
            hint = f" ({res.error_type})" if res.error_type else ""
            raise ModelRejected(f"The model could not be inspected{hint}: {res.error}", {"status": "invalid", "issues": [
                {"level": "error", "code": "worker", "message": res.error or "unknown error"}]})
        data = res.unwrap()
        validation, info = data["validation"], data["info"]
        if validation["status"] == "invalid" or info is None:
            msgs = "; ".join(i["message"] for i in validation["issues"] if i["level"] == "error") or "validation failed"
            raise ModelRejected(f"Model rejected: {msgs}", validation)

        stored = self.artifacts.copy_into_library(path, sha) if copy else path
        record_id_hint = None
        mid = self.repo.add_model(
            name=display_name or path.name, role="baseline", source=source, file_path=str(stored),
            managed=bool(copy), is_sample=is_sample, sha256=sha, size_bytes=info["size_bytes"],
            info=summarize_for_db(info), validation=validation, model_id=record_id_hint)
        write_json(self.artifacts.metadata_path(mid), info)
        log.info("registered model %s (%s) source=%s", mid, path.name, source)
        return self.repo.get_model(mid), True  # type: ignore[return-value]

    def register_upload(self, filename: str, data: bytes, progress: ProgressFn | None = None) -> tuple[dict[str, Any], bool]:
        saved = self.artifacts.save_upload(filename, data)
        try:
            rec, created = self.register_path(saved, source="upload", copy=False, progress=progress)
        except BaseException:
            self.artifacts.delete_managed_file(saved)   # do not keep rejected uploads
            raise
        if created:
            self.repo_update_managed(rec["id"], True)
            rec = self.repo.get_model(rec["id"])  # type: ignore[assignment]
        else:
            self.artifacts.delete_managed_file(saved)
        return rec, created  # type: ignore[return-value]

    def repo_update_managed(self, model_id: str, managed: bool) -> None:
        with self.repo._conn() as c:  # small, internal update
            c.execute("UPDATE models SET managed=? WHERE id=?", (int(managed), model_id))

    def register_sample(self, progress: ProgressFn | None = None) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        """Generate (if missing) and register the sample model. Returns (record, created, manifest)."""
        self.s.ensure_dirs()
        res = run_task("make_samples", {"samples_dir": str(self.s.samples_dir), "calibration_dir": str(self.s.calibration_dir)},
                       timeout_s=1800, on_progress=progress)
        manifest = res.unwrap()
        rec, created = self.register_path(self.s.samples_dir / manifest["model_file"], source="sample", copy=False,
                                          is_sample=True, display_name="shapes_cnn_fp32.onnx (sample)", progress=progress)
        return rec, created, manifest

    def sample_dataset_paths(self) -> dict[str, str]:
        return {"eval": str(self.s.samples_dir / "shapes_eval.npz"),
                "calibration": str(self.s.calibration_dir / "shapes_calibration.npz")}

    # ----------------------------------------------------------------- lookups ----
    def baselines(self) -> list[dict[str, Any]]:
        return self.repo.list_models(role="baseline")

    def variants_of(self, baseline_id: str) -> list[dict[str, Any]]:
        return self.repo.list_models(role="quantized", parent_id=baseline_id)

    def full_info(self, model_id: str) -> dict[str, Any]:
        """Full inspection incl. node list. Re-inspects in a worker if the sidecar file is missing."""
        info = read_json(self.artifacts.metadata_path(model_id))
        if info:
            return info
        rec = self.repo.get_model(model_id)
        if not rec:
            raise KeyError(model_id)
        res = run_task("inspect_model", {"path": rec["file_path"], "max_bytes": self.s.max_model_bytes}, timeout_s=300)
        data = res.unwrap()
        if not data.get("info"):
            raise ModelRejected("Model can no longer be inspected.", data.get("validation"))
        write_json(self.artifacts.metadata_path(model_id), data["info"])
        return data["info"]

    def file_exists(self, rec: dict[str, Any]) -> bool:
        return Path(rec["file_path"]).is_file()

    # ---------------------------------------------------------------- variants ----
    def record_quantization(self, baseline: dict[str, Any], config: dict[str, Any], result: dict[str, Any] | None,
                            error: str | None) -> dict[str, Any]:
        """Persist a quantisation attempt (success or failure). Returns the quantisation record."""
        variant_id = None
        if result and result.get("ok"):
            out = Path(result["output_path"])
            qinfo = result.get("quantized_info") or {}
            variant_id = self.repo.add_model(
                name=out.name, role="quantized", source="quantized", file_path=str(out), managed=True,
                is_sample=bool(baseline.get("is_sample")), sha256=sha256_file(out), size_bytes=out.stat().st_size,
                info=qinfo, validation=result.get("validation"), parent_id=baseline["id"])
        stored_result = None
        if result:
            stored_result = dict(result)
            analysis = dict(stored_result.get("analysis") or {})
            rows = analysis.pop("rows", None)
            stored_result["analysis"] = analysis
            stored_result.pop("quantized_info", None)
        qid = self.repo.add_quantization(
            baseline_id=baseline["id"], variant_id=variant_id, method=config["method"],
            status="completed" if variant_id else "failed", label=(result or {}).get("label") or config.get("method", ""),
            config=config, calibration=(result or {}).get("calibration"), result=stored_result, error=error,
            duration_s=(result or {}).get("quantization_seconds"), is_sample=bool(baseline.get("is_sample")))
        if result and rows is not None:
            write_json(self.artifacts.metadata_path(qid, "_analysis"), {"rows": rows})
        return {"id": qid, "variant_id": variant_id}

    def analysis_rows(self, quantization_id: str) -> list[dict[str, Any]]:
        data = read_json(self.artifacts.metadata_path(quantization_id, "_analysis"), {})
        return data.get("rows", [])

    # ----------------------------------------------------------------- removal ----
    def remove_model(self, model_id: str, delete_managed_files: bool = False) -> dict[str, Any]:
        """Delete DB records. Managed files (uploads, variants) are removed only when requested; files
        registered by path are never removed."""
        removed = self.repo.delete_model(model_id, include_variants=True)
        deleted_files, kept_files = [], []
        for rec in removed:
            p = rec["file_path"]
            if delete_managed_files and rec.get("managed") and self.artifacts.delete_managed_file(p):
                deleted_files.append(p)
            else:
                kept_files.append(p)
            for meta in (self.artifacts.metadata_path(rec["id"]),):
                meta.unlink(missing_ok=True)
        return {"records_removed": len(removed), "files_deleted": deleted_files, "files_kept": kept_files}

    def remove_quantization(self, quantization_id: str, delete_file: bool = True) -> dict[str, Any]:
        """Remove a quantization record and (optionally) its managed variant file. The FP32 baseline is never touched."""
        q = self.repo.get_quantization(quantization_id)
        if not q:
            return {"removed": False}
        deleted = False
        if q.get("variant_id"):
            removed = self.repo.delete_model(q["variant_id"], include_variants=False)
            for rec in removed:
                if delete_file and rec.get("managed"):
                    deleted = self.artifacts.delete_managed_file(rec["file_path"]) or deleted
                self.artifacts.metadata_path(rec["id"]).unlink(missing_ok=True)
        self.repo.delete_quantization(quantization_id)
        self.artifacts.metadata_path(quantization_id, "_analysis").unlink(missing_ok=True)
        return {"removed": True, "file_deleted": deleted}
