"""Filesystem handling for models, variants, uploads and temporary files.

Rules enforced here:
* Every write goes below the configured artifacts directory; names are sanitised.
* Files are only ever deleted when they live inside the managed artifacts directory. A user's
  original model that was merely *registered by path* is never touched.
* Downloads happen only when explicitly requested, over https, with a size cap.
"""
from __future__ import annotations

import os
import shutil
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Callable

from config.settings import AppSettings
from core.logging_config import get_logger
from utils.validation import (ALLOWED_MODEL_EXTENSIONS, ValidationError, ensure_within, safe_filename, sha256_bytes,
                              sha256_file, validate_download_url, validate_extension, validate_size)

log = get_logger("artifacts")


class ArtifactManager:
    def __init__(self, settings: AppSettings):
        self.s = settings
        self.s.ensure_dirs()

    # --------------------------------------------------------------------- writes ----
    def save_upload(self, filename: str, data: bytes) -> Path:
        """Store uploaded bytes under ``uploads/`` after name/extension/size validation."""
        name = safe_filename(filename, default="model.onnx")
        validate_extension(name, ALLOWED_MODEL_EXTENSIONS)
        validate_size(len(data), self.s.max_model_bytes, "Uploaded model")
        dest = ensure_within(self.s.uploads_dir, self.s.uploads_dir / f"{sha256_bytes(data)[:10]}_{name}")
        if not dest.exists():
            self.s.uploads_dir.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
        return dest

    def copy_into_library(self, src: Path, sha256: str) -> Path:
        dest_dir = ensure_within(self.s.models_dir, self.s.models_dir / sha256[:12])
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = ensure_within(dest_dir, dest_dir / safe_filename(src.name, default="model.onnx"))
        if not dest.exists():
            shutil.copy2(src, dest)
        return dest

    def quantized_output_path(self, baseline_name: str, tag: str) -> Path:
        stem = Path(safe_filename(baseline_name, default="model")).stem
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        name = safe_filename(f"{stem}__{tag}__{stamp}.onnx")
        return ensure_within(self.s.quantized_dir, self.s.quantized_dir / name)

    def named_output_path(self, requested: str, fallback_base: str, tag: str) -> Path:
        """User-chosen file name for a quantized model, always inside the managed quantized folder.

        Directory parts are discarded, the ``.onnx`` extension is enforced and an existing file is never overwritten.
        """
        requested = (requested or "").strip()
        if not requested:
            return self.quantized_output_path(fallback_base, tag)
        stem = Path(safe_filename(requested, default="quantized.onnx")).stem or "quantized"
        dest = ensure_within(self.s.quantized_dir, self.s.quantized_dir / f"{stem}.onnx")
        if dest.exists():
            dest = ensure_within(self.s.quantized_dir, self.s.quantized_dir / f"{stem}__{datetime.now().strftime('%H%M%S')}.onnx")
        return dest

    def metadata_path(self, record_id: str, suffix: str = "") -> Path:
        return ensure_within(self.s.metadata_dir, self.s.metadata_dir / safe_filename(f"{record_id}{suffix}.json"))

    def report_path(self, name: str) -> Path:
        return ensure_within(self.s.reports_dir, self.s.reports_dir / safe_filename(name))

    # ------------------------------------------------------------------- deletion ----
    def is_managed(self, path: str | Path) -> bool:
        try:
            ensure_within(self.s.artifacts_dir, Path(path))
            return True
        except ValidationError:
            return False

    def delete_managed_file(self, path: str | Path) -> bool:
        """Delete a file only if it lives inside the artifacts directory. Returns True if removed."""
        p = Path(path)
        if not self.is_managed(p):
            log.warning("refusing to delete non-managed file: %s", p)
            return False
        try:
            p.unlink()
            # Remove an emptied hash directory in the model library.
            if p.parent != self.s.artifacts_dir and not any(p.parent.iterdir()) and self.is_managed(p.parent):
                p.parent.rmdir()
            return True
        except FileNotFoundError:
            return False

    # ------------------------------------------------------------------ downloads ----
    def download_model(self, url: str, on_progress: Callable[[float, str], None] | None = None,
                       timeout_s: int = 60) -> Path:
        """Explicit, user-initiated download of an .onnx file (https only, size-capped)."""
        parsed = validate_download_url(url)
        name = safe_filename(Path(parsed.path).name, default="downloaded.onnx")
        dest = ensure_within(self.s.uploads_dir, self.s.uploads_dir / f"dl_{name}")
        part = dest.with_suffix(".part")
        req = urllib.request.Request(url, headers={"User-Agent": "EdgeQuantStudio/1.0 (explicit user download)"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp, open(part, "wb") as out:  # noqa: S310 - https enforced above
                if urllib.parse.urlparse(resp.geturl()).scheme != "https":
                    raise ValidationError("Download redirected to a non-https URL; aborted.")
                total = int(resp.headers.get("Content-Length") or 0)
                if total:
                    validate_size(total, self.s.max_model_bytes, "Remote file")
                read = 0
                while True:
                    block = resp.read(1 << 20)
                    if not block:
                        break
                    read += len(block)
                    if read > self.s.max_model_bytes:
                        raise ValidationError("Download exceeds the configured model size limit; aborted.")
                    out.write(block)
                    if on_progress and total:
                        on_progress(read / total, f"Downloading {name}: {read / 1048576:.1f}/{total / 1048576:.1f} MB")
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        part.replace(dest)
        return dest

    # ------------------------------------------------------------------ housekeeping ----
    @staticmethod
    def _dir_size(path: Path) -> int:
        total = 0
        if not path.exists():
            return 0
        for root, _dirs, files in os.walk(path):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
        return total

    def disk_usage(self) -> dict[str, int]:
        s = self.s
        return {
            "models": self._dir_size(s.models_dir), "quantized": self._dir_size(s.quantized_dir),
            "uploads": self._dir_size(s.uploads_dir), "metadata": self._dir_size(s.metadata_dir),
            "tmp": self._dir_size(s.tmp_dir), "reports": self._dir_size(s.reports_dir),
            "logs": self._dir_size(s.logs_dir), "samples": self._dir_size(s.samples_dir),
            "calibration": self._dir_size(s.calibration_dir),
            "database": s.db_path.stat().st_size if s.db_path.exists() else 0,
        }

    def clean_tmp(self, older_than_s: int = 3600) -> int:
        """Delete stale temporary task folders. Returns bytes freed."""
        freed = 0
        now = time.time()
        for child in list(self.s.tmp_dir.glob("*")) if self.s.tmp_dir.exists() else []:
            try:
                if now - child.stat().st_mtime < older_than_s:
                    continue
                size = self._dir_size(child) if child.is_dir() else child.stat().st_size
                shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink()
                freed += size
            except OSError:
                continue
        return freed

    def orphan_files(self, known_paths: set[str]) -> list[Path]:
        """Files in the variant/model library that no database record references."""
        known = {str(Path(p).resolve()) for p in known_paths}
        orphans: list[Path] = []
        for base in (self.s.quantized_dir, self.s.models_dir, self.s.uploads_dir):
            if base.exists():
                for p in base.rglob("*"):
                    if p.is_file() and str(p.resolve()) not in known:
                        orphans.append(p)
        return orphans

    def file_hash(self, path: str | Path) -> str:
        return sha256_file(path)
