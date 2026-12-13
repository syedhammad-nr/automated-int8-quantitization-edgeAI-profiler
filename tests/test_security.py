"""Untrusted-input handling: names, paths, sizes, URLs, pickles and managed-file deletion."""
import os
from pathlib import Path

import numpy as np
import pytest

from config.settings import get_settings
from utils.validation import (ValidationError, ensure_within, safe_filename, validate_download_url, validate_extension, validate_local_dir,
                              validate_local_file, validate_size)


@pytest.mark.parametrize("raw", ["../../etc/passwd", "..\\..\\Windows\\system32\\cmd.exe", "C:\\evil\\model.onnx", "/abs/path/model.onnx",
                                 "model.onnx\x00.exe", "sub/dir/m.onnx", "...", ""])
def test_safe_filename_strips_directories_and_unsafe_characters(raw):
    name = safe_filename(raw, default="fallback.onnx")
    assert "/" not in name and "\\" not in name and ":" not in name and "\x00" not in name and ".." not in name
    assert name and not name.startswith(".")


def test_safe_filename_blocks_windows_reserved_names_and_limits_length():
    assert safe_filename("CON.onnx").startswith("_")
    assert len(safe_filename("a" * 500 + ".onnx")) <= 100 + len(".onnx")
    with pytest.raises(ValidationError):
        safe_filename(None)  # type: ignore[arg-type]


def test_ensure_within_blocks_traversal_and_symlink_style_escapes(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    assert ensure_within(base, base / "a" / "b.onnx") == (base / "a" / "b.onnx").resolve()
    for bad in (base / ".." / "outside.txt", tmp_path / "other", base.parent):
        with pytest.raises(ValidationError):
            ensure_within(base, bad)


def test_upload_is_stored_inside_uploads_with_sanitised_name(ctx):
    p = ctx.artifacts.save_upload("../../../evil.onnx", b"\x08\x01" * 20)
    assert p.parent == ctx.settings.uploads_dir.resolve() or p.parent == ctx.settings.uploads_dir
    assert p.name.endswith("evil.onnx") and ".." not in p.name
    with pytest.raises(ValidationError):
        ctx.artifacts.save_upload("model.exe", b"MZ" * 10)
    with pytest.raises(ValidationError):
        ctx.artifacts.save_upload("empty.onnx", b"")


def test_oversized_upload_is_rejected(ctx, monkeypatch):
    s = ctx.settings
    s.max_model_mb = 1
    with pytest.raises(ValidationError, match="exceeds"):
        ctx.artifacts.save_upload("big.onnx", b"0" * (2 * 1024 * 1024))


def test_garbage_upload_is_rejected_and_not_kept(ctx):
    from core.model_loader import ModelRejected
    with pytest.raises(ModelRejected):
        ctx.library.register_upload("fake.onnx", b"this is not a model" * 20)
    assert list(ctx.settings.uploads_dir.glob("*")) == []                     # rejected uploads are cleaned up
    assert ctx.library.baselines() == []


def test_local_path_validation(tmp_path):
    f = tmp_path / "m.onnx"
    f.write_bytes(b"x" * 10)
    assert validate_local_file(str(f), (".onnx",), 1000) == f.resolve()
    with pytest.raises(ValidationError):
        validate_local_file(str(tmp_path / "missing.onnx"), (".onnx",), 1000)
    with pytest.raises(ValidationError):
        validate_local_file(str(tmp_path), (".onnx",), 1000)                   # a directory is not a file
    with pytest.raises(ValidationError):
        validate_local_file(str(f), (".npz",), 1000)
    with pytest.raises(ValidationError):
        validate_local_file(str(f), (".onnx",), 5)
    with pytest.raises(ValidationError):
        validate_local_file("a\x00b.onnx", (".onnx",), 1000)
    assert validate_local_dir(str(tmp_path)) == tmp_path.resolve()
    with pytest.raises(ValidationError):
        validate_local_dir(str(f))


@pytest.mark.parametrize("url", ["http://example.org/m.onnx", "ftp://example.org/m.onnx", "https://localhost/m.onnx", "https://127.0.0.1/m.onnx",
                                 "https://user:pw@example.org/m.onnx", "https://example.org/m.exe", "https://printer.local/m.onnx", "", "https://[::1]/m.onnx"])
def test_download_urls_are_restricted(url):
    with pytest.raises(ValidationError):
        validate_download_url(url)


def test_valid_https_onnx_url_is_accepted():
    assert validate_download_url("https://example.org/models/m.onnx").hostname == "example.org"


def test_delete_only_touches_managed_files(ctx, tmp_path):
    outside = tmp_path / "users_original.onnx"
    outside.write_bytes(b"precious")
    assert ctx.artifacts.delete_managed_file(outside) is False and outside.exists()
    inside = ctx.settings.quantized_dir / "x.onnx"
    inside.write_bytes(b"q")
    assert ctx.artifacts.delete_managed_file(inside) is True and not inside.exists()
    assert ctx.artifacts.delete_managed_file(ctx.settings.quantized_dir / ".." / ".." / "users_original.onnx") is False


def test_removing_a_model_registered_by_reference_never_deletes_the_file(registered, assets):
    ctx, rec = registered
    out = ctx.library.remove_model(rec["id"], delete_managed_files=True)       # even when asked to delete managed files
    assert out["records_removed"] == 1 and out["files_deleted"] == [] and Path(assets["model"]).exists()


def test_record_ids_cannot_escape_the_metadata_folder(ctx):
    for evil in ("../../etc/passwd", r"..\..\x", "a/b/c"):
        p = ctx.artifacts.metadata_path(evil)
        assert p.resolve().parent == ctx.settings.metadata_dir.resolve()


def test_pickled_npz_is_rejected_not_executed(tmp_path):
    from core.datasets import open_dataset
    p = tmp_path / "p.npz"
    np.savez(p, images=np.array([object(), object()], dtype=object))
    with pytest.raises(ValidationError):
        open_dataset(p, 1 << 30)


def test_dataset_size_limit_is_enforced(tmp_path):
    from core.datasets import open_dataset
    p = tmp_path / "d.npz"
    np.savez(p, images=np.zeros((100, 28, 28), dtype=np.uint8))
    with pytest.raises(ValidationError, match="exceeds"):
        open_dataset(p, 100)


def test_secrets_are_not_required_and_env_files_only_expose_prefixed_keys(tmp_path, monkeypatch):
    monkeypatch.delenv("EDGEQUANT_HOME", raising=False)
    s = get_settings()
    assert s.isolate_workers in (True, False) and s.log_level in {"DEBUG", "INFO", "WARNING", "ERROR"}
    public = s.to_public_dict()
    assert not any("key" in k.lower() or "token" in k.lower() or "secret" in k.lower() for k in public)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "do-not-leak")
    assert "do-not-leak" not in str(get_settings().to_public_dict())
