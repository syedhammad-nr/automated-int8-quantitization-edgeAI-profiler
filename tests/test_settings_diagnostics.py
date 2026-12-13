"""Settings persistence, environment overrides and the diagnostics report."""
import json

import pytest

from config.settings import get_settings, save_user_settings
from core.diagnostics import installed_versions, run_diagnostics
from core.logging_config import configure_logging


def test_defaults_work_without_any_env_file(home):
    s = get_settings()
    assert str(s.home) == str(home) and s.default_provider == "CPUExecutionProvider"
    s.ensure_dirs()
    assert s.models_dir.is_dir() and s.quantized_dir.is_dir() and s.reports_dir.is_dir() and s.logs_dir.is_dir() and s.metadata_dir.is_dir()


def test_user_settings_persist_and_override_defaults(home):
    s = save_user_settings({"default_rounds": 9, "log_level": "debug", "max_model_mb": 77, "not_allowed": "x"})
    assert s.default_rounds == 9 and s.max_model_mb == 77 and s.log_level == "DEBUG"
    again = get_settings()
    assert again.default_rounds == 9
    stored = json.loads(again.user_settings_path.read_text())
    assert "not_allowed" not in stored                                   # only whitelisted keys are ever written


def test_environment_overrides(home, monkeypatch):
    monkeypatch.setenv("EDGEQUANT_MAX_MODEL_MB", "5")
    monkeypatch.setenv("EDGEQUANT_LOG_LEVEL", "warning")
    s = get_settings()
    assert s.max_model_mb == 5 and s.log_level == "WARNING"
    monkeypatch.setenv("EDGEQUANT_MAX_MODEL_MB", "not-a-number")
    assert get_settings().max_model_mb == 1024                           # invalid values fall back to the default


def test_logging_is_structured_json_on_disk(home):
    s = get_settings()
    s.ensure_dirs()
    import logging
    logger = configure_logging(s.logs_dir, "INFO")
    logging.getLogger("edgequant.test").info("hello structured")
    for h in logger.handlers:
        h.flush()
    lines = (s.logs_dir / "edgequant.log").read_text(encoding="utf-8").strip().splitlines()
    rec = json.loads(lines[-1])
    assert rec["msg"] == "hello structured" and rec["level"] == "INFO" and rec["logger"] == "edgequant.test"


def test_diagnostics_reports_actionable_results(ctx):
    checks = run_diagnostics(ctx.settings, ctx.repo)
    by = {c["item"]: c for c in checks}
    assert by["Package onnxruntime"]["status"] == "pass" and by["CPU execution provider"]["status"] == "pass"
    assert by["Database integrity"]["status"] == "pass" and by["Isolated worker process"]["status"] == "pass"
    assert by["Folder: artifacts"]["status"] == "pass"
    assert all(set(c) == {"status", "item", "detail", "action"} for c in checks)
    assert all(c["status"] in {"pass", "warn", "fail", "info"} for c in checks)
    assert "Optional torch" in by                                        # optional deps are reported, never required


def test_diagnostics_flags_unwritable_folder(ctx, tmp_path):
    ctx.settings.artifacts_dir = tmp_path / "file_not_dir"
    (tmp_path / "file_not_dir").write_text("i am a file")
    checks = run_diagnostics(ctx.settings, None)
    bad = next(c for c in checks if c["item"] == "Folder: artifacts")
    assert bad["status"] == "fail" and bad["action"]


def test_installed_versions_lists_required_packages():
    v = installed_versions()
    assert v["onnxruntime"] and v["streamlit"] and v["reportlab"]
