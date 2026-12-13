"""Structured logging. Logs stay on disk under ``logs/`` and never leave the machine."""
from __future__ import annotations

import json
import logging
import logging.handlers
import sys
from datetime import datetime, timezone
from pathlib import Path

_CONFIGURED_KEY = "_edgequant_configured"


class JsonLineFormatter(logging.Formatter):
    """One JSON object per line: easy to grep and to parse."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "ctx", None)
        if isinstance(extra, dict):
            payload["ctx"] = extra
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(logs_dir: Path | None = None, level: str = "INFO", console: bool = False) -> logging.Logger:
    """Idempotent logging setup; safe to call on every Streamlit rerun."""
    root = logging.getLogger("edgequant")
    lvl = getattr(logging, str(level).upper(), logging.INFO)
    root.setLevel(lvl)
    root.propagate = False
    wanted_dir = str(Path(logs_dir).resolve()) if logs_dir is not None else None
    if getattr(root, _CONFIGURED_KEY, False):
        if getattr(root, "_edgequant_logs_dir", None) == wanted_dir:
            for h in root.handlers:
                h.setLevel(lvl)
            return root
        for h in list(root.handlers):          # logs folder changed (settings / tests): rebuild the handlers
            root.removeHandler(h)
            h.close()

    if logs_dir is not None:
        try:
            Path(logs_dir).mkdir(parents=True, exist_ok=True)
            fh = logging.handlers.RotatingFileHandler(
                Path(logs_dir) / "edgequant.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
            fh.setFormatter(JsonLineFormatter())
            fh.setLevel(lvl)
            root.addHandler(fh)
        except OSError:
            console = True  # cannot write to disk; fall back to stderr
    if console or not root.handlers:
        sh = logging.StreamHandler(sys.stderr)
        sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        sh.setLevel(lvl)
        root.addHandler(sh)
    setattr(root, _CONFIGURED_KEY, True)
    root._edgequant_logs_dir = wanted_dir  # type: ignore[attr-defined]
    return root


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"edgequant.{name}")
