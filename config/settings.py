"""Application settings.

Resolution order (later wins):
  1. built-in defaults
  2. ``.env`` file in the project root (only ``EDGEQUANT_*`` keys are read)
  3. process environment variables (``EDGEQUANT_*``)
  4. ``data/user_settings.json`` written by the Settings page

No secrets are needed to run the application; every value has a safe default.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

APP_NAME = "EdgeQuant Studio"
APP_SUBTITLE = "Automated INT8 Quantization & Edge AI Optimization Profiler"
APP_VERSION = "1.0.0"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PREFIX = "EDGEQUANT_"

# Keys the Settings page is allowed to persist (everything else is ignored on load).
USER_EDITABLE_KEYS = (
    "artifacts_dir",
    "reports_dir",
    "log_level",
    "default_provider",
    "default_batch_size",
    "default_warmup",
    "default_iterations",
    "default_rounds",
    "default_threads",
    "max_model_mb",
    "max_dataset_mb",
)


def _read_dotenv(path: Path) -> dict[str, str]:
    """Minimal ``.env`` reader. Only EDGEQUANT_* keys are returned."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key.startswith(ENV_PREFIX):
                out[key] = value
    except OSError:
        pass
    return out


@dataclass
class AppSettings:
    home: Path = PROJECT_ROOT
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    reports_dir: Path = PROJECT_ROOT / "reports"
    logs_dir: Path = PROJECT_ROOT / "logs"
    data_dir: Path = PROJECT_ROOT / "data"
    log_level: str = "INFO"
    max_model_mb: int = 1024
    max_dataset_mb: int = 1024
    worker_timeout_s: int = 900
    isolate_workers: bool = True
    default_provider: str = "CPUExecutionProvider"
    default_batch_size: int = 1
    default_warmup: int = 20
    default_iterations: int = 100
    default_rounds: int = 5
    default_threads: int = 1
    extra: dict[str, Any] = field(default_factory=dict)

    # ---- derived locations -------------------------------------------------
    @property
    def db_path(self) -> Path:
        return self.data_dir / "edgequant.db"

    @property
    def samples_dir(self) -> Path:
        return self.data_dir / "samples"

    @property
    def calibration_dir(self) -> Path:
        return self.data_dir / "calibration"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def quantized_dir(self) -> Path:
        return self.artifacts_dir / "quantized"

    @property
    def uploads_dir(self) -> Path:
        return self.artifacts_dir / "uploads"

    @property
    def metadata_dir(self) -> Path:
        return self.artifacts_dir / "metadata"

    @property
    def tmp_dir(self) -> Path:
        return self.artifacts_dir / "tmp"

    @property
    def user_settings_path(self) -> Path:
        return self.data_dir / "user_settings.json"

    @property
    def max_model_bytes(self) -> int:
        return int(self.max_model_mb) * 1024 * 1024

    @property
    def max_dataset_bytes(self) -> int:
        return int(self.max_dataset_mb) * 1024 * 1024

    def managed_dirs(self) -> list[Path]:
        return [
            self.data_dir,
            self.samples_dir,
            self.calibration_dir,
            self.artifacts_dir,
            self.models_dir,
            self.quantized_dir,
            self.uploads_dir,
            self.metadata_dir,
            self.tmp_dir,
            self.reports_dir,
            self.logs_dir,
        ]

    def ensure_dirs(self) -> None:
        for d in self.managed_dirs():
            d.mkdir(parents=True, exist_ok=True)

    def to_public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("extra", None)
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}


def _coerce(name: str, value: Any, current: Any) -> Any:
    if isinstance(current, bool):
        return str(value).strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(current, int):
        return int(value)
    if isinstance(current, Path):
        return Path(str(value)).expanduser()
    return str(value)


def load_user_settings(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if k in USER_EDITABLE_KEYS}


def save_user_settings(updates: dict[str, Any]) -> AppSettings:
    """Persist user-editable settings and return the refreshed settings object."""
    current = get_settings()
    stored = load_user_settings(current.user_settings_path)
    for key, value in updates.items():
        if key in USER_EDITABLE_KEYS:
            stored[key] = str(value) if isinstance(value, Path) else value
    current.user_settings_path.parent.mkdir(parents=True, exist_ok=True)
    current.user_settings_path.write_text(json.dumps(stored, indent=2), encoding="utf-8")
    return get_settings()


def get_settings() -> AppSettings:
    """Build settings fresh (cheap) so Settings-page edits apply on the next rerun."""
    env: dict[str, str] = {}
    env.update(_read_dotenv(PROJECT_ROOT / ".env"))
    env.update({k: v for k, v in os.environ.items() if k.startswith(ENV_PREFIX)})

    home = Path(env.get("EDGEQUANT_HOME", str(PROJECT_ROOT))).expanduser()
    s = AppSettings(
        home=home,
        artifacts_dir=home / "artifacts",
        reports_dir=home / "reports",
        logs_dir=home / "logs",
        data_dir=home / "data",
    )

    mapping = {
        "EDGEQUANT_ARTIFACTS_DIR": "artifacts_dir",
        "EDGEQUANT_REPORTS_DIR": "reports_dir",
        "EDGEQUANT_LOGS_DIR": "logs_dir",
        "EDGEQUANT_DATA_DIR": "data_dir",
        "EDGEQUANT_LOG_LEVEL": "log_level",
        "EDGEQUANT_MAX_MODEL_MB": "max_model_mb",
        "EDGEQUANT_MAX_DATASET_MB": "max_dataset_mb",
        "EDGEQUANT_WORKER_TIMEOUT_S": "worker_timeout_s",
        "EDGEQUANT_ISOLATE_WORKERS": "isolate_workers",
    }
    for env_key, attr in mapping.items():
        if env_key in env:
            try:
                setattr(s, attr, _coerce(attr, env[env_key], getattr(s, attr)))
            except (TypeError, ValueError):
                pass

    user = load_user_settings(s.user_settings_path)
    for attr, value in user.items():
        try:
            setattr(s, attr, _coerce(attr, value, getattr(s, attr)))
        except (TypeError, ValueError):
            pass

    s.log_level = str(s.log_level).upper() if str(s.log_level).upper() in {
        "DEBUG", "INFO", "WARNING", "ERROR"} else "INFO"
    return s
