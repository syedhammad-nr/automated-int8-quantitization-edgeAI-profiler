"""Wires the application services together (framework independent; Streamlit caches one instance)."""
from __future__ import annotations

from dataclasses import dataclass

from config.settings import AppSettings, get_settings
from core.artifact_manager import ArtifactManager
from core.experiment_manager import ExperimentManager
from core.logging_config import configure_logging
from core.model_loader import ModelLibrary
from database.repository import Repository


@dataclass
class AppContext:
    settings: AppSettings
    repo: Repository
    artifacts: ArtifactManager
    library: ModelLibrary
    experiments: ExperimentManager

    @classmethod
    def create(cls, settings: AppSettings | None = None) -> "AppContext":
        s = settings or get_settings()
        s.ensure_dirs()
        configure_logging(s.logs_dir, s.log_level)
        repo = Repository(s.db_path)
        repo.mark_stale_running()
        artifacts = ArtifactManager(s)
        library = ModelLibrary(s, repo, artifacts)
        return cls(s, repo, artifacts, library, ExperimentManager(s, repo, library))
