"""Run heavy / risky model operations in a separate worker process.

Why: uploaded models are untrusted. Parsing or executing a malformed model can crash the
interpreter or exhaust memory; in a worker process that kills only the task, never the UI. A
fresh process per measurement also gives clean, attributable peak-memory numbers.

What this is NOT: it is not a security sandbox. The worker runs with the same OS privileges as the
application. It provides crash isolation, a wall-clock timeout, and clean cleanup - nothing more.
Requests and results travel as JSON files (no pickle).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from config.settings import PROJECT_ROOT, get_settings
from core.logging_config import get_logger
from utils.serialization import dumps

log = get_logger("isolation")
PROGRESS_PREFIX = "@@PROGRESS "
ProgressFn = Callable[[float, str], None]
WORKER_PATH = PROJECT_ROOT / "core" / "worker.py"


@dataclass
class TaskResult:
    ok: bool
    data: dict[str, Any] | None = None
    error: str | None = None
    error_type: str | None = None
    traceback: str | None = None
    duration_s: float = 0.0
    timed_out: bool = False
    isolated: bool = True
    stderr_tail: str = ""
    exit_code: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def unwrap(self) -> dict[str, Any]:
        if not self.ok or self.data is None:
            raise TaskFailed(self)
        return self.data


class TaskFailed(RuntimeError):
    def __init__(self, result: TaskResult):
        self.result = result
        super().__init__(result.error or "Task failed")


def run_task(task: str, params: dict[str, Any], timeout_s: int | None = None,
             on_progress: ProgressFn | None = None, isolate: bool | None = None) -> TaskResult:
    settings = get_settings()
    if isolate is None:
        isolate = settings.isolate_workers
    timeout_s = int(timeout_s or settings.worker_timeout_s)
    if not isolate:
        return _run_in_process(task, params, on_progress)
    return _run_subprocess(task, params, timeout_s, on_progress)


def _run_in_process(task: str, params: dict[str, Any], on_progress: ProgressFn | None) -> TaskResult:
    from core.tasks import TASKS
    import traceback as tb
    t0 = time.perf_counter()
    if task not in TASKS:
        return TaskResult(False, error=f"Unknown task '{task}'.", error_type="UnknownTask", isolated=False)
    try:
        data = TASKS[task](params, on_progress or (lambda f, m: None))
        return TaskResult(True, data=json.loads(dumps(data)), duration_s=time.perf_counter() - t0, isolated=False)
    except Exception as exc:  # noqa: BLE001 - convert every failure into a structured result
        log.exception("task %s failed in-process", task)
        return TaskResult(False, error=str(exc), error_type=type(exc).__name__, traceback=tb.format_exc(),
                          duration_s=time.perf_counter() - t0, isolated=False)


def _run_subprocess(task: str, params: dict[str, Any], timeout_s: int, on_progress: ProgressFn | None) -> TaskResult:
    settings = get_settings()
    settings.tmp_dir.mkdir(parents=True, exist_ok=True)
    work = settings.tmp_dir / f"task_{uuid.uuid4().hex[:12]}"
    work.mkdir(parents=True, exist_ok=True)
    req_path, res_path, err_path = work / "request.json", work / "result.json", work / "stderr.txt"
    req_path.write_text(dumps({"task": task, "params": params}), encoding="utf-8")
    env = dict(os.environ)
    env.update({"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "EDGEQUANT_ISOLATE_WORKERS": "0"})
    t0 = time.perf_counter()
    timed_out = threading.Event()
    proc: subprocess.Popen | None = None
    try:
        with open(err_path, "wb") as err_fh:
            proc = subprocess.Popen(
                [sys.executable, "-X", "utf8", "-u", str(WORKER_PATH), str(req_path), str(res_path)],
                cwd=str(PROJECT_ROOT), env=env, stdout=subprocess.PIPE, stderr=err_fh,
                stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

            def _kill() -> None:
                timed_out.set()
                try:
                    proc.kill()
                except OSError:
                    pass

            timer = threading.Timer(timeout_s, _kill)
            timer.daemon = True
            timer.start()
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    if line.startswith(PROGRESS_PREFIX) and on_progress:
                        try:
                            d = json.loads(line[len(PROGRESS_PREFIX):])
                            on_progress(float(d.get("f", 0.0)), str(d.get("m", "")))
                        except (json.JSONDecodeError, ValueError):
                            pass
                proc.wait()
            finally:
                timer.cancel()
        duration = time.perf_counter() - t0
        stderr_tail = _tail(err_path)
        if timed_out.is_set():
            return TaskResult(False, error=f"The operation exceeded the {timeout_s}s time limit and was stopped.",
                              error_type="Timeout", duration_s=duration, timed_out=True, stderr_tail=stderr_tail,
                              exit_code=proc.returncode)
        if res_path.is_file():
            body = json.loads(res_path.read_text(encoding="utf-8"))
            if body.get("ok"):
                return TaskResult(True, data=body.get("data"), duration_s=duration, stderr_tail=stderr_tail,
                                  exit_code=proc.returncode)
            err = body.get("error", {})
            return TaskResult(False, error=err.get("message"), error_type=err.get("type"),
                              traceback=err.get("traceback"), duration_s=duration, stderr_tail=stderr_tail,
                              exit_code=proc.returncode)
        return TaskResult(False, error=("The worker process ended without a result "
                                        f"(exit code {proc.returncode}). The model may have crashed the runtime."),
                          error_type="WorkerCrash", duration_s=duration, stderr_tail=stderr_tail,
                          exit_code=proc.returncode)
    except BaseException:
        if proc is not None and proc.poll() is None:
            proc.kill()  # e.g. the user pressed Stop in Streamlit
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _tail(path: Path, n: int = 1500) -> str:
    try:
        data = path.read_bytes()[-n:]
        return data.decode("utf-8", errors="replace")
    except OSError:
        return ""
