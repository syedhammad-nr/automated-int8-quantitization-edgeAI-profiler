"""Process memory measurement.

``peak_rss`` is the OS-reported peak working set of the *current process* (``peak_wset`` on
Windows, ``ru_maxrss`` elsewhere). Because every benchmark round runs in a fresh worker process,
the peak is attributable to that variant plus the (constant) Python/NumPy/ONNX Runtime baseline,
which is also recorded so the model-attributable increase can be derived.
"""
from __future__ import annotations

import sys
import threading
import time


def process_rss_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:  # noqa: BLE001 - psutil missing or access denied: report "unavailable"
        return None


def os_peak_rss_bytes() -> int | None:
    """Peak resident set size recorded by the operating system for this process."""
    try:
        import psutil
        mi = psutil.Process().memory_info()
        peak = getattr(mi, "peak_wset", None)  # Windows
        if peak:
            return int(peak)
    except Exception:  # noqa: BLE001
        pass
    try:
        import resource  # POSIX only
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(ru if sys.platform == "darwin" else ru * 1024)
    except Exception:  # noqa: BLE001
        return None


class RssSampler:
    """Background sampler: tracks the highest RSS seen while the ``with`` block runs.

    Used as a fallback/cross-check when the OS peak counter is unavailable.
    """

    def __init__(self, interval_s: float = 0.002):
        self.interval_s = interval_s
        self.peak_bytes: int = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            rss = process_rss_bytes()
            if rss and rss > self.peak_bytes:
                self.peak_bytes = rss
            time.sleep(self.interval_s)

    def __enter__(self) -> "RssSampler":
        self.peak_bytes = process_rss_bytes() or 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        rss = process_rss_bytes()
        if rss and rss > self.peak_bytes:
            self.peak_bytes = rss


def stabilize_process(pin_cpu: int | None, raise_priority: bool = True) -> dict:
    """Reduce measurement noise: optionally pin this worker to one logical CPU and raise its priority a notch.

    Both are best-effort and fully reversible (they only affect this short-lived worker process); the outcome is
    returned so it can be recorded with the measurement. Real-time priority is never used.
    """
    out: dict = {"pinned_cpu": None, "priority": "default", "notes": []}
    try:
        import psutil
        p = psutil.Process()
        if pin_cpu is not None and hasattr(p, "cpu_affinity"):
            try:
                p.cpu_affinity([int(pin_cpu)])
                out["pinned_cpu"] = int(pin_cpu)
            except (psutil.Error, OSError, ValueError) as exc:
                out["notes"].append(f"CPU pinning not applied: {exc}")
        if raise_priority:
            try:
                if sys.platform == "win32":
                    p.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
                    out["priority"] = "above-normal"
                else:
                    p.nice(-1)
                    out["priority"] = "nice -1"
            except (psutil.Error, OSError, PermissionError) as exc:
                out["notes"].append(f"Priority not raised: {exc}")
    except Exception as exc:  # noqa: BLE001
        out["notes"].append(f"Stabilisation unavailable: {exc}")
    return out


def default_pin_cpu(logical: int | None, physical: int | None) -> int | None:
    """Pick one logical CPU: the first hardware thread of the second physical core when possible
    (avoids CPU 0, which tends to service interrupts). ``None`` = do not pin."""
    if not logical or logical < 2:
        return None
    if physical and logical >= 2 * physical and physical >= 2:
        return 2
    return 1 if logical >= 3 else 0
