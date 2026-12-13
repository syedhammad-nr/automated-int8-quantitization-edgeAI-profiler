"""Human-readable formatting helpers. All of them tolerate ``None`` / NaN (missing data)."""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

MISSING = "—"


def _is_missing(v: Any) -> bool:
    if v is None:
        return True
    try:
        return isinstance(v, float) and math.isnan(v)
    except TypeError:
        return False


def fmt_bytes(n: float | int | None) -> str:
    if _is_missing(n):
        return MISSING
    n = float(n)
    if abs(n) < 1024:
        return f"{n:.0f} B"
    for unit in ("KB", "MB", "GB", "TB"):
        n /= 1024
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.2f} {unit}" if abs(n) < 10 else f"{n:.1f} {unit}"
    return MISSING


def fmt_ms(v: float | None, digits: int = 3) -> str:
    if _is_missing(v):
        return MISSING
    v = float(v)
    if v >= 100:
        digits = 1
    elif v >= 10:
        digits = 2
    return f"{v:.{digits}f} ms"


def fmt_num(v: float | int | None, digits: int = 2) -> str:
    if _is_missing(v):
        return MISSING
    if isinstance(v, int):
        return f"{v:,}"
    return f"{float(v):,.{digits}f}"


def fmt_pct(v: float | None, digits: int = 1, signed: bool = False) -> str:
    if _is_missing(v):
        return MISSING
    return f"{float(v):+.{digits}f}%" if signed else f"{float(v):.{digits}f}%"


def fmt_count(v: int | float | None) -> str:
    """Compact count: 25.5M, 12.3K."""
    if _is_missing(v):
        return MISSING
    v = float(v)
    for suffix, scale in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(v) >= scale:
            return f"{v / scale:.1f}{suffix}"
    return f"{v:.0f}"


def fmt_duration(seconds: float | None) -> str:
    if _is_missing(seconds):
        return MISSING
    s = float(seconds)
    if s < 1:
        return f"{s * 1000:.0f} ms"
    if s < 60:
        return f"{s:.1f} s"
    m, s = divmod(s, 60)
    return f"{int(m)} min {s:.0f} s"


def fmt_shape(shape: list | tuple | None) -> str:
    if shape is None:
        return MISSING
    return "[" + ", ".join(str(d) if d is not None else "?" for d in shape) + "]"


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def fmt_ts(iso: str | None) -> str:
    if not iso:
        return MISSING
    try:
        return datetime.fromisoformat(iso).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return str(iso)


def safe_div(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    try:
        if b == 0 or math.isnan(a) or math.isnan(b):
            return None
    except TypeError:
        return None
    return a / b
