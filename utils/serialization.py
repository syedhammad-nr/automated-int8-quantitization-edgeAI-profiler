"""JSON helpers. Output is always strict JSON (NaN/Infinity become ``null``) and never uses pickle."""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def to_jsonable(o: Any, _depth: int = 0) -> Any:
    if _depth > 60:
        return str(o)
    if o is None or isinstance(o, (str, bool)):
        return o
    if isinstance(o, (int,)) and not isinstance(o, bool):
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.ndarray):
        if o.size > 100_000:
            raise ValueError("Refusing to serialise a very large array into JSON.")
        return to_jsonable(o.tolist(), _depth + 1)
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, frozenset)):
        return [to_jsonable(v, _depth + 1) for v in sorted(o, key=str)]
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return to_jsonable(dataclasses.asdict(o), _depth + 1)
    if isinstance(o, dict):
        return {str(k): to_jsonable(v, _depth + 1) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v, _depth + 1) for v in o]
    if isinstance(o, bytes):
        return f"<{len(o)} bytes>"
    return str(o)


def dumps(o: Any, **kw: Any) -> str:
    return json.dumps(to_jsonable(o), allow_nan=False, **kw)


def loads(s: str | bytes | None, default: Any = None) -> Any:
    if s is None or s == "":
        return default
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return default


def write_json(path: Path, o: Any, indent: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(dumps(o, indent=indent), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default
