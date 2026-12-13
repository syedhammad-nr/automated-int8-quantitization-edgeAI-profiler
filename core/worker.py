"""Worker process entry point: ``python core/worker.py <request.json> <result.json>``.

Reads a JSON request, runs the named task from ``core.tasks.TASKS`` and writes a JSON result.
Progress is reported on stdout as lines starting with ``@@PROGRESS``; everything else a library
prints to stdout is ignored by the parent.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Python puts this script's own directory (core/) first on sys.path; drop it so that modules inside
# core/ cannot shadow third-party or standard-library modules, then expose the project root instead.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _progress(frac: float, msg: str) -> None:
    print("@@PROGRESS " + json.dumps({"f": float(frac), "m": str(msg)}), flush=True)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: worker.py <request.json> <result.json>", file=sys.stderr)
        return 2
    req_path, res_path = Path(argv[1]), Path(argv[2])
    from utils.serialization import dumps  # imported after sys.path is set
    try:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        from core.tasks import TASKS
        task = req["task"]
        if task not in TASKS:
            raise KeyError(f"Unknown task '{task}'")
        data = TASKS[task](req.get("params", {}), _progress)
        out = {"ok": True, "data": data}
        code = 0
    except BaseException as exc:  # noqa: BLE001 - report everything, including SystemExit from libraries
        out = {"ok": False, "error": {"type": type(exc).__name__, "message": str(exc),
                                       "traceback": traceback.format_exc()}}
        code = 1
    try:
        res_path.write_text(dumps(out), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        res_path.write_text(json.dumps({"ok": False, "error": {"type": type(exc).__name__,
                                                               "message": f"Result not serialisable: {exc}",
                                                               "traceback": ""}}), encoding="utf-8")
        code = 1
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
