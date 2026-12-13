"""Input validation and path-safety helpers.

Uploaded models, datasets and user-supplied paths are treated as untrusted.
Nothing here executes uploaded content; it only checks names, sizes and paths.
"""
from __future__ import annotations

import hashlib
import re
import urllib.parse
from pathlib import Path

ALLOWED_MODEL_EXTENSIONS = (".onnx",)
ALLOWED_DATASET_EXTENSIONS = (".npz",)
ALLOWED_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")

_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


class ValidationError(ValueError):
    """Raised when user input fails validation. The message is safe to show in the UI."""


def safe_filename(name: str, default: str = "file", max_len: int = 96) -> str:
    """Return a filename with no directory components or unsafe characters."""
    if not isinstance(name, str):
        raise ValidationError("File name must be text.")
    # Drop any directory part, including both separators and drive prefixes.
    base = re.split(r"[\\/]", name.strip())[-1]
    base = base.replace(":", "_")
    base = _SAFE_CHARS.sub("_", base).strip("._ ")
    if not base:
        base = default
    stem, dot, ext = base.rpartition(".")
    if not dot:
        stem, ext = base, ""
    if stem.upper() in _WINDOWS_RESERVED:
        stem = f"_{stem}"
    if len(stem) > max_len:
        stem = stem[:max_len]
    return f"{stem}.{ext}" if ext else stem


def ensure_within(base: Path, candidate: Path) -> Path:
    """Resolve ``candidate`` and require it to be inside ``base`` (blocks ``..`` traversal)."""
    base_r = Path(base).resolve()
    cand_r = Path(candidate).resolve()
    try:
        cand_r.relative_to(base_r)
    except ValueError as exc:
        raise ValidationError(
            f"Path escapes the allowed directory: {candidate} is not inside {base}."
        ) from exc
    return cand_r


def validate_extension(path: Path | str, allowed: tuple[str, ...]) -> None:
    ext = Path(str(path)).suffix.lower()
    if ext not in allowed:
        raise ValidationError(
            f"Unsupported file type '{ext or '(none)'}'. Allowed: {', '.join(allowed)}."
        )


def validate_size(num_bytes: int, max_bytes: int, what: str = "File") -> None:
    if num_bytes <= 0:
        raise ValidationError(f"{what} is empty.")
    if num_bytes > max_bytes:
        raise ValidationError(
            f"{what} is {num_bytes / 1024 / 1024:.1f} MB which exceeds the configured limit of "
            f"{max_bytes / 1024 / 1024:.0f} MB. Raise the limit in Settings if this is intentional."
        )


def validate_local_file(raw_path: str | Path, allowed_ext: tuple[str, ...], max_bytes: int,
                        what: str = "File") -> Path:
    """Validate a user-typed local path and return the resolved Path."""
    if raw_path is None or not str(raw_path).strip():
        raise ValidationError(f"{what} path is empty.")
    text = str(raw_path).strip().strip('"').strip("'")
    if "\x00" in text:
        raise ValidationError("Path contains an invalid null character.")
    p = Path(text).expanduser()
    try:
        p = p.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValidationError(f"{what} not found: {text}") from exc
    if not p.is_file():
        raise ValidationError(f"{what} path is not a regular file: {p}")
    validate_extension(p, allowed_ext)
    validate_size(p.stat().st_size, max_bytes, what)
    return p


def validate_local_dir(raw_path: str | Path, what: str = "Directory") -> Path:
    if raw_path is None or not str(raw_path).strip():
        raise ValidationError(f"{what} path is empty.")
    text = str(raw_path).strip().strip('"').strip("'")
    if "\x00" in text:
        raise ValidationError("Path contains an invalid null character.")
    try:
        p = Path(text).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValidationError(f"{what} not found: {text}") from exc
    if not p.is_dir():
        raise ValidationError(f"{what} path is not a directory: {p}")
    return p


def validate_download_url(url: str, allowed_ext: tuple[str, ...] = ALLOWED_MODEL_EXTENSIONS) -> urllib.parse.ParseResult:
    """Only plain https URLs that point to an allowed file type are accepted."""
    if not url or not url.strip():
        raise ValidationError("URL is empty.")
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme != "https":
        raise ValidationError("Only https:// URLs are accepted for downloads.")
    if not parsed.hostname:
        raise ValidationError("URL has no host name.")
    if parsed.username or parsed.password:
        raise ValidationError("URLs containing credentials are not accepted.")
    host = parsed.hostname.lower()
    if host in {"localhost"} or host.endswith(".local") or re.fullmatch(r"[\d.]+|\[?[0-9a-f:]+\]?", host):
        raise ValidationError("Downloads from local or raw-IP hosts are blocked.")
    if Path(parsed.path).suffix.lower() not in allowed_ext:
        raise ValidationError(f"URL must point to a file of type {', '.join(allowed_ext)}.")
    return parsed


def sha256_file(path: Path | str, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def short_hash(h: str | None, n: int = 12) -> str:
    return (h or "")[:n] if h else "—"


def clamp_int(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(value)))
