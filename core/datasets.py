"""Dataset adapters used for calibration and accuracy evaluation.

Supported on-disk formats (documented in the README):

1. ``.npz`` image archive
   * ``images``  uint8 or float array, ``(N,H,W)``, ``(N,H,W,C)`` or ``(N,C,H,W)``
   * ``labels``  int array ``(N,)`` (optional for calibration, required for accuracy)
   * ``class_names`` optional string array
2. ``.npz`` tensor archive for non-image models - one array per model input, keyed by the
   input name, first axis = samples (optionally ``labels``).
3. Folder of images - ``root/<class_name>/*.png|jpg|jpeg|bmp`` (labelled) or a flat folder of
   images (unlabelled, calibration only).

Arrays are loaded with ``allow_pickle=False`` - pickled object arrays are rejected.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from utils.validation import (ALLOWED_IMAGE_EXTENSIONS, ValidationError, sha256_file,
                              validate_extension, validate_size)

IMAGE_KEYS = ("images", "x", "data")
LABEL_KEYS = ("labels", "y", "targets")
_RESERVED_KEYS = {"labels", "y", "targets", "class_names", "description", "seed", "layout"}


@dataclass
class PreprocessConfig:
    """How raw samples become model input tensors (NCHW float32 for image models)."""
    height: int = 28
    width: int = 28
    channels: int = 1
    scale: float | None = None     # None -> auto: 1/255 for uint8, 1.0 for float arrays
    mean: tuple[float, ...] = (0.0,)
    std: tuple[float, ...] = (1.0,)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["mean"], d["std"] = list(self.mean), list(self.std)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PreprocessConfig":
        return cls(
            height=int(d.get("height", 28)), width=int(d.get("width", 28)), channels=int(d.get("channels", 1)),
            scale=None if d.get("scale") is None else float(d["scale"]),
            mean=tuple(float(v) for v in d.get("mean", (0.0,))),
            std=tuple(float(v) for v in d.get("std", (1.0,))),
        )

    def validate(self) -> None:
        if self.height < 1 or self.width < 1 or self.channels not in (1, 3):
            raise ValidationError("Preprocessing: height/width must be >= 1 and channels must be 1 or 3.")
        for name, seq in (("mean", self.mean), ("std", self.std)):
            if len(seq) not in (1, self.channels):
                raise ValidationError(f"Preprocessing: {name} needs 1 or {self.channels} values.")
        if any(s == 0 for s in self.std):
            raise ValidationError("Preprocessing: std must be non-zero.")

    @classmethod
    def from_model_input(cls, input_info: dict[str, Any]) -> "PreprocessConfig | None":
        """Derive size/channels from an NCHW float image input; ``None`` if it is not one."""
        shape = input_info.get("shape")
        if not shape or len(shape) != 4 or input_info.get("dtype") not in ("FLOAT", "FLOAT16", "DOUBLE"):
            return None
        _, c, h, w = shape
        if not (isinstance(c, int) and c in (1, 3) and isinstance(h, int) and isinstance(w, int)):
            return None
        return cls(height=h, width=w, channels=c)


@dataclass
class DatasetInfo:
    kind: str                     # npz-images | npz-tensors | folder
    path: str
    name: str
    n_samples: int
    labeled: bool
    class_names: list[str] = field(default_factory=list)
    identifier: str = ""          # content hash
    description: str = ""
    synthetic: bool = False
    input_keys: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ------------------------------------------------------------------ image helpers ----

def _to_nchw(images: np.ndarray, layout_hint: str | None = None) -> np.ndarray:
    if images.ndim == 3:
        return images[:, None, :, :]
    if images.ndim != 4:
        raise ValidationError(f"Image array must have 3 or 4 dimensions, got shape {images.shape}.")
    if layout_hint in ("NCHW", "NHWC"):
        return images if layout_hint == "NCHW" else images.transpose(0, 3, 1, 2)
    first, last = images.shape[1], images.shape[3]
    if last in (1, 3) and first not in (1, 3):
        return images.transpose(0, 3, 1, 2)
    return images


def _match_channels(batch: np.ndarray, channels: int, notes: set[str]) -> np.ndarray:
    c = batch.shape[1]
    if c == channels:
        return batch
    if c == 1 and channels == 3:
        notes.add("Greyscale samples replicated to 3 channels.")
        return np.repeat(batch, 3, axis=1)
    if c == 3 and channels == 1:
        notes.add("RGB samples converted to greyscale with ITU-R 601 luma weights.")
        w = np.array([0.299, 0.587, 0.114], dtype=np.float32).reshape(1, 3, 1, 1)
        return (batch.astype(np.float32) * w).sum(axis=1, keepdims=True)
    raise ValidationError(f"Cannot map {c}-channel samples to a {channels}-channel model input.")


def _resize_batch(batch: np.ndarray, h: int, w: int, notes: set[str]) -> np.ndarray:
    if batch.shape[2] == h and batch.shape[3] == w:
        return batch
    if batch.dtype != np.uint8:
        raise ValidationError(
            f"Samples are {batch.shape[2]}x{batch.shape[3]} but the model expects {h}x{w}; float arrays are not "
            "resized automatically - resize them in advance or supply uint8 images.")
    from PIL import Image
    notes.add(f"Samples resized from {batch.shape[2]}x{batch.shape[3]} to {h}x{w} (bilinear).")
    out = np.empty((batch.shape[0], batch.shape[1], h, w), dtype=np.uint8)
    for i in range(batch.shape[0]):
        for c in range(batch.shape[1]):
            out[i, c] = np.asarray(Image.fromarray(batch[i, c]).resize((w, h), Image.BILINEAR))
    return out


def apply_preprocess(batch_nchw: np.ndarray, cfg: PreprocessConfig, notes: set[str] | None = None) -> np.ndarray:
    notes = notes if notes is not None else set()
    b = _match_channels(batch_nchw, cfg.channels, notes)
    b = _resize_batch(b, cfg.height, cfg.width, notes)
    scale = cfg.scale if cfg.scale is not None else (1.0 / 255.0 if b.dtype == np.uint8 else 1.0)
    x = b.astype(np.float32) * np.float32(scale)
    mean = np.asarray(cfg.mean, dtype=np.float32).reshape(1, -1, 1, 1)
    std = np.asarray(cfg.std, dtype=np.float32).reshape(1, -1, 1, 1)
    return np.ascontiguousarray((x - mean) / std, dtype=np.float32)


# ---------------------------------------------------------------------- datasets ----

class Dataset:
    info: DatasetInfo

    def feeds(self, model_inputs: list[dict[str, Any]], preprocess: PreprocessConfig | None, batch_size: int,
              limit: int | None = None, seed: int | None = None
              ) -> Iterator[tuple[dict[str, np.ndarray], np.ndarray | None]]:
        raise NotImplementedError

    def labels(self) -> np.ndarray | None:
        return None

    @property
    def n(self) -> int:
        return self.info.n_samples

    def _select(self, limit: int | None, seed: int | None) -> np.ndarray:
        idx = np.arange(self.n)
        if seed is not None:
            idx = np.random.default_rng(seed).permutation(self.n)
        if limit is not None:
            idx = idx[:limit]
        return idx


class NpzDataset(Dataset):
    def __init__(self, path: Path, max_bytes: int):
        validate_extension(path, (".npz",))
        validate_size(path.stat().st_size, max_bytes, "Dataset file")
        try:
            with np.load(str(path), allow_pickle=False) as z:
                self._arrays = {k: z[k] for k in z.files}
        except ValueError as exc:
            raise ValidationError(f"Could not load '{path.name}' without pickle support: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise ValidationError(f"'{path.name}' is not a readable .npz archive: {exc}") from exc

        arrays = self._arrays
        self._labels = next((np.asarray(arrays[k]).reshape(-1).astype(np.int64) for k in LABEL_KEYS if k in arrays), None)
        image_key = next((k for k in IMAGE_KEYS if k in arrays), None)
        layout = str(arrays["layout"]) if "layout" in arrays else None
        notes: list[str] = []
        if image_key is not None:
            img = np.asarray(arrays[image_key])
            if img.dtype == object or img.ndim not in (3, 4):
                raise ValidationError(f"'{image_key}' must be a numeric array with 3 or 4 dimensions, got {img.shape}.")
            self._images = _to_nchw(img, layout)
            n, kind, keys = int(self._images.shape[0]), "npz-images", []
        else:
            keys = [k for k in arrays if k not in _RESERVED_KEYS]
            if not keys:
                raise ValidationError("The .npz contains no 'images' array and no input tensors.")
            ns = {int(np.asarray(arrays[k]).shape[0]) for k in keys}
            if len(ns) != 1:
                raise ValidationError(f"Input arrays have different sample counts: {sorted(ns)}.")
            n, kind = ns.pop(), "npz-tensors"
        if self._labels is not None and self._labels.shape[0] != n:
            raise ValidationError(f"labels has {self._labels.shape[0]} entries but there are {n} samples.")
        names = [str(c) for c in arrays["class_names"]] if "class_names" in arrays else []
        desc = str(arrays["description"]) if "description" in arrays else ""
        self.info = DatasetInfo(
            kind=kind, path=str(path), name=path.name, n_samples=n, labeled=self._labels is not None,
            class_names=names, identifier=sha256_file(path), description=desc,
            synthetic="SYNTHETIC" in desc.upper(), input_keys=keys, notes=notes,
        )

    def labels(self) -> np.ndarray | None:
        return self._labels

    def feeds(self, model_inputs, preprocess, batch_size, limit=None, seed=None):
        idx = self._select(limit, seed)
        if self.info.kind == "npz-images":
            if len(model_inputs) != 1:
                raise ValidationError("An image archive can only feed a model with exactly one input.")
            if preprocess is None:
                raise ValidationError("Image datasets need a preprocessing configuration.")
            preprocess.validate()
            name = model_inputs[0]["name"]
            notes: set[str] = set()
            for s in range(0, len(idx), batch_size):
                sel = np.sort(idx[s:s + batch_size]) if seed is None else idx[s:s + batch_size]
                x = apply_preprocess(self._images[sel], preprocess, notes)
                self.info.notes = sorted(set(self.info.notes) | notes)
                yield {name: x}, (self._labels[sel] if self._labels is not None else None)
        else:
            wanted = [i["name"] for i in model_inputs]
            missing = [w for w in wanted if w not in self._arrays]
            if missing:
                raise ValidationError(
                    f"Dataset has no array for model input(s) {missing}. Available keys: {self.info.input_keys}.")
            for s in range(0, len(idx), batch_size):
                sel = np.sort(idx[s:s + batch_size]) if seed is None else idx[s:s + batch_size]
                feed = {}
                for inp in model_inputs:
                    arr = np.asarray(self._arrays[inp["name"]])[sel]
                    feed[inp["name"]] = arr
                yield feed, (self._labels[sel] if self._labels is not None else None)


class FolderDataset(Dataset):
    def __init__(self, root: Path, max_bytes: int):
        if not root.is_dir():
            raise ValidationError(f"Dataset folder not found: {root}")
        subdirs = sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))
        files: list[Path] = []
        labels: list[int] = []
        names: list[str] = []
        class_dirs = [d for d in subdirs if any(f.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS for f in d.iterdir())]
        if class_dirs:
            for ci, d in enumerate(class_dirs):
                names.append(d.name)
                for f in sorted(d.iterdir()):
                    if f.is_file() and f.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
                        files.append(f)
                        labels.append(ci)
        else:
            files = [f for f in sorted(root.iterdir()) if f.is_file() and f.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS]
        if not files:
            raise ValidationError(f"No images ({', '.join(ALLOWED_IMAGE_EXTENSIONS)}) found in {root}.")
        total = sum(f.stat().st_size for f in files)
        validate_size(total, max_bytes, "Dataset folder")
        self._files = files
        self._labels = np.asarray(labels, dtype=np.int64) if labels else None
        self.errors: list[str] = []
        h = hashlib.sha256()
        for f in files:
            h.update(f.relative_to(root).as_posix().encode())
            h.update(sha256_file(f).encode())
        self.info = DatasetInfo(
            kind="folder", path=str(root), name=root.name, n_samples=len(files), labeled=bool(labels),
            class_names=names, identifier=h.hexdigest(),
            description=("Folder of class sub-directories" if labels else "Flat folder of unlabelled images"),
        )

    def labels(self) -> np.ndarray | None:
        return self._labels

    def feeds(self, model_inputs, preprocess, batch_size, limit=None, seed=None):
        if len(model_inputs) != 1 or preprocess is None:
            raise ValidationError("Image folders need exactly one model input and a preprocessing configuration.")
        preprocess.validate()
        from PIL import Image
        name = model_inputs[0]["name"]
        idx = self._select(limit, seed)
        mode = "L" if preprocess.channels == 1 else "RGB"
        for s in range(0, len(idx), batch_size):
            sel = idx[s:s + batch_size]
            arrs, keep = [], []
            for i in sel:
                try:
                    with Image.open(self._files[i]) as im:
                        im = im.convert(mode).resize((preprocess.width, preprocess.height), Image.BILINEAR)
                        a = np.asarray(im, dtype=np.uint8)
                    arrs.append(a[None] if a.ndim == 2 else a.transpose(2, 0, 1))
                    keep.append(i)
                except Exception as exc:  # noqa: BLE001 - one bad file must not abort the run
                    self.errors.append(f"{self._files[i].name}: {type(exc).__name__}")
            if not arrs:
                continue
            x = apply_preprocess(np.stack(arrs), preprocess, set())
            keep_arr = np.asarray(keep)
            yield {name: x}, (self._labels[keep_arr] if self._labels is not None else None)


def open_dataset(path: str | Path, max_bytes: int) -> Dataset:
    p = Path(path)
    if p.is_dir():
        return FolderDataset(p, max_bytes)
    if p.is_file():
        return NpzDataset(p, max_bytes)
    raise ValidationError(f"Dataset path not found: {p}")


def dataset_summary(info: DatasetInfo) -> dict[str, Any]:
    d = info.to_dict()
    d["identifier_short"] = info.identifier[:12]
    return d


def dump_json(d: dict[str, Any]) -> str:
    return json.dumps(d, indent=2, default=str)
