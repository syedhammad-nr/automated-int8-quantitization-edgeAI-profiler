"""Shared fixtures. A tiny real CNN is trained once per session (a few seconds, NumPy only) so every test
works with genuine ONNX files and genuinely labelled data - no network, no downloads."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def assets(tmp_path_factory) -> dict[str, Path]:
    from core.sample_models import (DATASET_DESCRIPTION, build_onnx, make_shapes_dataset, save_dataset_npz, train_cnn)
    d = tmp_path_factory.mktemp("assets")
    easy = dict(noise=0.08, salt_p=0.0)          # low-noise variant of the synthetic task so a tiny net learns it in seconds
    net, info = train_cnn(width=1, epochs=6, n_per_class_train=100, seed=11, **easy)
    model = build_onnx(net, d / "tiny_cnn.onnx", info)
    ex, ey = make_shapes_dataset(20, seed=2, **easy)
    cx, cy = make_shapes_dataset(10, seed=3, **easy)
    save_dataset_npz(d / "eval.npz", ex, ey, DATASET_DESCRIPTION, seed=2)
    save_dataset_npz(d / "calib.npz", cx, cy, DATASET_DESCRIPTION, seed=3)
    # an unlabelled calibration archive (images only)
    np.savez(d / "unlabelled.npz", images=cx)
    # a dataset with the wrong image size (to test the resize / error paths)
    np.savez(d / "wrong_size.npz", images=np.zeros((4, 8, 8), dtype=np.float32), labels=np.zeros(4, dtype=np.int64))
    return {"model": model, "eval": d / "eval.npz", "calib": d / "calib.npz", "unlabelled": d / "unlabelled.npz",
            "wrong_size": d / "wrong_size.npz", "dir": d}


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    """Isolated application home; workers run in-process for speed unless a test opts in to subprocesses."""
    monkeypatch.setenv("EDGEQUANT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("EDGEQUANT_ISOLATE_WORKERS", "0")
    return tmp_path / "home"


@pytest.fixture
def ctx(home):
    from core.context import AppContext
    return AppContext.create()


@pytest.fixture
def registered(ctx, assets):
    """(context, baseline model record) with the tiny CNN registered."""
    rec, created = ctx.library.register_path(assets["model"], source="local", copy=False)
    assert created
    return ctx, rec
