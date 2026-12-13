"""Generate the sample ONNX model and its synthetic labelled datasets.

Usage (from the project root, inside the virtual environment):

    python scripts/create_demo_model.py            # create if missing
    python scripts/create_demo_model.py --force    # regenerate everything

Outputs (all git-ignored):
    data/samples/shapes_cnn_fp32.onnx      FP32 CNN trained with NumPy
    data/samples/shapes_eval.npz           1000 labelled evaluation images (synthetic)
    data/calibration/shapes_calibration.npz  200 calibration images (synthetic, different seed)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import get_settings  # noqa: E402
from core.sample_models import ensure_sample_assets  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="regenerate even if files exist")
    parser.add_argument("--width", type=int, default=4, help="channel multiplier (default 4 -> 32/64/128 channels)")
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    s = get_settings()
    s.ensure_dirs()
    manifest = ensure_sample_assets(
        s.samples_dir, s.calibration_dir, force=args.force, width=args.width, epochs=args.epochs,
        progress=lambda f, m: print(f"[{f * 100:5.1f}%] {m}"),
    )
    print("Done.")
    print(f"  model        : {s.samples_dir / manifest['model_file']}")
    print(f"  eval set     : {s.samples_dir / manifest['eval_file']} ({manifest['eval_samples']} samples)")
    print(f"  calibration  : {s.calibration_dir / manifest['calibration_file']} ({manifest['calibration_samples']} samples)")
    print(f"  NumPy reference top-1 on eval set: {manifest['numpy_reference_top1_on_eval']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
