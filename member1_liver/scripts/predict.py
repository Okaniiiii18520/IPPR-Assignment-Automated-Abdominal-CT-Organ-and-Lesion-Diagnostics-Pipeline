"""Run the trained pipeline on new CT images: original image -> final diagnostic class.

    python scripts/predict.py data/case002_s450.png --out predictions
    python scripts/predict.py some_folder_with_pngs --out predictions

Input: 8-bit grey images (.png / .jpg), one file or a folder (no HU - lecture 3 Dec).
Outputs per image: <id>_liver.png (mask), <id>_overlay.png (transparent outline over the
original) and a row in predictions.csv (Liver / Tumour prediction, diagnosis, liver area,
F1..F20 features). Requires models/ from experiments/run_phase2.py and run_phase3.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import calibration_path, load_config, model_path  # noqa: E402
from src.pipeline import load_member_models, run_slice  # noqa: E402
from src.viz import mask_image, overlay  # noqa: E402

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
SKIP = ("_liver", "_tumour", "_overlay", "_mask")


def load_inputs(path: Path):
    """Yield (id, uint8 image) for each input image."""
    files = sorted(f for f in path.iterdir() if f.suffix.lower() in EXT and not f.stem.endswith(SKIP)
                   and not f.name.startswith("_")) if path.is_dir() else [path]
    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"! cannot read {f}")
            continue
        yield f.stem, img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--spacing", type=float, default=1.0, help="pixel spacing in mm (for areas only)")
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--config", default="configs/member1.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if not model_path(cfg).exists() or not calibration_path(cfg).exists():
        sys.exit("Train first: python experiments/run_phase2.py && python experiments/run_phase3.py")
    bundle, calib = load_member_models(cfg)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for sid, img in load_inputs(Path(args.input)):
        spacing = args.spacing
        o = run_slice(img, cfg, calib, spacing, bundle)
        cv2.imwrite(str(out_dir / f"{sid}_liver.png"), mask_image(o["liver_final"]))
        ov = overlay(o["original"], o["liver_final"], None)
        cv2.imwrite(str(out_dir / f"{sid}_overlay.png"), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
        rows.append({"image": sid, "Liver": o["pred_liver"], "Tumour": o["pred_tumour"], "diagnosis": o["diagnosis"],
                     "liver_area_cm2": float(o["liver_final"].sum() * spacing ** 2 / 100), **o["features"]})
        print(f"{sid}: {o['diagnosis']} (liver {rows[-1]['liver_area_cm2']:.0f} cm2)")
    pd.DataFrame(rows).to_csv(out_dir / "predictions.csv", index=False)
    print(f"Saved masks, overlays and predictions.csv to {out_dir}/")


if __name__ == "__main__":
    main()
