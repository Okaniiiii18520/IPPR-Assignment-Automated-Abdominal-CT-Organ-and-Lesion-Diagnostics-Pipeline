"""GLCM texture per angle (report table: "GLCM feature analysis").

For every TRAINING image with liver, the Phase 2 liver mask (final pipeline) is
taken and the five GLCM properties are computed at 0, 45, 90 and 135 degrees
(distances 1 and 2 averaged) on the original 8-bit image. The table gives the mean
for tumour-free and tumour-bearing livers, so direction effects and the
healthy/tumour difference can be discussed.

Writes results/glcm_per_angle.csv
Run:  python experiments/glcm_angles.py [--data-dir data]
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from _common import parse_args
from src.config import calibration_path, load_config, load_json
from src.dataset import iter_slices, load_manifest
from src.features import GLCM_PROPS, glcm_per_angle
from src.pipeline import run_slice


def main(argv=None):
    args = parse_args(__doc__, argv)
    cfg = load_config(args.config, args.data_dir)
    res = Path(cfg["paths"]["results_dir"])
    calib = load_json(calibration_path(cfg)) if calibration_path(cfg).exists() else {}
    df = load_manifest(cfg["paths"]["data_dir"])
    df = df[(df.split == "train") & (df.has_liver == 1)]
    rows = []
    for sl in iter_slices(df, cfg["paths"]["data_dir"]):
        o = run_slice(sl["image"], cfg, calib, sl["spacing"])
        if o["liver"].sum() < 50:
            continue
        g = glcm_per_angle(o["original"], o["liver"], cfg["features"]["glcm_levels"], cfg["features"]["glcm_distances"])
        rows.append({"image_id": sl["id"], "tumour": int(sl["tumour_gt"].any()), **g})
    d = pd.DataFrame(rows)
    out = []
    for prop in GLCM_PROPS:
        for tum, name in ((0, "healthy"), (1, "tumour")):
            sub = d[d.tumour == tum]
            out.append({"property": prop, "group": name, "n_images": len(sub),
                        **{f"{a} deg": sub[f"{prop}_{a}"].mean() for a in (0, 45, 90, 135)}})
    t = pd.DataFrame(out)
    t.to_csv(res / "glcm_per_angle.csv", index=False)
    pd.set_option("display.width", 160)
    print(t.round(3).to_string(index=False))
    return t


if __name__ == "__main__":
    main()
