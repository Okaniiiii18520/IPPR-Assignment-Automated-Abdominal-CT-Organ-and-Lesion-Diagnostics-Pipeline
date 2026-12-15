"""Make a SYNTHETIC phantom dataset for smoke-testing the code (NOT for results).

Generates fake abdominal CT slices in the same format as scripts/export_lits.py
(8-bit <id>.png + liver/tumour masks + manifest.csv) so every script and the app can be
run end to end before the real LiTS data is downloaded.

    python scripts/make_synthetic.py --out data_synthetic
    python experiments/run_all.py --data-dir data_synthetic

Never report numbers from this data - it only proves the pipeline runs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.imaging import to_uint8  # noqa: E402


def phantom(rng: np.random.Generator, size: int = 256, n_tumours: int = 1, with_liver: bool = True):
    raw = np.full((size, size), -1000.0, np.float32)                     # air
    c = size // 2
    body = np.zeros((size, size), np.uint8)
    cv2.ellipse(body, (c, c), (int(size * .42), int(size * .32)), 0, 0, 360, 1, -1)
    raw[body > 0] = -90                                                  # fat
    inner = np.zeros_like(body)
    cv2.ellipse(inner, (c, c + 4), (int(size * .37), int(size * .27)), 0, 0, 360, 1, -1)
    raw[inner > 0] = 35                                                  # muscle / bowel
    # Liver on the image LEFT (patient's right), slightly irregular.
    liver = np.zeros_like(body)
    lx, ly = int(c - size * .17 + rng.integers(-6, 6)), int(c - size * .05 + rng.integers(-6, 6))
    cv2.ellipse(liver, (lx, ly), (int(size * .16), int(size * .13)), int(rng.integers(-20, 20)), 0, 360, 1, -1)
    # Stomach touching the liver via a thin bridge (what opening must cut).
    stomach = np.zeros_like(body)
    sx = int(c + size * .1)
    cv2.ellipse(stomach, (sx, ly - 10), (int(size * .08), int(size * .07)), 0, 0, 360, 1, -1)
    cv2.line(stomach, (lx + int(size * .15), ly - 6), (sx - int(size * .07), ly - 10), 1, 3)
    raw[stomach > 0] = 95
    if with_liver:
        raw[liver > 0] = 100                                             # contrast-enhanced liver
    else:                                 # slice below the liver: bowel/fat only
        liver[:] = 0
        n_tumours = 0
    # Spine (bright bone) posterior-centre.
    cv2.circle(raw, (c, c + int(size * .2)), int(size * .045), 700, -1)
    # Aorta and kidneys with contrast (bright) - like real slices, > 1 % of the body is bright.
    cv2.circle(raw, (c + 8, c + int(size * .11)), int(size * .03), 250, -1)
    for kx in (c - int(size * .2), c + int(size * .2)):
        cv2.ellipse(raw, (kx, c + int(size * .15)), (int(size * .05), int(size * .07)), 0, 0, 360, 180, -1)
    tumour = np.zeros_like(body)
    for _ in range(n_tumours):
        tx = lx + int(rng.integers(-15, 15))
        ty = ly + int(rng.integers(-12, 12))
        r = int(rng.integers(5, 12))
        cv2.circle(tumour, (tx, ty), r, 1, -1)
    tumour &= liver
    raw[tumour > 0] = 45                                                 # hypodense lesion
    raw += rng.normal(0, 12, raw.shape).astype(np.float32)                # CT noise
    raw = cv2.GaussianBlur(raw, (3, 3), 0.7)
    return to_uint8(np.clip(raw, -1024, 3071)), liver.astype(bool), tumour.astype(bool)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synthetic")
    ap.add_argument("--cases", type=int, default=8)
    ap.add_argument("--slices", type=int, default=7)
    ap.add_argument("--no-liver", type=int, default=2, help="extra slices without liver per case")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows = []
    for ci in range(args.cases):
        case = f"synth{ci:02d}"
        for k in range(args.slices + args.no_liver):
            has_liver = k < args.slices
            n_t = 0 if (k >= args.slices - 2 or not has_liver) else int(rng.integers(1, 3))
            img, liver, tumour = phantom(rng, n_tumours=n_t, with_liver=has_liver)
            sid = f"{case}_s{k:03d}"
            cv2.imwrite(str(out / f"{sid}.png"), img)
            cv2.imwrite(str(out / f"{sid}_liver.png"), liver.astype(np.uint8) * 255)
            cv2.imwrite(str(out / f"{sid}_tumour.png"), tumour.astype(np.uint8) * 255)
            rows.append({"slice_id": sid, "case": case, "slice": k,
                         "tag": "no_liver" if not has_liver else "tumour" if n_t else "healthy",
                         "has_liver": int(has_liver), "has_tumour": int(tumour.any()), "liver_px": int(liver.sum()),
                         "tumour_px": int(tumour.sum()), "spacing_mm": 1.5})
    df = pd.DataFrame(rows)
    cases = sorted(df.case.unique())
    test = set(cases[-int(np.ceil(0.3 * len(cases))):])
    df["split"] = np.where(df.case.isin(test), "test", "train")
    df.to_csv(out / "manifest.csv", index=False)
    print(f"Wrote {len(df)} synthetic slices ({len(cases)} cases) to {out}/ - smoke testing only.")


if __name__ == "__main__":
    main()
