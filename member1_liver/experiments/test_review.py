"""Review of every TEST image with the final pipeline (material for the video and report).

For each test image: Dice / IoU, liver and tumour predictions vs truth, a verdict
(good / acceptable / poor) and the likely reason (src/review.py). One figure per
image (original, Phase 1 output, mask, transparent outline) and a montage of all
test images with liver.

Writes results/test_review.csv, results/test_review/<Image N>_<id>.png,
results/fig/test_montage.png
Run:  python experiments/test_review.py [--data-dir data]
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from _common import parse_args
from src.config import load_config
from src.dataset import iter_slices, load_manifest
from src.pipeline import load_member_models, run_slice
from src.review import review_image
from src.viz import agreement_overlay, mask_image, overlay, save_grid


def main(argv=None):
    args = parse_args(__doc__, argv)
    cfg = load_config(args.config, args.data_dir)
    res = Path(cfg["paths"]["results_dir"])
    out_dir = res / "test_review"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle, calib = load_member_models(cfg)
    if bundle is None:
        raise SystemExit("Train first: python experiments/run_phase2.py && python experiments/run_phase3.py")
    df = load_manifest(cfg["paths"]["data_dir"])
    test = df[df.split == "test"].sort_values(["has_liver", "case", "slice_id"], ascending=[False, True, True])
    feats = res / "features.csv"
    names = dict(zip(*pd.read_csv(feats)[["image_id", "Image"]].T.values)) if feats.exists() else {}

    rows, mont, mont_t = [], [], []
    for sl in iter_slices(test, cfg["paths"]["data_dir"]):
        o = run_slice(sl["image"], cfg, calib, sl["spacing"], bundle)
        r = review_image(sl, o, cfg, calib)
        r["Image"] = names.get(sl["id"], sl["id"])
        rows.append(r)
        gt = sl["liver_gt"] if sl["liver_gt"].any() else None
        ov = overlay(o["original"], o["liver"], gt)
        truth = f"truth: liver={r['has_liver']} tumour={r['has_tumour']} | predicted: liver={r['pred_liver']} " \
                f"tumour={r['pred_tumour']}"
        dtxt = f"Dice {r['dice']:.2f}  IoU {r['iou']:.2f}" if gt is not None else "no liver in this image"
        save_grid([o["original"], o["enhanced"], mask_image(o["liver"]), ov,
                   agreement_overlay(o["original"], o["liver"], gt)],
                  ["original", f"Phase 1: {cfg['phase1']['selected']}", "Phase 2 liver mask", dtxt,
                   "yellow agree, green missed, red extra"],
                  out_dir / f"{r['Image'].replace(' ', '_')}_{sl['id']}.png", ncols=5,
                  suptitle=f"{r['Image']} ({sl['id']}) - {r['verdict'].upper()} - {truth}")
        if gt is not None:
            mont.append(ov)
            mont_t.append(f"{r['Image']}  Dice {r['dice']:.2f}\n{r['verdict']}")
    if mont:
        save_grid(mont, mont_t, res / "fig" / "test_montage.png", ncols=5,
                  suptitle="Test images with liver - red: prediction, green: ground truth")
    d = pd.DataFrame(rows)
    cols = ["Image", "image_id", "has_liver", "pred_liver", "has_tumour", "pred_tumour", "dice", "iou",
            "precision", "recall", "verdict", "reasons"]
    d = d[cols + [c for c in d.columns if c not in cols]]
    d.to_csv(res / "test_review.csv", index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 140)
    liv = d[d.has_liver == 1]
    print(f"Liver test images: mean Dice {liv.dice.mean():.3f}, mean IoU {liv.iou.mean():.3f}; "
          f"verdicts: {liv.verdict.value_counts().to_dict()}")
    print(f"Liver classification correct: {int((d.has_liver == d.pred_liver).sum())}/{len(d)}; "
          f"tumour correct: {int((d.has_tumour == d.pred_tumour).sum())}/{len(d)}")
    for _, r in d.iterrows():
        m = f"Dice {r.dice:.2f}" if r.has_liver else "no liver"
        print(f"- {r.Image} [{r.verdict}] {m}: {r.reasons}")
    print(f"Figures in {out_dir}/")


if __name__ == "__main__":
    main()
