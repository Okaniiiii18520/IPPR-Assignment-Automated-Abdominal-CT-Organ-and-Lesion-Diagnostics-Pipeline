"""Member 1 plugin for the group prototype (organ: liver, LiTS).

Wraps the full member-1 pipeline (src/): Phase 1 (selected enhancement) ->
Phase 2 (liver segmentation) -> Phase 3 (features + Liver / Tumour classifiers).
Works on 8-bit grey images only (no HU).

Required by the app:  segment()
Optional (extra pages): phase1(), phase2(), review()
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.enhance import ALGORITHMS, LABELS, apply_algorithm  # noqa: E402
from src.imaging import body_mask, bright_mask  # noqa: E402
from src.metrics import cnr, dice, iou, psnr, ring  # noqa: E402
from src.pipeline import load_member_models, run_slice  # noqa: E402

ORGANS = ["liver", "tumour"]
STRATEGIES = {"A": ("Multi-Otsu thresholding", "thresholding"), "B": ("Seeded region growing", "region-based")}
# Environment overrides are only used by the tests / alternative data folders.
CONFIG = os.environ.get("MEMBER1_CONFIG", "configs/member1.yaml")
DATA_DIR = os.environ.get("MEMBER1_DATA_DIR")


@lru_cache(maxsize=1)
def _setup():
    cfg = load_config(CONFIG, DATA_DIR)
    try:
        bundle, calib = load_member_models(cfg)
    except Exception:          # noqa: BLE001  (model saved by another scikit-learn version)
        from src.config import calibration_path, load_json
        p = calibration_path(cfg)
        bundle, calib = None, (load_json(p) if p.exists() else {})
    return cfg, bundle, calib


def summary() -> dict:
    """Short description of this member's choices (overview page)."""
    cfg, bundle, _ = _setup()
    sel = cfg["phase1"]["selected"]
    return {"Organ": "Liver (+ tumour yes/no)",
            "Phase 1 - enhancement": f"{LABELS[sel]} (best of 6)",
            "Phase 2 - segmentation": f"{STRATEGIES[cfg['liver']['strategy']][0]} + morphology",
            "Phase 3 - classification": "SVM / k-NN on 20 features" + ("" if bundle else " (model not loaded)")}


def segment(image: np.ndarray, spacing: float = 1.0, image_id=None) -> dict:
    """image: uint8 grey original (no HU); spacing: mm per pixel (areas only)."""
    cfg, bundle, calib = _setup()
    o = run_slice(image, cfg, calib, spacing, bundle)
    sel = LABELS.get(cfg["phase1"]["selected"], cfg["phase1"]["selected"])
    # The mask shown and scored is the Phase 2 SEGMENTATION (same as the Dice in phase2_summary.csv).
    # The Phase 3 classifier's yes/no is reported separately, so a classification mistake does not
    # change the segmentation score.
    info = {"Liver area (cm2)": round(float(o["liver"].sum()) * spacing * spacing / 100, 1)}
    if bundle is not None:
        info.update({"Diagnosis": o["diagnosis"], "Liver present (classifier)": "yes" if o["pred_liver"] else "no",
                     "Tumour present (classifier)": "yes" if o["pred_tumour"] else "no"})
        if not o["pred_liver"] and o["liver"].any():
            info["Note"] = "the classifier rejected the segmented region: it says this image has no liver"
    else:
        info["Classifier"] = "not trained / not loadable - run experiments/run_phase3.py"
    # Tumour mask = the dark lesion candidates found inside the liver (Phase 2 tumour step); shown so the
    # prototype can display each organ separately and all organs together (brief 7.2).
    return {"masks": {"liver": o["liver"], "tumour": o["lesion_mask"]},
            "info": info,
            "features": o["features"],
            "steps": {"original": o["original"], f"Phase 1: {sel}": o["enhanced"]}}


def phase1(image: np.ndarray, gt: np.ndarray | None = None) -> list[dict]:
    """The six enhancement algorithms on this image, with PSNR (and CNR if gt is given)."""
    cfg, _, _ = _setup()
    body = body_mask(image, cfg.get("body_grey", 0))
    rows = []
    for name, cat in ALGORITHMS.items():
        out = apply_algorithm(name, image, body, cfg)
        r = {"name": name, "label": LABELS[name], "category": cat, "image": out,
             "psnr": psnr(image, out), "selected": name == cfg["phase1"]["selected"]}
        if gt is not None and gt.any():
            r["cnr"] = cnr(out, gt, ring(gt, 10))
        rows.append(r)
    return rows


def phase2(image: np.ndarray, gt: np.ndarray | None = None) -> list[dict]:
    """Both segmentation algorithms (A, B) on this image's Phase 1 output."""
    from src.segment_liver import segment_liver
    cfg, _, calib = _setup()
    body = body_mask(image, cfg.get("body_grey", 0))
    enh = apply_algorithm(cfg["phase1"]["selected"], image, body, cfg)
    bright = bright_mask(image, body, cfg.get("bright_grey", 235))
    rows = []
    for s, (label, cat) in STRATEGIES.items():
        for morph in (True, False):
            m = segment_liver(enh, body, cfg, s, calib, use_morph=morph, bone=bright)["mask"]
            r = {"name": s, "label": label + ("" if morph else " (no morphology)"), "category": cat, "mask": m,
                 "final": s == cfg["liver"]["strategy"] and morph, "morphology": morph}
            if gt is not None and gt.any():
                r.update({"dice": dice(m, gt), "iou": iou(m, gt)})
            rows.append(r)
    return rows


def review(image_id: str) -> dict:
    """Metrics + verdict + reason for one of this member's own images (test-image page)."""
    from src.dataset import load_manifest, load_slice
    from src.review import review_image
    cfg, bundle, calib = _setup()
    df = load_manifest(cfg["paths"]["data_dir"])
    sl = load_slice(df[df.slice_id == image_id].iloc[0], cfg["paths"]["data_dir"])
    o = run_slice(sl["image"], cfg, calib, sl["spacing"], bundle)
    return review_image(sl, o, cfg, calib) if bundle is not None else {"reasons": "classifier not loaded"}
