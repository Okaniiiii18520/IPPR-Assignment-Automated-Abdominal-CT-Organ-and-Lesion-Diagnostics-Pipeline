import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import classification as cls
import metrics as met
import pipeline as pipe

#=========================================================================
#Adapter: member 1's standalone pipeline (member1_liver/) in the prototype
#=========================================================================
#The pipeline in member1_liver/ has its own src/ package, config, images and trained models
#This file calls that code without copying it
#The prototype lists the pipeline only when the folder exists
PACKAGE_DIR = Path(__file__).resolve().parent.parent / "member1_liver"
#Phase 2 liver algorithms, in the order of strategies A and B
ALGORITHMS = ("Multi-Otsu (thresholding)", "Seeded region growing (region-based)")
STRATEGIES = ("A", "B")
_loaded = {}
def available():
    return (PACKAGE_DIR / "src").is_dir() and (PACKAGE_DIR / "data" / "manifest.csv").exists()
#Imports the package on first use
#Its modules are named src.*, so they do not clash with the modules of source/
#Config and model paths are resolved from member1_liver/, so the working directory does not matter
def _setup():
    if not _loaded:
        sys.path.insert(0, str(PACKAGE_DIR))
        from src.config import calibration_path, load_config, load_json
        from src.pipeline import load_member_models, run_slice
        cfg = load_config("configs/member1.yaml")
        try:
            bundle, calib = load_member_models(cfg)
        except Exception:
            #The saved classifier could not be loaded, so only the segmentation runs
            bundle = None
            calib = load_json(calibration_path(cfg)) if calibration_path(cfg).exists() else {}
        _loaded.update(cfg = cfg, bundle = bundle, calib = calib, run_slice = run_slice)
    return _loaded
#One row per manifest entry: split, image and mask paths, and whether the image shows a liver
def image_rows():
    table = pd.read_csv(PACKAGE_DIR / "data" / "manifest.csv")
    rows = []
    for _, r in table.iterrows():
        rows.append({"split": r["split"], "name": f"{r['slice_id']}.png", "has_organ": int(r["has_liver"]),
                     "image": PACKAGE_DIR / "data" / f"{r['slice_id']}.png", "mask": PACKAGE_DIR / "data" / f"{r['slice_id']}_liver.png"})
    return rows
def load_image(path):
    return np.array(Image.open(path).convert("L"))
#Same result dictionary as pipeline.segment_for_display, plus the classifier diagnosis when the classifier is loaded
#The classifier was trained on seeded region growing masks, so the diagnosis is returned for that algorithm only
def segment_for_display(which, gray, truth = None, show_truth = False):
    s = _setup()
    out = s["run_slice"](gray, s["cfg"], s["calib"], 1.0, s["bundle"], liver_strategy = STRATEGIES[which])
    mask = out["liver"].astype(bool)
    overlay = pipe.overlay_outline(gray, mask)
    if show_truth and truth is not None:
        overlay = pipe.overlay_outline(overlay, truth, color = (0, 255, 0))
    area = int(mask.sum())
    return {"mask": mask, "overlay": overlay, "area": area, "present": area >= cls.MIN_ORGAN_PX["liver"],
            "dice": None if truth is None else met.dice_score(truth, mask),
            "iou": None if truth is None else met.iou_score(truth, mask),
            "diagnosis": out.get("diagnosis") if which == 1 else None}