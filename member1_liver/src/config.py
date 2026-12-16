"""Configuration loading and reproducibility helpers."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import yaml

# Project root = the "Implementation" folder (parent of src/).
ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | os.PathLike = "configs/member1.yaml",
                data_dir: str | None = None) -> dict:
    """Load a YAML config and resolve its paths relative to the project root.

    data_dir: optional override (e.g. "data_synthetic" for smoke tests).
    """
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if data_dir is not None:
        cfg["paths"]["data_dir"] = data_dir
    for key in ("data_dir", "results_dir", "models_dir"):
        p = Path(cfg["paths"][key])
        cfg["paths"][key] = str(p if p.is_absolute() else ROOT / p)
    Path(cfg["paths"]["results_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["paths"]["models_dir"]).mkdir(parents=True, exist_ok=True)
    set_seed(cfg.get("seed", 42))
    return cfg


def set_seed(seed: int) -> None:
    """Fix every random generator we use so results are reproducible."""
    random.seed(seed)
    np.random.seed(seed)


def calibration_path(cfg: dict) -> Path:
    return Path(cfg["paths"]["models_dir"]) / f"{cfg['member']}_calibration.json"


def model_path(cfg: dict) -> Path:
    return Path(cfg["paths"]["models_dir"]) / f"{cfg['member']}_classifier.joblib"


def save_json(obj: dict, path: str | os.PathLike) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(path: str | os.PathLike) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def phase1_fingerprint(cfg: dict) -> str:
    """Short text identifying the Phase 1 settings a calibration/model was built with.

    The app compares it with the current config and warns if they differ
    (calibration intensities are only valid for the enhancement they came from).
    """
    p1 = cfg["phase1"]
    return json.dumps({"selected": p1["selected"],
                       "selected_tumour": p1.get("selected_tumour"), "params": p1["params"]}, sort_keys=True)
