"""Loads the group registry (members.yaml) and gives the app one way to reach every
member's images, ground truth and results, whatever each member implemented.

A member's result for an image comes from (in this order):
  1. their plugin (group/<id>/plugin.py) run live on the image, or
  2. their pre-computed mask files <image_id>_<organ>.png.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "group" / "members.yaml"
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _abs(p: Optional[str]) -> Optional[Path]:
    if not p:
        return None
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_members(path: Path = REGISTRY, data_dir: Optional[str] = None) -> list[dict]:
    """Members from the registry; data_dir overrides member1's image/GT folder (tests)."""
    with open(path, "r", encoding="utf-8") as f:
        members = yaml.safe_load(f)["members"]
    for m in members:
        m["organs"] = [o.strip() for o in str(m.get("organ", "")).split(",") if o.strip()]
        for k in ("images", "ground_truth", "masks", "plugin", "results"):
            m[k] = _abs(m.get(k))
        if data_dir and m["id"] == "member1":
            m["images"] = m["ground_truth"] = _abs(data_dir)
        m["enabled"] = bool(m.get("enabled", True))
    return members


def list_images(m: dict) -> pd.DataFrame:
    """image_id + split (+ any manifest columns) for one member."""
    d = m["images"]
    if d is None or not d.exists():
        return pd.DataFrame(columns=["image_id", "split"])
    man = d / "manifest.csv"
    if man.exists():
        df = pd.read_csv(man)
        if "image_id" not in df:
            df = df.rename(columns={"slice_id": "image_id"})
        if "split" not in df:
            df["split"] = ""
        return df
    suffixes = tuple(f"_{o}" for o in m["organs"]) + ("_mask", "_gt", "_view", "_liver", "_tumour")
    ids = [f.stem for f in sorted(d.iterdir())
           if f.suffix.lower() in IMG_EXT and not f.stem.endswith(suffixes) and not f.name.startswith("_")]
    return pd.DataFrame({"image_id": ids, "split": ""})


def load_original(m: dict, image_id: str) -> dict:
    """{'image': uint8 grey original, 'spacing': mm per pixel (1.0 if unknown)}."""
    d = m["images"]
    spacing = 1.0
    man = d / "manifest.csv"
    if man.exists():
        df = pd.read_csv(man)
        col = "image_id" if "image_id" in df else "slice_id"
        row = df[df[col] == image_id]
        if len(row) and "spacing_mm" in row:
            spacing = float(row.iloc[0]["spacing_mm"])
    for ext in IMG_EXT:
        f = d / f"{image_id}{ext}"
        if f.exists():
            return {"image": cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), "spacing": spacing}
    raise FileNotFoundError(f"{m['id']}: no image {image_id} in {d}")


def _read_mask(f: Path) -> Optional[np.ndarray]:
    if not f.exists():
        return None
    im = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
    return None if im is None else im > 127


def ground_truth(m: dict, image_id: str) -> dict:
    d = m["ground_truth"]
    if d is None:
        return {}
    out = {o: _read_mask(d / f"{image_id}_{o}.png") for o in m["organs"]}
    return {k: v for k, v in out.items() if v is not None}


_PLUGINS: dict[str, ModuleType] = {}


def load_plugin(m: dict) -> Optional[ModuleType]:
    p = m["plugin"]
    if p is None or not p.exists():
        return None
    if m["id"] not in _PLUGINS:
        spec = importlib.util.spec_from_file_location(f"group_plugin_{m['id']}", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _PLUGINS[m["id"]] = mod
    return _PLUGINS[m["id"]]


def get_result(m: dict, image_id: Optional[str], image: np.ndarray, spacing: float = 1.0) -> dict:
    """{'masks': {organ: bool mask}, 'info': {...}, 'steps': {title: image}, 'source': str}.

    image_id=None means an uploaded image (only a plugin can process it).
    """
    plugin = load_plugin(m)
    if plugin is not None:
        r = plugin.segment(image=image, spacing=spacing, image_id=image_id)
        r.setdefault("info", {})
        r.setdefault("steps", {})
        r["masks"] = {k: np.asarray(v, bool) for k, v in r.get("masks", {}).items()}
        r["source"] = "plugin (live)"
        return r
    masks = {}
    if image_id is not None and m["masks"] is not None:
        for o in m["organs"]:
            mk = _read_mask(m["masks"] / f"{image_id}_{o}.png")
            if mk is not None:
                masks[o] = mk
    return {"masks": masks, "info": {}, "steps": {}, "source": "pre-computed masks" if masks else "none"}
