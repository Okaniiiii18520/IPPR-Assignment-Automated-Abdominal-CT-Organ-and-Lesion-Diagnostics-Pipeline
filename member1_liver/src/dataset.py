"""Loading exported 2D slices and the manifest (see scripts/export_lits.py).

Per slice the data folder holds:
    <id>.png         8-bit grey ORIGINAL image (the pipeline input; no HU)
    <id>_liver.png   GT liver (label >= 1, tumour counts as liver), 0/255
    <id>_tumour.png  GT tumour (label == 2), 0/255
and manifest.csv lists: slice_id, case, slice, split, has_tumour, liver_px,
tumour_px, spacing_mm. Splits are made per PATIENT (case), never per slice.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np
import pandas as pd


def load_manifest(data_dir: str | Path) -> pd.DataFrame:
    path = Path(data_dir) / "manifest.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run scripts/export_lits.py first "
            "(or scripts/make_synthetic.py for a smoke test).")
    df = pd.read_csv(path)
    check_patient_split(df)
    return df


def check_patient_split(df: pd.DataFrame) -> None:
    """Fail loudly if any patient appears in both train and test (data leakage)."""
    train = set(df.loc[df.split == "train", "case"])
    test = set(df.loc[df.split == "test", "case"])
    overlap = train & test
    assert not overlap, f"Patient leakage: cases in both splits: {sorted(overlap)}"


def read_mask(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return m > 127


def load_slice(row: pd.Series, data_dir: str | Path) -> dict:
    """Load one slice as a dict: id, case, split, image (uint8), liver_gt, tumour_gt, spacing."""
    d = Path(data_dir)
    sid = row["slice_id"]
    return {
        "id": sid,
        "case": row["case"],
        "split": row["split"],
        "image": cv2.imread(str(d / f"{sid}.png"), cv2.IMREAD_GRAYSCALE),
        "liver_gt": read_mask(d / f"{sid}_liver.png"),
        "tumour_gt": read_mask(d / f"{sid}_tumour.png"),
        "spacing": float(row.get("spacing_mm", 1.0)),
        "tag": str(row.get("tag", "")),                    # tumour | healthy | no_liver
        "has_liver": int(row.get("has_liver", 1)),
    }


def iter_slices(df: pd.DataFrame, data_dir: str | Path, split: Optional[str] = None) -> Iterator[dict]:
    sub = df if split is None else df[df.split == split]
    for _, row in sub.iterrows():
        yield load_slice(row, data_dir)
