"""Phase 2 - Tumour (lesion) segmentation inside the PREDICTED liver mask.

ROI = liver mask eroded a few pixels (drops the dark partial-volume rim).
Strategy A: Multi-Otsu (3 classes) on ROI pixels -> darkest class (hypodense).
Strategy B: seeded region growing from grey-level REGIONAL MINIMA of the
            median-smoothed ROI (pixels equal to their grey-scale erosion with a
            disk SE, Ch 8) that are clearly darker than the liver. B is therefore
            independent of Strategy A.
Clean-up : opening (disk), remove components < min area (mm^2), fill holes,
           and reject blobs whose mean is not clearly darker than the liver.

Known limitation (discuss in the report): hyperdense (brighter-than-liver)
lesions are not targeted by either strategy.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from skimage.filters import threshold_multiotsu

from .morphology import components, disk_se, erode, fill_holes, label_components, open_, remove_small
from .region_growing import region_grow


def tumour_roi(liver_mask: np.ndarray, erode_r: int) -> np.ndarray:
    return erode(liver_mask, disk_se(erode_r)) if erode_r > 0 else liver_mask.copy()


def _robust_sd(vals: np.ndarray) -> float:
    """1.4826 * median absolute deviation - an SD estimate not inflated by the tumour itself."""
    med = np.median(vals)
    return float(1.4826 * np.median(np.abs(vals - med)))


def _dark_class(img: np.ndarray, roi: np.ndarray, classes: int) -> np.ndarray:
    vals = img[roi]
    if vals.size < 50 or np.unique(vals).size < classes:
        return np.zeros_like(roi)
    t = threshold_multiotsu(vals, classes=classes)
    return (img < t[0]) & roi


def _contrast_filter(mask: np.ndarray, img: np.ndarray, roi: np.ndarray, min_contrast: float) -> np.ndarray:
    """Keep components at least `min_contrast` grey levels darker than the liver."""
    liver_mean = float(img[roi & ~mask].mean()) if (roi & ~mask).any() else float(img[roi].mean())
    out = np.zeros_like(mask)
    for comp in components(mask):
        if liver_mean - float(img[comp].mean()) >= min_contrast:
            out |= comp
    return out


def minima_seeds(img: np.ndarray, roi: np.ndarray, radius: int, max_level: float) -> list[tuple[int, int]]:
    """Regional minima of the median-smoothed image inside the ROI.

    A pixel is a minimum if it equals the grey-scale erosion (local minimum over a
    disk of `radius`) and is darker than `max_level`. One seed per minima component.
    """
    sm = cv2.medianBlur(img, 5)
    er = cv2.erode(sm, disk_se(radius))
    minima = (sm == er) & roi & (sm <= max_level)
    n, labels, _, cents = label_components(minima)
    seeds = []
    for i in range(1, n):
        r, c = int(round(cents[i][1])), int(round(cents[i][0]))
        if labels[r, c] != i:                                # centroid outside: take any member pixel
            ys, xs = np.where(labels == i)
            r, c = int(ys[0]), int(xs[0])
        seeds.append((r, c))
    return seeds


def clean(mask: np.ndarray, roi: np.ndarray, tcfg: dict, spacing_mm: float) -> np.ndarray:
    m = open_(mask, disk_se(tcfg["open_radius"])) if tcfg["open_radius"] > 0 else mask
    min_px = max(1, int(round(tcfg["min_area_mm2"] / (spacing_mm ** 2))))
    m = remove_small(m, min_px)
    return fill_holes(m) & roi


def segment_tumour(img: np.ndarray, liver_mask: np.ndarray, cfg: dict, spacing_mm: float = 1.0,
                   strategy: Optional[str] = None) -> dict:
    """Return {'mask', 'roi', 'candidates': [component masks], 'seeds'}."""
    tcfg = cfg["tumour"]
    strategy = strategy or tcfg["strategy"]
    roi = tumour_roi(liver_mask, tcfg["roi_erode"])
    if roi.sum() < 50:
        empty = np.zeros_like(liver_mask)
        return {"mask": empty, "roi": roi, "candidates": [], "seeds": []}

    seeds: list = []
    if strategy == "A":
        mask = _dark_class(img, roi, tcfg["otsu_classes"])
    else:
        vals = img[roi].astype(np.float64)
        liver_level = float(np.median(vals))
        sigma = max(_robust_sd(vals), 4.0)
        seeds = minima_seeds(img, roi, tcfg["minima_radius"], liver_level - tcfg["min_contrast"])
        mask = np.zeros_like(roi)
        for s in seeds:
            if mask[s]:
                continue                                    # already inside a grown lesion
            grown, leaked = region_grow(img, [s], k=tcfg["rg_k"], sigma=sigma, allowed=roi,
                                        max_px=int(0.25 * roi.sum()))
            # Validate each grown region on its own BEFORE merging: a seed on noise
            # leaks into healthy liver; merging it would swallow real lesions.
            if leaked or liver_level - float(img[grown].mean()) < tcfg["min_contrast"]:
                continue
            mask |= grown
    mask = clean(mask, roi, tcfg, spacing_mm)
    mask = _contrast_filter(mask, img, roi, tcfg["min_contrast"])
    return {"mask": mask, "roi": roi, "candidates": components(mask), "seeds": seeds}
