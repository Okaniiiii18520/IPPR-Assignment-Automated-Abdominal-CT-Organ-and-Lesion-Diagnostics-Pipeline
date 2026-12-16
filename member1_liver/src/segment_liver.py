"""Phase 2 - Liver segmentation.

Strategy A: Multi-Otsu thresholding (multimodal histogram, Ch 7)
Strategy B: Seeded region growing initialised at a spatial centroid (Ch 7):
            seed_mode "atlas" (default) = mean liver centroid learned from TRAIN
            ground truth, mapped into this slice's body bounding box, so B is
            independent of Strategy A; seed_mode "candidate" = centroid of the
            Strategy A candidate.
Both share the same morphological post-processing with disk SEs (Ch 8):
    opening (cut liver-stomach/heart bridges) -> largest component with a
    spatial prior (liver on the image left, upper body) -> closing -> hole fill.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_multiotsu

from .morphology import close_, disk_se, erode, fill_holes, largest_cc, open_
from .region_growing import region_grow


# ---------------------------------------------------------------------------
# Spatial prior
# ---------------------------------------------------------------------------
def liver_prior(body: np.ndarray, max_x_frac: float, max_y_frac: float):
    """keep_fn(area, cx, cy) accepting components whose centroid lies on the image
    left / upper part of the body bounding box (liver = patient's right side)."""
    ys, xs = np.where(body)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()

    def keep(area, cx, cy):
        return ((cx - x0) / max(x1 - x0, 1) < max_x_frac) and ((cy - y0) / max(y1 - y0, 1) < max_y_frac)
    return keep


def atlas_point(body: np.ndarray, calib: dict):
    """Expected liver centre in this image: the TRAIN-set mean liver centroid, stored
    as fractions of the body bounding box, mapped into this image's body box."""
    frac = calib.get("liver_centroid_frac")
    ys, xs = np.where(body)
    if frac is None or len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    return int(round(y0 + frac[1] * (y1 - y0))), int(round(x0 + frac[0] * (x1 - x0)))


def local_liver_level(img: np.ndarray, body: np.ndarray, allowed: np.ndarray, calib: dict,
                      lcfg: Optional[dict] = None) -> Optional[float]:
    """Image-adaptive liver brightness (replaces a fixed, HU-based liver range).

    Without HU, liver brightness changes from patient to patient (contrast phase,
    scanner, conversion), so one global training value picks the wrong intensity
    class on some patients. Here: the mode of the smoothed grey-level histogram of
    soft tissue in the liver's usual region (image left, upper part of the body box),
    after removing the darkest Multi-Otsu class (fat). The liver is the largest soft
    organ there. The calibrated training value is the fallback.
    """
    lcfg = lcfg or {}
    ys, xs = np.where(body)
    if len(xs) == 0:
        return calib.get("liver_ref")
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    reg = allowed.copy()
    reg[:, int(x0 + lcfg.get("level_x_frac", 0.5) * (x1 - x0)):] = False
    reg[int(y0 + lcfg.get("level_y_frac", 0.6) * (y1 - y0)):, :] = False
    vals = img[allowed]
    if vals.size < 100 or np.unique(vals).size < 3:
        return calib.get("liver_ref")
    fat_t = threshold_multiotsu(vals, classes=3)[0]
    v = img[reg]
    v = v[v > fat_t]
    if v.size < 100:
        return calib.get("liver_ref")
    h = np.convolve(np.bincount(v, minlength=256).astype(np.float64), np.ones(7) / 7, mode="same")
    return float(np.argmax(h))


def postprocess(mask: np.ndarray, body: np.ndarray, lcfg: dict,
                open_r: Optional[int] = None, close_r: Optional[int] = None) -> np.ndarray:
    open_r = lcfg["open_radius"] if open_r is None else open_r
    close_r = lcfg["close_radius"] if close_r is None else close_r
    keep = liver_prior(body, lcfg["region_max_x_frac"], lcfg["region_max_y_frac"])
    m = open_(mask, disk_se(open_r))
    m = largest_cc(m, keep)
    m = close_(m, disk_se(close_r)) & body
    return fill_holes(m)


# ---------------------------------------------------------------------------
# Strategy A - Multi-Otsu
# ---------------------------------------------------------------------------
def multiotsu_candidate(img: np.ndarray, body: np.ndarray, classes: int = 3,
                        liver_ref: Optional[float] = None,
                        bone: Optional[np.ndarray] = None) -> np.ndarray:
    """Pixels of the Multi-Otsu class that contains the liver intensity.

    liver_ref = median enhanced liver intensity measured on TRAIN ground truth
    (calibration). Without it the middle class is used.
    """
    soft = body & (img < 255) if bone is None else body & ~bone
    vals = img[soft]
    if vals.size < 100 or np.unique(vals).size < classes:
        return np.zeros_like(body)
    t = threshold_multiotsu(vals, classes=classes)
    labels = np.digitize(img, bins=t)                       # 0 .. classes-1
    if liver_ref is None:
        cls = classes // 2
    else:
        cls = int(np.digitize([liver_ref], bins=t)[0])
    return (labels == cls) & soft


def segment_strategy_a(img, body, lcfg, calib=None, use_morph=True, open_r=None, close_r=None,
                       bone=None, **_):
    calib = calib or {}
    soft = body & (img < 255) if bone is None else body & ~bone
    ref = local_liver_level(img, body, soft, calib, lcfg) \
        if lcfg.get("adaptive_level_A", True) else calib.get("liver_ref")
    cand = multiotsu_candidate(img, body, lcfg["otsu_classes"], ref, bone)
    mask = postprocess(cand, body, lcfg, open_r, close_r) if use_morph else cand
    return {"mask": mask, "candidate": cand, "seed": None, "leaked": False, "level": ref}


# ---------------------------------------------------------------------------
# Strategy B - Seeded region growing from the spatial centroid
# ---------------------------------------------------------------------------
def pick_seed(cand: np.ndarray, body: np.ndarray, lcfg: dict):
    """Return (seed, core): centroid of the opened, prior-filtered, eroded liver
    candidate ("core"), or (None, empty) if there is no candidate.

    If the centroid falls outside the core (concave shapes), fall back to the
    distance-transform maximum, i.e. the most interior pixel.
    """
    keep = liver_prior(body, lcfg["region_max_x_frac"], lcfg["region_max_y_frac"])
    core = largest_cc(open_(cand, disk_se(lcfg["open_radius"])), keep)
    core_e = erode(core, disk_se(lcfg["rg_seed_erode"]))
    if core_e.sum() > 0:
        core = core_e
    if core.sum() == 0:
        return None, core
    ys, xs = np.where(core)
    r, c = int(round(ys.mean())), int(round(xs.mean()))
    if not core[r, c]:
        dist = ndi.distance_transform_edt(core)
        r, c = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return (int(r), int(c)), core


def atlas_seed(img: np.ndarray, body: np.ndarray, allowed: np.ndarray, calib: dict, lcfg: dict):
    """Seed from the TRAIN-set mean liver centroid (fractions of the body bounding box).

    The seed is then moved, within `seed_search_radius`, to the allowed pixel whose
    smoothed intensity is closest to the calibrated liver intensity, so a seed that
    lands on a vessel or the liver edge is corrected.
    """
    frac = calib.get("liver_centroid_frac")
    ref = calib.get("liver_ref")
    ys, xs = np.where(body)
    if frac is None or ref is None or len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cy = int(round(y0 + frac[1] * (y1 - y0)))
    cx = int(round(x0 + frac[0] * (x1 - x0)))
    r = int(lcfg["seed_search_radius"])
    sm = cv2.blur(img, (5, 5)).astype(np.float64)
    ya, yb = max(cy - r, 0), min(cy + r + 1, img.shape[0])
    xa, xb = max(cx - r, 0), min(cx + r + 1, img.shape[1])
    win = np.abs(sm[ya:yb, xa:xb] - ref)
    win[~allowed[ya:yb, xa:xb]] = np.inf
    if not np.isfinite(win).any():
        return None
    dy, dx = np.unravel_index(int(np.argmin(win)), win.shape)
    return int(ya + dy), int(xa + dx)


def segment_strategy_b(img, body, lcfg, calib=None, use_morph=True, open_r=None,
                       close_r=None, k=None, bone=None, seed_mode=None, _fallback=True):
    calib = dict(calib or {})
    seed_mode = seed_mode or lcfg.get("seed_mode", "atlas")
    allowed = body & (img < 255) if bone is None else body & ~bone   # never grow into bone/outside
    # Seed search target: the per-image liver level (histogram mode) instead of the one
    # global training value, so bright and dark livers both get a seed in the parenchyma
    # (a global value can land the seed in a tumour of a bright liver).
    target = calib.get("liver_ref")
    if lcfg.get("seed_level", "adaptive") == "adaptive":
        target = local_liver_level(img, body, allowed, calib, lcfg)
    seed, core, cand = None, None, None
    if seed_mode == "atlas":
        seed = atlas_seed(img, body, allowed, {**calib, "liver_ref": target}, lcfg)
    if seed is None:                                          # candidate mode, or no calibration yet
        cand = multiotsu_candidate(img, body, lcfg["otsu_classes"], target, bone)
        seed, core = pick_seed(cand, body, lcfg)
    if seed is None:
        empty = np.zeros_like(body)
        return {"mask": empty, "candidate": empty, "seed": None, "leaked": False}
    # sigma_seed: calibrated liver SD from TRAIN GT if available, otherwise the SD of the seed core.
    if calib.get("liver_sd"):
        sigma = max(float(calib["liver_sd"]), lcfg["rg_sigma_min"])
    elif core is not None and core.any():
        sigma = max(float(img[core].std()), lcfg["rg_sigma_min"])
    else:
        sigma = None
    # Growth domain: pixels within k*sigma of the liver level, OPENED with the disk SE so
    # thin bridges to the stomach / abdominal wall are cut BEFORE growing. The level is
    # the median around the seed (band_center "seed") or the training value ("global").
    sm = cv2.blur(img, (3, 3)).astype(np.float64)
    if lcfg.get("band_center", "seed") == "seed":
        r0, c0 = seed
        level = float(np.median(sm[max(r0 - 3, 0):r0 + 4, max(c0 - 3, 0):c0 + 4]))
    else:
        level = calib.get("liver_ref")
    if lcfg.get("rg_domain_open", True) and level is not None and sigma is not None:
        kk = lcfg["rg_k"] if k is None else k
        band = allowed & (np.abs(sm - level) <= kk * sigma)
        domain = open_(band, disk_se(lcfg["open_radius"] if open_r is None else open_r))
        if domain[seed]:
            allowed = domain
    # Adaptive k: if the region still leaks past the guard (into stomach / muscle), retry
    # with a stricter predicate (k - 0.5 each time, down to k_min).
    k0 = lcfg["rg_k"] if k is None else k
    k_used, leaked_any = k0, False
    for k_try in np.arange(k0, lcfg.get("rg_k_min", 1.0) - 1e-9, -0.5):
        grown, leaked = region_grow(
            img, [seed], k=float(k_try), sigma=sigma, allowed=allowed,
            max_px=int(lcfg["rg_max_body_frac"] * body.sum()),
            sigma_win=lcfg["rg_sigma_window"], sigma_floor=lcfg["rg_sigma_min"])
        k_used = float(k_try)
        leaked_any = leaked_any or leaked
        if not leaked:
            break
    mask = postprocess(grown, body, lcfg, open_r, close_r) if use_morph else grown
    # Fallback: a region far too small means the seed missed the liver (e.g. it fell on
    # bowel) - retry once with the seed taken from the Multi-Otsu liver candidate.
    if _fallback and seed_mode == "atlas" and mask.sum() < lcfg.get("rg_min_body_frac", 0.02) * body.sum():
        alt = segment_strategy_b(img, body, lcfg, calib, use_morph, open_r, close_r, k, bone,
                                 seed_mode="candidate", _fallback=False)
        if alt["mask"].sum() > mask.sum():
            alt["fallback"] = True
            return alt
    return {"mask": mask, "candidate": grown, "seed": seed, "leaked": leaked_any, "k_used": k_used,
            "level": level}


def segment_liver(img: np.ndarray, body: np.ndarray, cfg: dict, strategy: Optional[str] = None,
                  calib: Optional[dict] = None, use_morph: bool = True, **kw) -> dict:
    """calib: dict from models/<member>_calibration.json (liver_ref, liver_sd,
    liver_centroid_frac); kw: open_r, close_r, k, bone, seed_mode."""
    lcfg = cfg["liver"]
    strategy = strategy or lcfg["strategy"]
    fn = segment_strategy_a if strategy == "A" else segment_strategy_b
    return fn(img, body, lcfg, calib, use_morph, **kw)
