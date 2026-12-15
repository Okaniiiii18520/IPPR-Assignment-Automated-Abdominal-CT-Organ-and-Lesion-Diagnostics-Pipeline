"""Phase 3 - feature extraction (one feature vector per IMAGE).

Lecture (26 Nov): extract at least 10 features per image, convert them into
numbers and build an Excel table: rows = images, columns = F1 ... Fn followed by
one column per organ (1 = present, 0 = absent). The table is then classified.

Features (20) are computed from the Phase 2 organ (liver) mask of each image
(no HU: grey levels of the original 8-bit image):
  Shape (8)        area fraction, area, perimeter, compactness, solidity, eccentricity, centroid x/y
  Intensity (3)    mean, SD and skewness of the grey levels inside the organ
  Texture (5)      GLCM contrast, homogeneity, energy, correlation, entropy
                   (0/45/90/135 deg, d = 1, 2) on the original, unfiltered image
  Lesion (4)       dark-pixel fraction, number / area / contrast of the dark lesion
                   candidates found inside the organ (Phase 2 tumour step)
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import regionprops

from .morphology import disk_se, erode

ANGLES = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GLCM_PROPS = ["energy", "contrast", "homogeneity", "correlation", "entropy"]

# Image-level feature table (lecture: rows = images, columns = F1..Fn, then organ columns).
# (name, description) in column order F1, F2, ...
FEATURES = [
    ("organ_area_frac", "segmented organ area / body area"),
    ("organ_area_cm2", "segmented organ area (cm^2)"),
    ("organ_perimeter_cm", "perimeter of the organ outline (cm)"),
    ("compactness", "P^2 / (4 pi A); 1 = circle, larger = more irregular"),
    ("solidity", "area / convex-hull area"),
    ("eccentricity", "eccentricity of the fitted ellipse (0 = circle)"),
    ("centroid_x", "organ centroid x as a fraction of the body width (0 = image left)"),
    ("centroid_y", "organ centroid y as a fraction of the body height (0 = top)"),
    ("grey_mean", "mean grey level inside the organ (original image)"),
    ("grey_sd", "standard deviation of the grey levels inside the organ"),
    ("grey_skew", "skewness of the grey-level histogram inside the organ"),
    ("glcm_contrast", "GLCM contrast (mean of 0/45/90/135 deg, d = 1, 2)"),
    ("glcm_homogeneity", "GLCM homogeneity"),
    ("glcm_energy", "GLCM energy (uniformity)"),
    ("glcm_correlation", "GLCM correlation"),
    ("glcm_entropy", "GLCM entropy"),
    ("dark_frac", "fraction of organ pixels darker than median - 2.5 robust SD (lesion-like)"),
    ("n_lesion_cand", "number of dark lesion candidates inside the organ"),
    ("lesion_area_frac", "total lesion-candidate area / organ area"),
    ("lesion_contrast", "organ median grey - mean grey of the lesion candidates (0 if none)"),
]
FEATURE_NAMES = [n for n, _ in FEATURES]
FEATURE_COLUMNS = [f"F{i + 1}" for i in range(len(FEATURES))]


def shape_features(mask: np.ndarray, spacing: float) -> dict:
    """Shape descriptors of a binary region (spacing in mm per pixel)."""
    props = regionprops(mask.astype(np.uint8))[0]
    A = float(props.area)
    P = float(props.perimeter) or 1.0
    return {
        "area_mm2": A * spacing ** 2,
        "perimeter_mm": P * spacing,
        "perim_area_ratio": P / A,
        "compactness": P * P / (4 * np.pi * A),
        "circularity": 4 * np.pi * A / (P * P),
        "eccentricity": float(props.eccentricity),
        "solidity": float(props.solidity),
        "extent": float(props.extent),
    }


def _glcm_props(img: np.ndarray, mask: np.ndarray, levels: int, distances) -> dict:
    """Per-property arrays of shape (n_distances, n_angles) for an irregular ROI.

    Grey levels inside the ROI are quantised to 1..levels and everything outside
    the ROI is set to 0; row/column 0 of the co-occurrence matrix is then dropped,
    so only pixel pairs with BOTH pixels inside the ROI are counted.
    """
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    patch = img[y0:y1, x0:x1].astype(np.float64)
    m = mask[y0:y1, x0:x1]
    q = np.floor(patch / 256.0 * levels).astype(np.int32) + 1          # 1..levels
    q = np.clip(q, 1, levels)
    q[~m] = 0
    P = graycomatrix(q.astype(np.uint8), distances=list(distances), angles=ANGLES,
                     levels=levels + 1, symmetric=True, normed=False)
    P = P[1:, 1:, :, :].astype(np.float64)                             # drop background pairs
    sums = P.sum(axis=(0, 1), keepdims=True)
    sums[sums == 0] = 1.0
    P /= sums
    out = {}
    for prop in GLCM_PROPS:
        if prop == "entropy":
            with np.errstate(divide="ignore", invalid="ignore"):
                vals = -np.nansum(np.where(P > 0, P * np.log2(P), 0.0), axis=(0, 1))
        else:
            vals = graycoprops(P, prop)
        out[prop] = np.nan_to_num(vals)                                # shape (n_dist, n_angles)
    return out


def glcm_features(img: np.ndarray, mask: np.ndarray, levels: int = 32, distances=(1, 2)) -> dict:
    """Feature-vector form: mean over distances+angles and mean angular range."""
    out = {}
    for prop, vals in _glcm_props(img, mask, levels, distances).items():
        out[f"glcm_{prop}_mean"] = float(vals.mean())
        out[f"glcm_{prop}_range"] = float((vals.max(axis=1) - vals.min(axis=1)).mean())
    return out


def glcm_per_angle(img: np.ndarray, mask: np.ndarray, levels: int = 32, distances=(1, 2)) -> dict:
    """Report-table form: each property at 0, 45, 90, 135 deg (averaged over distances)."""
    out = {}
    for prop, vals in _glcm_props(img, mask, levels, distances).items():
        for a, deg in zip(vals.mean(axis=0), (0, 45, 90, 135)):
            out[f"{prop}_{deg}"] = float(a)
    return out


def first_order_features(img: np.ndarray, mask: np.ndarray) -> dict:
    """First-order statistics of the grey levels inside a mask."""
    v = img[mask].astype(np.float64)
    return {
        "grey_mean": float(v.mean()),
        "grey_var": float(v.var()),
        "grey_skew": float(np.nan_to_num(stats.skew(v))),
        "grey_kurt": float(np.nan_to_num(stats.kurtosis(v))),
    }


def image_features(img: np.ndarray, body: np.ndarray, organ: np.ndarray, lesions: list,
                   spacing: float, cfg: dict) -> dict:
    """The F1..F20 feature vector of ONE image, computed from the Phase 2 organ mask.

    img is the ORIGINAL 8-bit image (texture and grey statistics are measured before
    any smoothing). If nothing was segmented (e.g. an image without the organ) every
    feature is 0, as the lecturer described for the extra no-organ images.
    """
    f = {n: 0.0 for n in FEATURE_NAMES}
    organ = np.asarray(organ, bool)
    if organ.sum() < cfg["features"].get("min_liver_px", 50):
        return f
    sh = shape_features(organ, spacing)
    ys, xs = np.where(body)
    ly, lx = np.where(organ)
    f.update({
        "organ_area_frac": float(organ.sum() / max(body.sum(), 1)),
        "organ_area_cm2": sh["area_mm2"] / 100.0,
        "organ_perimeter_cm": sh["perimeter_mm"] / 10.0,
        "compactness": sh["compactness"], "solidity": sh["solidity"], "eccentricity": sh["eccentricity"],
        "centroid_x": float((lx.mean() - xs.min()) / max(xs.max() - xs.min(), 1)),
        "centroid_y": float((ly.mean() - ys.min()) / max(ys.max() - ys.min(), 1)),
    })
    fo = first_order_features(img, organ)
    f.update({"grey_mean": fo["grey_mean"], "grey_sd": float(np.sqrt(fo["grey_var"])), "grey_skew": fo["grey_skew"]})
    g = glcm_features(img, organ, cfg["features"]["glcm_levels"], cfg["features"]["glcm_distances"])
    for p in GLCM_PROPS:
        f[f"glcm_{p}"] = g[f"glcm_{p}_mean"]
    core = erode(organ, disk_se(3))
    core = core if core.sum() >= 50 else organ
    v = img[core].astype(np.float64)
    med = float(np.median(v))
    rsd = max(1.4826 * float(np.median(np.abs(v - med))), 1.0)
    f["dark_frac"] = float((v < med - 2.5 * rsd).mean())
    lesions = [c for c in lesions if c.any()]
    if lesions:
        les = np.any(lesions, axis=0)
        f["n_lesion_cand"] = float(len(lesions))
        f["lesion_area_frac"] = float(les.sum() / organ.sum())
        f["lesion_contrast"] = med - float(img[les].mean())
    return f


def feature_vector(f: dict) -> np.ndarray:
    return np.array([[f[n] for n in FEATURE_NAMES]], dtype=np.float64)
