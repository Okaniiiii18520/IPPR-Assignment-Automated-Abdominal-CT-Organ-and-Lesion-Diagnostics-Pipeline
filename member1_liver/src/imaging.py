"""Image conversion and masks on 8-bit grey images (no Hounsfield units anywhere).

The lecturer (3 Dec) asked us not to rely on HU: calibrated tissue ranges would do
the work instead of the image-processing techniques. So the pipeline only ever sees
an 8-bit grey image; masks and thresholds are computed from the image itself.

to_uint8() is used ONCE, when the dataset is converted to images
(scripts/export_lits.py). It is a generic contrast stretch that knows nothing
about tissue values: it separates the patient from the background with Otsu's
threshold and maps the 1st..99th percentile of the patient's pixel values to 0..255
(like "auto contrast" in an image viewer).
"""
from __future__ import annotations

import numpy as np
from skimage.filters import threshold_otsu

from .morphology import disk_se, fill_holes, largest_cc, open_


def to_uint8(raw: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    """Scanner values -> 8-bit image by a percentile stretch over the patient's pixels."""
    r = raw.astype(np.float32)
    if r.max() == r.min():
        return np.zeros(r.shape, np.uint8)
    v = r[r > threshold_otsu(r)]
    lo, hi = np.percentile(v, [p_low, p_high])
    return np.round(np.clip((r - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def body_mask(img: np.ndarray, grey: int = 0, open_radius: int = 2) -> np.ndarray:
    """Patient body: pixels brighter than `grey` -> opening -> largest component -> fill holes.

    After the conversion the background (air) is exactly 0, so grey = 0 keeps the whole
    patient including the subcutaneous fat. (Otsu's threshold was tried too, but it
    cuts away dark fat on some slices.) Removes the background (about half of the
    image) and the scanner table, so HE and Multi-Otsu are not dominated by it.
    """
    mask = img > grey
    if not mask.any():
        return mask
    mask = open_(mask, disk_se(open_radius))       # detach thin table / blanket contacts
    mask = largest_cc(mask)
    return fill_holes(mask)


def bright_mask(img: np.ndarray, body: np.ndarray, grey: int = 235) -> np.ndarray:
    """Very bright structures (bone, contrast-filled vessels): never part of the liver."""
    return body & (img >= grey)
