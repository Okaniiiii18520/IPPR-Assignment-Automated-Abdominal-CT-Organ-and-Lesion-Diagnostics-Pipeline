"""Phase 2.1 - Morphological operations with custom structuring elements (Ch 8).

Binary masks are numpy bool arrays (True = object). Erosion/dilation are
delegated to OpenCV for speed, but the structuring element (SE), region
filling and boundary extraction are written out explicitly:

    Erosion   A (-) B : pixel kept if B *fits* A
    Dilation  A (+) B : pixel set if B *hits* A
    Opening   A o B = (A (-) B) (+) B     -> removes thin bridges / spurs
    Closing   A . B = (A (+) B) (-) B     -> fills small gaps / intrusions
    Boundary  beta(A) = A - (A (-) B)
    Region filling (holes) via X_k = (X_{k-1} (+) B) n A^c, started from the
    image border, iterated until X_k == X_{k-1}; holes = A^c - X_inf.
"""
from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Structuring elements (built by hand)
# ---------------------------------------------------------------------------
def disk_se(radius: int) -> np.ndarray:
    """Disk SE: all (x, y) with x^2 + y^2 <= r^2, origin at the centre."""
    r = int(radius)
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return ((x * x + y * y) <= r * r).astype(np.uint8)


def square_se(size: int) -> np.ndarray:
    return np.ones((size, size), dtype=np.uint8)


def cross_se(radius: int) -> np.ndarray:
    se = np.zeros((2 * radius + 1, 2 * radius + 1), dtype=np.uint8)
    se[radius, :] = 1
    se[:, radius] = 1
    return se


# ---------------------------------------------------------------------------
# Basic operators
# ---------------------------------------------------------------------------
def _u8(mask: np.ndarray) -> np.ndarray:
    return mask.astype(np.uint8)


def erode(mask: np.ndarray, se: np.ndarray, iterations: int = 1) -> np.ndarray:
    return cv2.erode(_u8(mask), se, iterations=iterations,
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def dilate(mask: np.ndarray, se: np.ndarray, iterations: int = 1) -> np.ndarray:
    return cv2.dilate(_u8(mask), se, iterations=iterations,
                      borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def open_(mask: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Opening = erosion followed by dilation."""
    return dilate(erode(mask, se), se)


def close_(mask: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Closing = dilation followed by erosion.

    The mask is padded first so objects touching the border are not eroded
    away by the zero border during the erosion step.
    """
    pad = se.shape[0]
    padded = np.pad(mask, pad, mode="edge")
    closed = erode(dilate(padded, se), se)
    return closed[pad:-pad, pad:-pad]


def boundary(mask: np.ndarray, se: Optional[np.ndarray] = None) -> np.ndarray:
    """Boundary extraction beta(A) = A - (A (-) B), default B = 3x3 square."""
    if se is None:
        se = square_se(3)
    return mask & ~erode(mask, se)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill holes with the iterative region-filling formula of Ch 8.

    Background reachable from the image border is grown by geodesic dilation
    inside A^c: X_k = (X_{k-1} (+) B) n A^c until convergence. Anything in A^c
    not reached is a hole and is added to the object.
    """
    mask = mask.astype(bool)
    comp = ~mask                                  # A^c
    x = np.zeros_like(mask)
    x[0, :], x[-1, :], x[:, 0], x[:, -1] = comp[0, :], comp[-1, :], comp[:, 0], comp[:, -1]
    b = cross_se(1)                               # 4-connected background growth
    while True:
        # Several dilations per Python iteration to converge faster (same result).
        nxt = dilate(x, b, iterations=8) & comp
        if np.array_equal(nxt, x):
            break
        x = nxt
    return mask | (comp & ~x)


# ---------------------------------------------------------------------------
# Connected components (8-connectivity, Ch 2.1)
# ---------------------------------------------------------------------------
def label_components(mask: np.ndarray):
    """Return (n_labels, labels, stats, centroids) with 8-connectivity."""
    return cv2.connectedComponentsWithStats(_u8(mask), connectivity=8)


def largest_cc(mask: np.ndarray,
               keep_fn: Optional[Callable[[int, float, float], bool]] = None) -> np.ndarray:
    """Largest 8-connected component, optionally only among those passing keep_fn.

    keep_fn(area, cx, cy) -> bool lets callers apply a spatial prior
    (e.g. "centroid in the left half of the body" for the liver).
    """
    n, labels, stats, cents = label_components(mask)
    best, best_area = 0, 0
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        cx, cy = cents[i]
        if keep_fn is not None and not keep_fn(area, cx, cy):
            continue
        if area > best_area:
            best, best_area = i, area
    if best == 0:
        return np.zeros_like(mask, dtype=bool)
    return labels == best


def remove_small(mask: np.ndarray, min_px: int) -> np.ndarray:
    """Drop 8-connected components smaller than min_px pixels."""
    n, labels, stats, _ = label_components(mask)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[labels]


def components(mask: np.ndarray) -> list[np.ndarray]:
    """Split a mask into a list of single-component boolean masks."""
    n, labels, _, _ = label_components(mask)
    return [labels == i for i in range(1, n)]
