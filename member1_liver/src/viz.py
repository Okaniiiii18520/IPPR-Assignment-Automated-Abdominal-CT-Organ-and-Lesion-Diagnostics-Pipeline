"""Overlays and figure helpers.

Lecture requirement: the segmentation result is shown as an outline drawn over the
ORIGINAL image with a TRANSPARENT line (alpha blending), so the anatomy under the
line stays visible. Ground truth = green, prediction = RED (brief section 7.2: "detected mask
(Red contour) and the ground truth (green contour)"); the app can switch the prediction to blue,
the colour the lecturer used in his 3 Dec example. agreement_overlay()
fills the overlap (cyan = correct), ground truth only (green = missed) and prediction
only (red = extra). In the group prototype each member has its own colour.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence

import cv2
import matplotlib

matplotlib.use("Agg")  # headless backend for scripts
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RED = (235, 30, 30)
GREEN = (0, 200, 0)
BLUE = (30, 110, 255)
CYAN = (0, 220, 220)
YELLOW = (255, 215, 0)
PRED = RED                 # prediction colour used in every figure (brief 7.2)
MEMBER_COLOURS = [RED, BLUE, (200, 80, 255), (255, 140, 0), (0, 220, 200), (150, 90, 40)]
LINE_ALPHA = 0.6          # opacity of outline pixels (1 = solid line, 0 = invisible)


def to_rgb(img: np.ndarray) -> np.ndarray:
    return np.dstack([img, img, img]).astype(np.uint8) if img.ndim == 2 else img.copy()


def draw_contour(rgb: np.ndarray, mask: Optional[np.ndarray], color, thickness: int = 2,
                 alpha: float = LINE_ALPHA, fill_alpha: float = 0.0) -> np.ndarray:
    """Draw the outline of `mask` onto `rgb` (in place) with transparency.

    out = (1 - alpha) * image + alpha * colour on the outline pixels only;
    optional fill_alpha tints the inside of the mask as well.
    """
    if mask is None or not np.any(mask):
        return rgb
    m = mask.astype(np.uint8)
    line = np.zeros(m.shape, np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(line, contours, -1, 1, thickness)
    col = np.array(color, np.float32)
    out = rgb.astype(np.float32)
    if fill_alpha > 0:
        inside = m.astype(bool)
        out[inside] = (1 - fill_alpha) * out[inside] + fill_alpha * col
    on = line.astype(bool)
    out[on] = (1 - alpha) * out[on] + alpha * col
    rgb[:] = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return rgb


def overlay(img: np.ndarray, pred: Optional[np.ndarray], gt: Optional[np.ndarray],
            thickness: int = 2, alpha: float = LINE_ALPHA) -> np.ndarray:
    """One organ: GT outline in green, prediction in red (drawn last, on top)."""
    rgb = to_rgb(img)
    draw_contour(rgb, gt, GREEN, thickness, alpha)
    draw_contour(rgb, pred, PRED, thickness, alpha)
    return rgb


def agreement_overlay(img: np.ndarray, pred: Optional[np.ndarray], gt: Optional[np.ndarray],
                      alpha: float = 0.45, pred_colour=PRED) -> np.ndarray:
    """Accuracy at a glance: yellow = both agree (true positive, red + green), green = ground
    truth only (missed, false negative), red = prediction only (extra, false positive)."""
    rgb = to_rgb(img).astype(np.float32)
    p = np.zeros(img.shape[:2], bool) if pred is None else np.asarray(pred, bool)
    g = np.zeros(img.shape[:2], bool) if gt is None else np.asarray(gt, bool)
    for m, col in ((p & g, YELLOW), (g & ~p, GREEN), (p & ~g, pred_colour)):
        rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(col, np.float32)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def overlay_all(img: np.ndarray, liver_pred, liver_gt, tumour_pred, tumour_gt, alpha: float = LINE_ALPHA) -> np.ndarray:
    """Liver = thick lines, tumour = thin lines."""
    rgb = to_rgb(img)
    draw_contour(rgb, liver_gt, GREEN, 3, alpha)
    draw_contour(rgb, liver_pred, PRED, 3, alpha)
    draw_contour(rgb, tumour_gt, GREEN, 1, alpha)
    draw_contour(rgb, tumour_pred, PRED, 1, alpha)
    return rgb


def overlay_multi(img: np.ndarray, layers: Iterable[tuple], alpha: float = LINE_ALPHA,
                  thickness: int = 2, fill_alpha: float = 0.0) -> np.ndarray:
    """Several results on one original image: layers = [(mask, colour), ...]."""
    rgb = to_rgb(img)
    for mask, colour in layers:
        draw_contour(rgb, mask, colour, thickness, alpha, fill_alpha)
    return rgb


def mask_image(mask: Optional[np.ndarray]) -> np.ndarray:
    """Binary mask as a black/white uint8 image (prototype minimum output)."""
    return (np.asarray(mask, bool) * 255).astype(np.uint8)


def save_grid(images: Sequence[np.ndarray], titles: Sequence[str], path: str | Path,
              ncols: int = 4, cmap: str = "gray", suptitle: Optional[str] = None) -> None:
    """Save a grid of images with titles (report figures)."""
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.3 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, im, t in zip(axes, images, titles):
        ax.imshow(im, cmap=None if im.ndim == 3 else cmap, vmin=None if im.ndim == 3 else 0,
                  vmax=None if im.ndim == 3 else (255 if im.dtype == np.uint8 else None))
        ax.set_title(t, fontsize=9)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_hist_compare(images: Sequence[np.ndarray], titles: Sequence[str], path: str | Path,
                      mask: Optional[np.ndarray] = None) -> None:
    """Images on the top row, their grey-level histograms below (HE vs CLAHE figure)."""
    n = len(images)
    fig, axes = plt.subplots(2, n, figsize=(3.4 * n, 6))
    for i, (im, t) in enumerate(zip(images, titles)):
        axes[0, i].imshow(im, cmap="gray", vmin=0, vmax=255)
        axes[0, i].set_title(t, fontsize=9)
        axes[0, i].axis("off")
        vals = im[mask] if mask is not None else im.ravel()
        axes[1, i].hist(vals, bins=64, range=(0, 255), color="0.3")
        axes[1, i].set_xlim(0, 255)
        axes[1, i].set_yticks([])
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
