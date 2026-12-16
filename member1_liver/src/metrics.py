"""Validation metrics for all three phases.

Phase 1: MSE / PSNR (fidelity criterion, Ch 5), CNR, edge-preservation score.
Phase 2: Dice, Jaccard (IoU), pixel precision / recall.
Phase 3: confusion matrix, accuracy, sensitivity, specificity, precision, F1.
"""
from __future__ import annotations

import cv2
import numpy as np

from .morphology import boundary


# ---------------------------------------------------------------------------
# Phase 1
# ---------------------------------------------------------------------------
def mse(ref: np.ndarray, img: np.ndarray) -> float:
    """Mean squared error = e_rms^2 between reference f and output f'."""
    d = ref.astype(np.float64) - img.astype(np.float64)
    return float(np.mean(d * d))


def psnr(ref: np.ndarray, img: np.ndarray, peak: float = 255.0) -> float:
    """PSNR = 10 log10(peak^2 / MSE) in dB; +inf for identical images."""
    m = mse(ref, img)
    if m == 0:
        return float("inf")
    return float(10.0 * np.log10(peak * peak / m))


def cnr(img: np.ndarray, roi: np.ndarray, bg: np.ndarray) -> float:
    """Contrast-to-noise ratio CNR = |mu_roi - mu_bg| / sqrt(sigma_roi^2 + sigma_bg^2).

    The noise of BOTH regions is in the denominator, so an algorithm that raises the
    contrast but also amplifies the texture inside the organ (e.g. global HE) is not
    rewarded for it.
    """
    if roi.sum() < 2 or bg.sum() < 2:
        return float("nan")
    a = img[roi].astype(np.float64)
    b = img[bg].astype(np.float64)
    sd = np.sqrt(a.var() + b.var())
    return float(abs(a.mean() - b.mean()) / sd) if sd > 0 else float("nan")


def ring(mask: np.ndarray, width: int = 10) -> np.ndarray:
    """Background ring around a mask: dilate(mask, width) - mask."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))
    dil = cv2.dilate(mask.astype(np.uint8), k).astype(bool)
    return dil & ~mask


def edge_score(img: np.ndarray, mask: np.ndarray) -> float:
    """Mean Sobel gradient magnitude on the mask boundary beta(A) (higher = sharper edges kept)."""
    b = boundary(mask)
    if b.sum() == 0:
        return float("nan")
    gx = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    return float(np.sqrt(gx * gx + gy * gy)[b].mean())


# ---------------------------------------------------------------------------
# Phase 2
# ---------------------------------------------------------------------------
def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice = 2|A n B| / (|A| + |B|). Convention: both empty -> 1.0."""
    p, g = pred.astype(bool), gt.astype(bool)
    s = p.sum() + g.sum()
    if s == 0:
        return 1.0
    return float(2.0 * np.logical_and(p, g).sum() / s)


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Jaccard = |A n B| / |A u B|. Convention: both empty -> 1.0."""
    p, g = pred.astype(bool), gt.astype(bool)
    u = np.logical_or(p, g).sum()
    if u == 0:
        return 1.0
    return float(np.logical_and(p, g).sum() / u)


def pixel_precision_recall(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Pixel precision (low = over-segmentation) and recall (low = under-segmentation)."""
    p, g = pred.astype(bool), gt.astype(bool)
    tp = np.logical_and(p, g).sum()
    prec = tp / p.sum() if p.sum() else (1.0 if g.sum() == 0 else 0.0)
    rec = tp / g.sum() if g.sum() else 1.0
    return float(prec), float(rec)


# ---------------------------------------------------------------------------
# Phase 3
# ---------------------------------------------------------------------------
def confusion(y_true, y_pred) -> np.ndarray:
    """2x2 confusion matrix [[TN, FP], [FN, TP]] with 1 = tumour (positive)."""
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(int)
    tn = int(((yt == 0) & (yp == 0)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tp = int(((yt == 1) & (yp == 1)).sum())
    return np.array([[tn, fp], [fn, tp]])


def cls_metrics(y_true, y_pred) -> dict:
    """Accuracy, sensitivity (recall), specificity, precision and F1."""
    (tn, fp), (fn, tp) = confusion(y_true, y_pred)
    n = tn + fp + fn + tp

    def safe(a, b):
        return float(a / b) if b else float("nan")

    sens = safe(tp, tp + fn)
    prec = safe(tp, tp + fp)
    f1 = safe(2 * prec * sens, prec + sens) if not np.isnan(prec + sens) else float("nan")
    return {
        "accuracy": safe(tp + tn, n),
        "sensitivity": sens,
        "specificity": safe(tn, tn + fp),
        "precision": prec,
        "f1": f1,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
