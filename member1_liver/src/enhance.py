"""Phase 1 - Image enhancement: six algorithms, two per category (lecture, 26 Nov).

Every algorithm is applied to the ORIGINAL 8-bit grey image (no HU, lecture 3 Dec),
not chained, and each is validated with average PSNR and CNR; the best one is
taken into Phase 2 (configs/*.yaml -> phase1.selected).

Histogram (Ch 2.2) - same two for every member:
    he          global histogram equalisation, CDF built inside the body mask
    clahe       contrast-limited adaptive HE on 8x8 tiles
Spatial filtering (Ch 3) - Member 1:
    median      order-statistic smoothing
    bilateral   edge-preserving: weights = spatial Gaussian x intensity (range)
                Gaussian, so pixels across an edge get ~0 weight
Frequency domain (Ch 4):
    blpf        Butterworth low-pass  H = 1 / (1 + (D/D0)^(2n))
    homomorphic ln(f) -> FFT -> H = (gH - gL)[1 - exp(-c D^2/D0^2)] + gL -> IFFT -> exp
                (high-emphasis: damps slow illumination change, boosts detail)
"""
from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np

from .imaging import body_mask, bright_mask

ALGORITHMS = {               # name -> category (order = report table order)
    "he": "histogram",
    "clahe": "histogram",
    "median": "spatial",
    "bilateral": "spatial",
    "blpf": "frequency",
    "homomorphic": "frequency",
}
LABELS = {"he": "Histogram equalisation", "clahe": "CLAHE", "median": "Median filter",
          "bilateral": "Bilateral filter", "blpf": "Butterworth low-pass", "homomorphic": "Homomorphic filter"}


# ---------------------------------------------------------------------------
# Spatial filters
# ---------------------------------------------------------------------------
def median(img: np.ndarray, k: int = 5) -> np.ndarray:
    return cv2.medianBlur(img, int(k))


def bilateral(img: np.ndarray, d: int = 9, sigma_color: float = 50, sigma_space: float = 75) -> np.ndarray:
    return cv2.bilateralFilter(img, int(d), float(sigma_color), float(sigma_space))


def add_gaussian_noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Synthetic noise for the PSNR protocol (clean reference is known)."""
    noisy = img.astype(np.float32) + rng.normal(0, sigma, img.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def add_streak_noise(img: np.ndarray, n_streaks: int, amplitude: float,
                     rng: np.random.Generator) -> np.ndarray:
    """Synthetic CT streak artefact: alternating bright/dark lines radiating from
    the densest structure (bone saturates at 255), as produced by beam hardening /
    photon starvation. Used with a known clean reference to measure PSNR."""
    h, w = img.shape
    dense = img >= 250
    if dense.any():
        ys, xs = np.where(dense)
        cy, cx = float(ys.mean()), float(xs.mean())
    else:
        cy, cx = h / 2.0, w / 2.0
    canvas = np.zeros((h, w), np.float32)
    L = 2 * max(h, w)
    for i, ang in enumerate(rng.uniform(0, np.pi, n_streaks)):
        dx, dy = np.cos(ang) * L, np.sin(ang) * L
        p1 = (int(cx - dx), int(cy - dy))
        p2 = (int(cx + dx), int(cy + dy))
        cv2.line(canvas, p1, p2, float(amplitude if i % 2 == 0 else -amplitude), 1, cv2.LINE_AA)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.8)
    return np.clip(np.round(img.astype(np.float32) + canvas), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Histogram
# ---------------------------------------------------------------------------
def hist_eq(img: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Global histogram equalisation s_k = (L-1) * CDF(r_k).

    With a mask, the CDF is built from body pixels only, so the large air/fat
    background does not dominate the mapping. Pixels outside the mask are kept.
    """
    vals = img[mask] if mask is not None else img.ravel()
    hist = np.bincount(vals.ravel(), minlength=256).astype(np.float64)
    cdf = hist.cumsum()
    cdf_min = cdf[cdf > 0][0] if (cdf > 0).any() else 0
    denom = max(cdf[-1] - cdf_min, 1)
    lut = np.clip(np.round((cdf - cdf_min) / denom * 255), 0, 255).astype(np.uint8)
    out = lut[img]
    if mask is not None:
        out = np.where(mask, out, img)
    return out


def clahe(img: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile))).apply(img)


# ---------------------------------------------------------------------------
# Frequency domain
# ---------------------------------------------------------------------------
def log_spectrum(img: np.ndarray) -> np.ndarray:
    """Centred log-magnitude spectrum log(1 + |F(u,v)|), scaled to uint8 for display.

    fftshift is equivalent to multiplying f(x,y) by (-1)^(x+y) before the DFT.
    """
    F = np.fft.fftshift(np.fft.fft2(img.astype(np.float32)))
    mag = np.log1p(np.abs(F))
    return np.round(mag / mag.max() * 255).astype(np.uint8)


def distance_grid(shape: tuple[int, int]) -> np.ndarray:
    """D(u,v): distance of each frequency sample from the centre of the rectangle."""
    P, Q = shape
    u = np.arange(P) - P / 2
    v = np.arange(Q) - Q / 2
    V, U = np.meshgrid(v, u)
    return np.sqrt(U * U + V * V)


def butterworth_lpf(shape: tuple[int, int], d0: float, n: int = 2) -> np.ndarray:
    D = distance_grid(shape)
    return 1.0 / (1.0 + (D / float(d0)) ** (2 * n))


def ideal_lpf(shape: tuple[int, int], d0: float) -> np.ndarray:
    return (distance_grid(shape) <= d0).astype(np.float64)


def homomorphic_H(shape: tuple[int, int], d0: float, gamma_l: float, gamma_h: float, c: float) -> np.ndarray:
    """Gaussian high-emphasis transfer function used by the homomorphic filter."""
    D = distance_grid(shape)
    return (gamma_h - gamma_l) * (1.0 - np.exp(-c * D * D / (float(d0) ** 2))) + gamma_l


def _filter_float(f: np.ndarray, make_H: Callable[[tuple[int, int]], np.ndarray]) -> np.ndarray:
    """pad (2M x 2N, symmetric) -> DFT -> centre -> G = H.F -> IDFT -> real part -> crop."""
    M, N = f.shape
    fp = np.pad(f.astype(np.float64), ((0, M), (0, N)), mode="symmetric")
    F = np.fft.fftshift(np.fft.fft2(fp))
    return np.real(np.fft.ifft2(np.fft.ifftshift(make_H(fp.shape) * F)))[:M, :N]


def freq_filter(img: np.ndarray, make_H: Callable[[tuple[int, int]], np.ndarray]) -> np.ndarray:
    """Frequency-domain filtering of a uint8 image (padding avoids wrap-around error)."""
    return np.clip(np.round(_filter_float(img, make_H)), 0, 255).astype(np.uint8)


def blpf(img: np.ndarray, d0: float, n: int = 2) -> np.ndarray:
    # D0 is specified for the un-padded image; padding doubles the grid, so scale by 2.
    return freq_filter(img, lambda s: butterworth_lpf(s, 2 * d0, n))


def ilpf(img: np.ndarray, d0: float) -> np.ndarray:
    return freq_filter(img, lambda s: ideal_lpf(s, 2 * d0))


def homomorphic(img: np.ndarray, d0: float = 30, gamma_l: float = 0.5, gamma_h: float = 1.5,
                c: float = 1.0, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Homomorphic filter: illumination-reflectance model f = i.r -> ln f = ln i + ln r.

    The low-frequency illumination term is scaled by gamma_l (< 1) and the
    high-frequency reflectance (detail) by gamma_h (> 1); exp() undoes the log.
    The result is rescaled to 0..255 from its 1st-99th percentile inside `mask`.
    """
    z = np.log1p(img.astype(np.float64))
    g = np.expm1(_filter_float(z, lambda s: homomorphic_H(s, 2 * d0, gamma_l, gamma_h, c)))
    ref = g[mask] if mask is not None and mask.any() else g.ravel()
    lo, hi = np.percentile(ref, [1, 99])
    out = np.clip((g - lo) / max(hi - lo, 1e-6) * 255, 0, 255)
    return np.round(out).astype(np.uint8)


# ---------------------------------------------------------------------------
# One entry point for all six algorithms
# ---------------------------------------------------------------------------
def apply_algorithm(name: str, win: np.ndarray, body: np.ndarray, cfg: dict) -> np.ndarray:
    """Apply one Phase 1 algorithm (parameters from cfg['phase1']['params'][name]) to
    the original image; pixels outside the body are set to 0."""
    p = cfg["phase1"]["params"].get(name, {})
    if name == "he":
        out = hist_eq(win, body)
    elif name == "clahe":
        out = clahe(win, p.get("clip", 2.0), p.get("tile", 8))
    elif name == "median":
        out = median(win, p.get("k", 3))
    elif name == "bilateral":
        out = bilateral(win, p.get("d", 5), p.get("sigma_color", 25), p.get("sigma_space", 25))
    elif name == "blpf":
        out = blpf(win, p.get("d0", 80), p.get("order", 2))
    elif name == "homomorphic":
        out = homomorphic(win, p.get("d0", 30), p.get("gamma_l", 0.5), p.get("gamma_h", 1.5),
                          p.get("c", 1.0), body)
    elif name in ("none", "original"):
        out = win.copy()
    else:
        raise ValueError(f"unknown Phase 1 algorithm: {name}")
    return np.where(body, out, 0).astype(np.uint8)


def enhance_chain(img: np.ndarray, cfg: dict, all_algorithms: bool = False) -> dict:
    """Body mask + the selected Phase 1 algorithm on the original 8-bit image.

    Returned keys: original, body, bright (bone / contrast vessels, excluded from the
    liver), enhanced (phase1.selected, input to liver segmentation), tumour_enhanced
    (phase1.selected_tumour, input to the lesion candidates), and with
    all_algorithms=True also algo_<name> for each of the six algorithms.
    """
    p1 = cfg["phase1"]
    img = np.asarray(img, np.uint8)
    body = body_mask(img, cfg.get("body_grey", 0))
    out = {"original": img, "body": body, "bright": bright_mask(img, body, cfg.get("bright_grey", 235))}
    out["enhanced"] = apply_algorithm(p1["selected"], img, body, cfg)
    sel_t = p1.get("selected_tumour", p1["selected"])
    out["tumour_enhanced"] = out["enhanced"] if sel_t == p1["selected"] else apply_algorithm(sel_t, img, body, cfg)
    if all_algorithms:
        for name in ALGORITHMS:
            out[f"algo_{name}"] = apply_algorithm(name, img, body, cfg)
    return out
