"""Seeded region growing (written by hand, Ch 7 similarity-based segmentation).

Starting from seed pixel(s), a region R grows over 8-connected neighbours
(Ch 2.1) while the homogeneity predicate holds:

        |I(p) - mean(R)| <= k * sigma_seed

mean(R) is updated incrementally as pixels join; sigma_seed is the standard
deviation of a small window around the seed (floored, because a smoothed
image can have near-zero local SD and the region would never grow).
"""
from __future__ import annotations

from collections import deque
from typing import Iterable, Optional

import numpy as np

_NEIGHBOURS_8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def seed_sigma(img: np.ndarray, seed: tuple[int, int], win: int = 7, floor: float = 4.0) -> float:
    r, c = seed
    h = win // 2
    patch = img[max(r - h, 0): r + h + 1, max(c - h, 0): c + h + 1].astype(np.float64)
    return max(float(patch.std()), floor)


def region_grow(img: np.ndarray, seeds: Iterable[tuple[int, int]], k: float = 2.5,
                sigma: Optional[float] = None, allowed: Optional[np.ndarray] = None,
                max_px: Optional[int] = None, sigma_win: int = 7,
                sigma_floor: float = 4.0) -> tuple[np.ndarray, bool]:
    """Grow a region from seeds. Returns (mask, leaked).

    allowed : boolean mask the region may not leave (e.g. body mask).
    max_px  : leak guard - growth stops and leaked=True if the region exceeds it.
    """
    seeds = [tuple(map(int, s)) for s in seeds]
    H, W = img.shape
    region = np.zeros((H, W), dtype=bool)
    if not seeds:
        return region, False
    if sigma is None:
        sigma = seed_sigma(img, seeds[0], sigma_win, sigma_floor)
    thr = k * sigma
    data = img.astype(np.float64)

    total, count = 0.0, 0
    queue: deque = deque()
    for r, c in seeds:
        if 0 <= r < H and 0 <= c < W and not region[r, c] and (allowed is None or allowed[r, c]):
            region[r, c] = True
            total += data[r, c]
            count += 1
            queue.append((r, c))

    leaked = False
    while queue:
        r, c = queue.popleft()
        for dr, dc in _NEIGHBOURS_8:
            rr, cc = r + dr, c + dc
            if rr < 0 or rr >= H or cc < 0 or cc >= W or region[rr, cc]:
                continue
            if allowed is not None and not allowed[rr, cc]:
                continue
            if abs(data[rr, cc] - total / count) <= thr:
                region[rr, cc] = True
                total += data[rr, cc]
                count += 1
                queue.append((rr, cc))
        if max_px is not None and count > max_px:
            leaked = True
            break
    return region, leaked
