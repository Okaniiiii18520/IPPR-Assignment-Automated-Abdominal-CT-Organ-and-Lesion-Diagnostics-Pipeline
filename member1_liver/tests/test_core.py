"""Unit checks for the shared modules (Step 3) and small phantom tests.

Run from the Implementation folder:  pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skimage.metrics import peak_signal_noise_ratio  # noqa: E402
from skimage.morphology import disk  # noqa: E402

from src.enhance import blpf, hist_eq  # noqa: E402
from src.features import FEATURE_NAMES, glcm_features, shape_features  # noqa: E402
from src.metrics import cls_metrics, cnr, dice, iou, psnr  # noqa: E402
from src.morphology import boundary, close_, disk_se, fill_holes, largest_cc, open_  # noqa: E402
from src.region_growing import region_grow  # noqa: E402
from src.imaging import body_mask, to_uint8  # noqa: E402

RNG = np.random.default_rng(0)


def square(n=40, a=10, b=30):
    m = np.zeros((n, n), bool)
    m[a:b, a:b] = True
    return m


# --- metrics ---------------------------------------------------------------
def test_dice_iou_identities():
    a = square()
    assert dice(a, a) == 1.0
    assert dice(a, ~a) == 0.0
    b = np.roll(a, 5, axis=1)
    d, j = dice(a, b), iou(a, b)
    assert j == pytest.approx(d / (2 - d))
    assert dice(np.zeros_like(a), np.zeros_like(a)) == 1.0       # empty-empty convention


def test_psnr():
    x = RNG.integers(0, 256, (64, 64)).astype(np.uint8)
    assert psnr(x, x) == float("inf")
    y = np.clip(x.astype(int) + RNG.integers(-5, 6, x.shape), 0, 255).astype(np.uint8)
    assert psnr(x, y) == pytest.approx(peak_signal_noise_ratio(x, y, data_range=255), rel=1e-6)


def test_cnr_positive():
    img = np.full((40, 40), 50, np.uint8)
    roi = square()
    img[roi] = 100
    img[~roi] += RNG.integers(0, 5, (~roi).sum()).astype(np.uint8)
    assert cnr(img, roi, ~roi) > 10


def test_cls_metrics():
    m = cls_metrics([1, 1, 0, 0], [1, 0, 0, 1])
    assert m["accuracy"] == 0.5 and m["sensitivity"] == 0.5 and m["specificity"] == 0.5
    assert m["tp"] == 1 and m["fp"] == 1 and m["fn"] == 1 and m["tn"] == 1


# --- morphology -------------------------------------------------------------
def test_disk_se_matches_skimage():
    for r in (1, 3, 7):
        assert np.array_equal(disk_se(r), disk(r).astype(np.uint8))


def test_boundary_is_one_pixel_ring():
    a = square()
    b = boundary(a)
    assert b.sum() == 4 * 20 - 4                                   # perimeter of a 20x20 square
    assert not b[15:25, 15:25].any()


def test_fill_holes_and_open_close():
    a = square()
    a[18:22, 18:22] = False                                         # hole
    assert fill_holes(a).sum() == square().sum()
    bridged = square(60, 5, 25) | square(60, 35, 55)
    bridged[14:16, 25:35] = True                                    # 2-px bridge
    assert largest_cc(open_(bridged, disk_se(2))).sum() < bridged.sum() / 2 + 50
    assert close_(a, disk_se(3)).sum() >= a.sum()


# --- 8-bit images, no HU ------------------------------------------------------
def test_to_uint8_and_body_mask():
    raw = np.full((64, 64), -1000.0)
    raw[10:54, 10:54] = np.linspace(20, 120, 44 * 44).reshape(44, 44)   # tissue
    img = to_uint8(raw)
    assert img.dtype == np.uint8 and img.min() == 0 and img.max() == 255
    bm = body_mask(img)                                             # opening only rounds the corners
    assert 0.98 * 44 * 44 <= bm.sum() <= 44 * 44 and not bm[:10].any()


# --- enhancement ------------------------------------------------------------
def test_blpf_large_cutoff_is_identity():
    x = RNG.integers(0, 256, (64, 64)).astype(np.uint8)
    assert psnr(x, blpf(x, 10_000, 2)) > 40


def test_hist_eq_spreads_range():
    x = RNG.integers(100, 140, (64, 64)).astype(np.uint8)
    y = hist_eq(x)
    assert y.min() == 0 and y.max() == 255


# --- region growing ---------------------------------------------------------
def test_region_grow_stays_inside_object():
    img = np.full((50, 50), 40, np.uint8)
    obj = square(50, 10, 40)
    img[obj] = 150
    img = np.clip(img + RNG.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    reg, leaked = region_grow(img, [(25, 25)], k=3.0, sigma=4.0)
    assert not leaked and dice(reg, obj) > 0.95


# --- features ---------------------------------------------------------------
def test_shape_and_glcm_features():
    m = np.zeros((60, 60), bool)
    yy, xx = np.mgrid[:60, :60]
    m[(yy - 30) ** 2 + (xx - 30) ** 2 <= 15 ** 2] = True
    f = shape_features(m, 1.0)
    assert 0.8 < f["circularity"] <= 1.1 and f["eccentricity"] < 0.2
    img = RNG.integers(0, 256, (60, 60)).astype(np.uint8)
    g = glcm_features(img, m, 32, [1, 2])
    assert all(np.isfinite(v) for v in g.values())
    assert 0 <= g["glcm_energy_mean"] <= 1
    assert len(FEATURE_NAMES) >= 10                                 # lecture: at least 10 features


# --- added in the review: new behaviour -------------------------------------
def test_streak_noise_changes_image_but_keeps_range():
    from src.enhance import add_streak_noise
    img = np.full((64, 64), 120, np.uint8)
    img[30:34, 30:34] = 255                                         # "bone"
    out = add_streak_noise(img, 10, 25, np.random.default_rng(0))
    assert out.dtype == np.uint8 and psnr(img, out) < 40 and (out != img).mean() > 0.05


def test_minima_seeds_find_dark_blob():
    from src.segment_tumour import minima_seeds
    img = np.full((60, 60), 150, np.uint8)
    yy, xx = np.mgrid[:60, :60]
    img[(yy - 30) ** 2 + (xx - 25) ** 2 <= 36] = 90
    img = np.clip(img + RNG.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    roi = np.ones_like(img, bool)
    seeds = minima_seeds(img, roi, 5, 150 - 12)
    assert seeds and all((s[0] - 30) ** 2 + (s[1] - 25) ** 2 <= 36 for s in seeds)


def test_glcm_per_angle_has_four_angles():
    from src.features import glcm_per_angle
    m = square(40, 5, 35)
    g = glcm_per_angle(RNG.integers(0, 256, (40, 40)).astype(np.uint8), m)
    assert {k.rsplit("_", 1)[1] for k in g} == {"0", "45", "90", "135"} and len(g) == 5 * 4


def _phantom_cfg():
    from src.config import load_config
    cfg = load_config("configs/member1.yaml")
    cfg["liver"]["open_radius"] = 5          # phantom is 256 px (half of a CT slice): smaller SE
    return cfg


def test_pipeline_end_to_end_on_phantom():
    """Integration: 8-bit phantom image -> liver mask + lesion candidates + 20 image features."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from make_synthetic import phantom
    from src.enhance import enhance_chain
    from src.pipeline import run_slice
    cfg = _phantom_cfg()
    img, liver, tumour = phantom(np.random.default_rng(3), n_tumours=1)
    e = enhance_chain(img, cfg)
    g = liver & ~tumour
    ys, xs = np.where(e["body"])
    ly, lx = np.where(liver)
    calib = {"liver_ref": float(np.median(e["enhanced"][g])), "liver_sd": float(e["enhanced"][g].std()),
             "liver_centroid_frac": [(lx.mean() - xs.min()) / (xs.max() - xs.min()),
                                     (ly.mean() - ys.min()) / (ys.max() - ys.min())]}
    for strat in ("A", "B"):
        o = run_slice(img, cfg, calib, 1.5, liver_strategy=strat)
        assert dice(o["liver"], liver) > 0.6, strat
        assert not (o["liver"] & e["bright"]).any()                  # never includes bone
        assert any((c & tumour).any() for c in o["lesions"]), strat  # the lesion is a candidate
        assert len(o["features"]) == len(FEATURE_NAMES) and o["features"]["organ_area_cm2"] > 0


# --- lecture 26 Nov: six Phase 1 algorithms, transparent outlines, features, group app ----
def test_six_phase1_algorithms_two_per_category():
    from src.enhance import ALGORITHMS, apply_algorithm
    cfg = _phantom_cfg()
    assert sorted(ALGORITHMS.values()).count("histogram") == 2
    assert list(ALGORITHMS.values()).count("spatial") == 2 and list(ALGORITHMS.values()).count("frequency") == 2
    img = RNG.integers(40, 200, (64, 64)).astype(np.uint8)
    body = np.ones_like(img, bool)
    for name in ALGORITHMS:
        out = apply_algorithm(name, img, body, cfg)
        assert out.shape == img.shape and out.dtype == np.uint8, name
    assert cfg["phase1"]["selected"] in ALGORITHMS


def test_homomorphic_damps_illumination():
    """A slow brightness ramp (illumination) is reduced relative to fine detail."""
    from src.enhance import homomorphic
    yy, xx = np.mgrid[:128, :128]
    ramp = 60 + xx * 1.0                                            # illumination
    detail = 15 * ((yy // 4 + xx // 4) % 2)                         # reflectance texture
    img = np.clip(ramp + detail, 0, 255).astype(np.uint8)
    out = homomorphic(img, d0=10, gamma_l=0.5, gamma_h=1.5).astype(float)
    ramp_in = img[:, 120:].mean() - img[:, :8].mean()
    ramp_out = out[:, 120:].mean() - out[:, :8].mean()
    det_in = np.abs(np.diff(img.astype(float), axis=0)).mean()
    det_out = np.abs(np.diff(out, axis=0)).mean()
    assert ramp_out / det_out < ramp_in / det_in


def test_transparent_outline_blends():
    from src.viz import RED, draw_contour, to_rgb
    img = np.full((40, 40), 100, np.uint8)
    rgb = draw_contour(to_rgb(img), square(), RED, 1, alpha=0.5)
    line = (rgb != 100).any(axis=2)
    assert line.any()
    px = rgb[line][0]
    assert 100 < px[0] < 255 and px[1] == round(0.5 * 100 + 0.5 * RED[1])   # 50 % red over grey 100


def test_image_features_zero_without_liver():
    from src.features import image_features
    cfg = _phantom_cfg()
    img = np.zeros((64, 64), np.uint8)
    f = image_features(img, np.ones((64, 64), bool), np.zeros((64, 64), bool), [], 1.0, cfg)
    assert len(f) == len(FEATURE_NAMES) and all(v == 0 for v in f.values())


def test_group_registry_and_template_plugin():
    from group.registry import ROOT, get_result, load_members
    members = load_members()
    assert members[0]["id"] == "member1" and members[0]["enabled"]
    tmpl = {"id": "tmpl", "organs": ["tumour"], "plugin": ROOT / "group/_template/plugin.py", "masks": None}
    img = RNG.integers(0, 256, (32, 32)).astype(np.uint8)
    r = get_result(tmpl, None, img)
    assert r["source"].startswith("plugin") and r["masks"]["tumour"].shape == img.shape
