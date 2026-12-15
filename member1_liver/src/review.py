"""Test-image review: metrics plus a plain-language reason WHY a result is good or bad.

Lecture (26 Nov): in the video, show each of the 10 test images and explain why the
result is good or bad. The reasons come from simple, explainable checks on the
image and the prediction (always confirm them by looking at the overlay):

  * over-segmentation (precision low)  -> leak into stomach / heart / abdominal wall
  * under-segmentation (recall low)    -> a lobe was cut off by the largest-component
                                          step or region growing stopped early
  * large tumour inside the liver      -> breaks the "uniform liver intensity" assumption
  * small liver cross-section          -> few pixels for the seed and the morphology
  * liver brightness far from the training reference -> contrast phase differs
  * weak liver/neighbour contrast (CNR) -> boundary hard to find for any intensity method
"""
from __future__ import annotations

import numpy as np

from .metrics import cnr, dice, iou, pixel_precision_recall, ring


def _grade(d: float, target: float) -> str:
    if d >= 0.9:
        return "good"
    return "acceptable" if d >= target else "poor"


def review_image(sl: dict, o: dict, cfg: dict, calib: dict | None = None) -> dict:
    """sl = dataset slice dict (with ground truth); o = run_slice output (with a model)."""
    calib = calib or {}
    target = cfg["liver"].get("target_dice", 0.75)
    gt = sl["liver_gt"]
    gt_t = sl["tumour_gt"] if sl.get("tumour_gt") is not None else np.zeros_like(gt)
    pred = o["liver"]
    spacing = float(sl.get("spacing", 1.0))
    px_cm2 = spacing * spacing / 100.0
    r = {"image_id": sl["id"], "split": sl["split"], "has_liver": int(gt.any()), "has_tumour": int(gt_t.any()),
         "pred_liver": o.get("pred_liver"), "pred_tumour": o.get("pred_tumour")}
    reasons = []

    if not gt.any():                                            # extra image without liver
        r.update({"dice": np.nan, "iou": np.nan, "precision": np.nan, "recall": np.nan,
                  "segmented_cm2": float(pred.sum() * px_cm2)})
        if o.get("pred_liver") == 0:
            r["verdict"] = "good"
            if pred.any():
                reasons.append(f"segmentation stage still marked {pred.sum() * px_cm2:.0f} cm2 of other tissue "
                               f"(mean grey {o['features']['grey_mean']:.0f}, not liver-like), but the classifier "
                               "correctly rejected it, so no liver is shown")
            else:
                reasons.append("nothing liver-like was segmented and the classifier said 'no liver'")
        else:
            r["verdict"] = "poor"
            reasons.append(f"a {pred.sum() * px_cm2:.0f} cm2 region with liver-like brightness "
                           f"(mean grey {o['features']['grey_mean']:.0f}, e.g. spleen / heart / stomach wall) was "
                           "accepted as liver by the classifier")
        r["reasons"] = "; ".join(reasons)
        return r

    d, j = dice(pred, gt), iou(pred, gt)
    p, rc = pixel_precision_recall(pred, gt)
    r.update({"dice": d, "iou": j, "precision": p, "recall": rc, "segmented_cm2": float(pred.sum() * px_cm2),
              "liver_cm2": float(gt.sum() * px_cm2)})
    r["verdict"] = _grade(d, target)

    # Segmentation reasons ----------------------------------------------------------------
    if d >= 0.9:
        reasons.append("outline follows the liver boundary closely")
    if p < 0.85:
        reasons.append(f"over-segmentation (precision {p:.2f}): region leaked into a neighbouring organ or "
                       "the abdominal wall with similar brightness")
    tfrac = float(gt_t.sum() / max(gt.sum(), 1))
    missed = gt & ~pred
    in_tum = float((missed & gt_t).sum() / max(missed.sum(), 1))
    if rc < 0.85 and not (tfrac > 0.1 and in_tum > 0.5):
        reasons.append(f"under-segmentation (recall {rc:.2f}): part of the liver was cut off (separate lobe "
                       "dropped by the largest-component step, or region growing stopped at a darker area)")
    if tfrac > 0.1 and rc < 0.85 and in_tum > 0.5:
        reasons.append(f"under-segmentation (recall {rc:.2f}): tumour covers {tfrac:.0%} of the liver and {in_tum:.0%} of the missed area is the tumour "
                       "itself: the dark lesion at the liver edge was left out (hole filling only closes lesions "
                       "fully inside the liver), while the ground-truth liver includes it")
    elif tfrac > 0.1:
        reasons.append(f"tumour covers {tfrac:.0%} of the liver, so the liver is not uniformly bright")
    if gt.sum() * px_cm2 < 40:
        reasons.append(f"small liver cross-section ({gt.sum() * px_cm2:.0f} cm2) at the top/bottom of the organ")
    if calib.get("liver_ref") is not None:
        v = o["enhanced"][gt & ~gt_t]
        if v.size and abs(float(np.median(v)) - calib["liver_ref"]) > 2.5 * max(calib.get("liver_sd", 10), 8):
            reasons.append(f"liver brightness ({np.median(v):.0f}) differs from the training reference "
                           f"({calib['liver_ref']:.0f}) - different contrast phase / scanner")
    c = cnr(o["enhanced"], gt, ring(gt, 10))
    r["cnr"] = c
    if c == c and c < 1.0:
        reasons.append(f"low liver-to-neighbour contrast (CNR {c:.2f}) makes the boundary hard to find")
    if o.get("liver_leaked"):
        reasons.append("leak guard fired: region growing was restarted with a tighter threshold")

    # Classification reasons ----------------------------------------------------------------
    if o.get("pred_tumour") is not None:
        f = o["features"]
        if gt_t.any() and not o["pred_tumour"]:
            area = gt_t.sum() * px_cm2
            liver_only = gt & ~gt_t
            diff = float(sl["image"][liver_only].mean() - sl["image"][gt_t].mean()) if liver_only.any() else 0.0
            why = f"tumour missed: lesion {area:.1f} cm2, {diff:.0f} grey levels darker than the liver"
            if f["n_lesion_cand"] == 0:
                why += "; no dark candidate was found inside the predicted liver"
            elif diff < 8:
                why += "; low contrast, its features look like healthy liver"
            reasons.append(why)
        elif not gt_t.any() and o["pred_tumour"]:
            reasons.append(f"false tumour alarm: {int(f['n_lesion_cand'])} dark candidate(s) inside the liver "
                           "(vessels / partial-volume rim) looked lesion-like")
        elif gt_t.any():
            reasons.append("tumour correctly detected")
        else:
            reasons.append("correctly classified as tumour-free")
    if o.get("pred_liver") == 0:
        r["verdict"] = "poor"
        reasons.append("classifier said 'no liver', so the segmentation is hidden")
    r["reasons"] = "; ".join(reasons) if reasons else "boundary error only"
    return r
