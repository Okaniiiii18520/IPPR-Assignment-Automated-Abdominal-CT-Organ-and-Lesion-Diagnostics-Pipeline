"""End-to-end pipeline for ONE image: 8-bit original -> Phase 1 -> Phase 2 -> Phase 3 (no HU).

Used by the experiment scripts, scripts/predict.py and the prototype app, so the
numbers in the app are produced by exactly the same code as the report results.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .config import calibration_path, load_json, model_path
from .enhance import enhance_chain
from .features import FEATURE_NAMES, feature_vector, image_features
from .segment_liver import segment_liver
from .segment_tumour import segment_tumour


def run_slice(img: np.ndarray, cfg: dict, calib: Optional[dict] = None, spacing: float = 1.0,
              model_bundle: Optional[dict] = None, liver_strategy: Optional[str] = None,
              all_algorithms: bool = False) -> dict:
    """Run the full chain on one image and return every intermediate result.

    Keys: original (8-bit input image), enhanced (Phase 1 output), liver (Phase 2
    mask), lesions (dark candidates inside the liver), features (F1..F20 dict) and,
    if a model is given, pred_liver / pred_tumour (0/1), score_*, diagnosis and
    liver_final (the liver mask, cleared when the classifier says there is no liver).
    """
    calib = calib or {}
    out = enhance_chain(img, cfg, all_algorithms=all_algorithms)
    body = out["body"]

    liv = segment_liver(out["enhanced"], body, cfg, strategy=liver_strategy, calib=calib, bone=out["bright"])
    if liv["mask"].any():
        tum = segment_tumour(out["tumour_enhanced"], liv["mask"], cfg, spacing, strategy=cfg["tumour"]["strategy"])
    else:
        tum = {"mask": np.zeros_like(liv["mask"]), "candidates": []}
    out.update({"liver": liv["mask"], "liver_seed": liv["seed"], "liver_leaked": liv["leaked"],
                "lesions": tum["candidates"], "lesion_mask": tum["mask"]})
    out["features"] = image_features(out["original"], body, liv["mask"], tum["candidates"], spacing, cfg)

    out["liver_final"] = liv["mask"]
    if model_bundle is not None:
        x = feature_vector(out["features"])
        for label, model in model_bundle["models"].items():
            out[f"pred_{label}"] = int(model.predict(x)[0])
            # SVM: signed distance to the hyperplane; k-NN: fraction of neighbours voting "present" - 0.5
            out[f"score_{label}"] = (float(model.decision_function(x)[0]) if hasattr(model, "decision_function")
                                     else float(model.predict_proba(x)[0, 1]) - 0.5)
        has_liver = out.get("pred_liver", 1)
        if not has_liver:
            out["liver_final"] = np.zeros_like(liv["mask"])
        out["pred_tumour"] = int(out.get("pred_tumour", 0) and has_liver)
        out["diagnosis"] = ("No liver in this image" if not has_liver else
                            "Liver with suspected tumour" if out["pred_tumour"] else "Liver, no tumour detected")
    return out


def load_member_models(cfg: dict) -> tuple[Optional[dict], dict]:
    """(model bundle or None, calibration dict or {}) for this member's config."""
    calib = load_json(calibration_path(cfg)) if calibration_path(cfg).exists() else {}
    bundle = None
    if model_path(cfg).exists():
        from .classify import load_model
        bundle = load_model(model_path(cfg))
    return bundle, calib


__all__ = ["run_slice", "load_member_models", "FEATURE_NAMES"]
