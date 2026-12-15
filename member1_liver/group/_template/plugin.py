"""TEMPLATE - copy this file to group/<your id>/plugin.py and replace segment().

The group app calls segment() for your images, for uploaded images and for other
members' images (comparison page). Rules from the lecture: classical image
processing only, no pre-trained models, no background engine.

Steps to add yourself to the group prototype:
  1. Put your original images in group/<id>/images/   (<image_id>.png, 8-bit grey - no HU)
     and, if you have them, ground-truth masks in group/<id>/ground_truth/<image_id>_<organ>.png
  2. Copy this file to group/<id>/plugin.py and call your own code inside segment().
     (No plugin? Put your result masks in group/<id>/masks/<image_id>_<organ>.png instead.)
  3. In group/members.yaml set your label / organ and `enabled: true`.
  4. Optional: put your tables / figures / Excel file in group/<id>/results/.
Run the app:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import cv2
import numpy as np

ORGANS = ["tumour"]          # the organ(s) your masks are for


def segment(image: np.ndarray, spacing: float = 1.0, image_id=None) -> dict:
    """image: uint8 grey original (H x W); spacing: mm per pixel if known.

    Return:
        masks: {organ: boolean mask (H x W)}    <- required (prototype minimum)
        info:  {name: value}                    <- optional, shown as a table (e.g. classifier output)
        steps: {title: uint8 image}             <- optional, e.g. your Phase 1 output
    """
    enhanced = cv2.medianBlur(image, 5)                                    # your Phase 1
    _, mask = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)   # your Phase 2
    return {"masks": {ORGANS[0]: mask > 0},
            "info": {"note": "template example - replace with your pipeline"},
            "steps": {"Phase 1 (example: median)": enhanced}}
