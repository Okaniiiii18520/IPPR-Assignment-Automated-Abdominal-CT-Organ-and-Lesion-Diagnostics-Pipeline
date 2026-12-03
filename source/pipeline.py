import cv2
import numpy as np
import pandas as pd
import classification as cls
import enhancement as enh
import members as mem
import metrics as met
import segmentation as seg
#Phases 1-3: Per-member Pipeline
#End-to-end flow of one member (1-4): Phase 1 enhancement table -> Phase 2 segmentation table -> Phase 3 classification
#Everything here only combines functions of the other modules, so it is the single place the notebooks and the prototype call
#A tumor / organ must cover at least this many ground-truth pixels for PSNR / CNR to be measured on an image
MIN_EVAL_PX = 50

#===============================================
#Task 1: Member Enhancement Evaluation (Phase 1)
#===============================================
#--- Section 1: Six algorithms on one member's images ---
#PSNR and CNR of the member's six algorithms (HE, CLAHE, 2 spatial, 2 frequency), each applied to the ORIGINAL image
#PSNR = original vs enhanced, CNR = organ vs surrounding ring of the enhanced image (cnr_original = before enhancement)
#Returns (per_image table, summary table with the mean of every column per algorithm)
def evaluate_member_enhancement(member, split = "train"):
    organ = cls.member_organ(member)
    algorithms = enh.member_algorithms(member)
    rows = []
    for name, gray, gt in mem.iter_member(member, split, only_organ = True):
        mask = mem.binary_mask(gt, organ)
        if mask.sum() < MIN_EVAL_PX:
            continue
        for alg, fn in algorithms.items():
            rows.append({"Image": name, "Algorithm": alg, **enh.evaluate_enhancement(gray, fn(gray), mask)})
    per_image = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    summary = per_image.groupby("Algorithm", sort = False)[["psnr_db", "cnr", "cnr_original"]].mean()
    return per_image, summary

#================================================
#Task 2: Member Segmentation Evaluation (Phase 2)
#================================================
#--- Section 1: Two algorithms on one member's images ---
#Share of images that must reach this Dice score for the member's requirement (75 %)
TARGET_DICE = 0.75
#Dice and IoU of both algorithms of a member against the ground-truth mask
#Returns (per_image table, summary table with mean Dice, mean IoU and the share of images with Dice >= TARGET_DICE)
def evaluate_member_segmentation(member, split = "train"):
    organ = cls.member_organ(member)
    rows = []
    for name, gray, gt in mem.iter_member(member, split, only_organ = True):
        truth = mem.binary_mask(gt, organ)
        for which, alg in enumerate(seg.MEMBER_ALGORITHMS[member]):
            pred = seg.segment(gray, member, which)
            rows.append({"Image": name, "Algorithm": alg, "dice": met.dice_score(truth, pred), "iou": met.iou_score(truth, pred)})
    per_image = pd.DataFrame(rows)
    summary = per_image.groupby("Algorithm", sort = False).agg(dice = ("dice", "mean"), iou = ("iou", "mean"),
                                                                share_dice_ok = ("dice", lambda d: float((d >= TARGET_DICE).mean())))
    return per_image, summary

#================================
#Task 3: Result Overlay (Phase 2)
#================================
#--- Section 1: Outline of a mask on the original image ---
#Draw the outline of a mask on the original image (gray, or an RGB image that already has an outline) with a
#semi-transparent line (alpha = 1 gives a solid line)
#Returns an RGB uint8 image; the original pixels stay visible under the outline
def overlay_outline(gray, mask, color = (255, 0, 0), thickness = 1, alpha = 0.7):
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB) if gray.ndim == 2 else gray.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    layer = rgb.copy()
    cv2.drawContours(layer, contours, -1, color, thickness)
    line = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(line, contours, -1, 1, thickness)
    out = rgb.copy()
    out[line > 0] = (alpha * layer[line > 0] + (1 - alpha) * rgb[line > 0]).astype(np.uint8)
    return out
#--- Section 2: One image through the member's pipeline ---
#Segment one original image with the member's algorithm number 'which' (0 or 1)
#Returns (mask, overlay): the mask is the member's organ (members 1-2 liver, members 3-4 tumor)
def process_image(member, gray, which = 0):
    mask = seg.segment(gray, member, which)
    return mask, overlay_outline(gray, mask)

#==============================================
#Task 4: Full Pipeline of a Member (Phases 1-3)
#==============================================
#--- Section 1: Phase 1 + Phase 2 + Phase 3 in one call ---
#Run all three phases of a member on the training images (Phase 3 on the whole table, if both classes exist)
#Returns a dictionary with the Phase 1 summary, the Phase 2 summary and the Phase 3 results (None + message if the
#images without the organ are not available yet)
def run_member_pipeline(member, which = 0):
    out = {"phase1": evaluate_member_enhancement(member)[1], "phase2": evaluate_member_segmentation(member)[1]}
    try:
        out["phase3"], out["tables"] = cls.run_member_classification(member, which)
    except ValueError as err:
        out["phase3"], out["tables"] = None, str(err)
    return out

#==========================================
#Task 5: Prototype Support (Phases 1-3)
#==========================================
#--- Section 1: One image for the interface ---
#Everything the prototype window shows for one image, from the member's algorithm number 'which' (0 or 1)
#truth = ground-truth organ mask (boolean) if known, show_truth = also draw its outline in green
#Returns a dictionary: mask, overlay (RGB), area (pixels), present (area >= minimum organ size), dice and iou (None without truth)
def segment_for_display(member, which, gray, truth = None, show_truth = False):
    mask, overlay = process_image(member, gray, which)
    if show_truth and truth is not None:
        overlay = overlay_outline(overlay, truth, color = (0, 255, 0))
    area = int(mask.sum())
    return {"mask": mask, "overlay": overlay, "area": area,
            "present": area >= cls.MIN_ORGAN_PX[cls.member_organ(member)],
            "dice": None if truth is None else met.dice_score(truth, mask),
            "iou": None if truth is None else met.iou_score(truth, mask)}
