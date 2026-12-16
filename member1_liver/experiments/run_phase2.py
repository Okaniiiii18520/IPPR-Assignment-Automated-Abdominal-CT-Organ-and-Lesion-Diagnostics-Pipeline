"""Phase 2 - liver segmentation on the Phase 1 output, validated with Dice and IoU.

Lecture requirements (26 Nov): work on the enhanced image from Phase 1; two
segmentation algorithms from two different categories; segment all images and
report the average Dice and IoU; decide with the metrics AND the visual result;
accuracy must reach at least 75 %; show the alternatives that were tried; draw
the outline over the original image with a transparent line.

    Strategy A - thresholding category:   Multi-Otsu classes -> liver class -> morphology
    Strategy B - region-based category:   seeded region growing from an atlas seed -> morphology
    Morphology (both): opening / largest component with liver prior / closing / hole filling,
    all with hand-built disk structuring elements (src/morphology.py).

Writes (results/):
    models/<member>_calibration.json  TRAIN ground truth only: liver_ref, liver_sd, atlas centroid
    phase2_liver.csv          per image x strategy x morphology: Dice, IoU, precision, recall
    phase2_summary.csv        THE TABLE: average Dice / IoU per strategy (train 40, test 10) + PASS/FAIL
    phase2_input_ablation.csv Dice of A and B when fed each Phase 1 output (justifies phase1.selected)
    phase2_se_sweep.csv, phase2_rgk_sweep.csv   parameter sweeps (train)
    phase2_no_liver.csv       false-positive area on the no-liver images (Dice is undefined there)
    phase2_recommended.json
    fig/phase2/<image>.png            every test image: original, A, B, alternatives (transparent outlines)
    fig/phase2_alternatives_<image>.png  same image segmented from each Phase 1 output
    fig/phase2_morphology_<image>.png    erosion / dilation / opening / closing / filling steps
    fig/phase2_boxplot.png, fig/phase2_se_sweep.png
    masks/<image>_liver.png           final liver mask for every image (group prototype)
Run:  python experiments/run_phase2.py [--data-dir data]
"""
from __future__ import annotations

import copy
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _common import parse_args, summarise  # noqa: E402
from src.config import calibration_path, load_config, phase1_fingerprint, save_json  # noqa: E402
from src.dataset import iter_slices, load_manifest  # noqa: E402
from src.enhance import ALGORITHMS, LABELS, enhance_chain  # noqa: E402
from src.metrics import dice, iou, pixel_precision_recall  # noqa: E402
from src.morphology import close_, dilate, disk_se, erode, fill_holes, largest_cc  # noqa: E402
from src.segment_liver import liver_prior, multiotsu_candidate, segment_liver  # noqa: E402
from src.viz import agreement_overlay, mask_image, overlay, save_grid  # noqa: E402

LIVER_RUNS = (("A", {}), ("B", {"seed_mode": "atlas"}), ("B_cand", {"seed_mode": "candidate"}))
NAMES = {"A": "A: Multi-Otsu (thresholding)", "B": "B: region growing (region-based)",
         "B_cand": "B seeded from A (alternative)"}


def seg_scores(pred, gt):
    p, r = pixel_precision_recall(pred, gt)
    return {"dice": dice(pred, gt), "iou": iou(pred, gt), "precision": p, "recall": r}


def calibrate(df, cfg, save: bool = True) -> dict:
    """Statistics from TRAIN ground truth only (no test information is used)."""
    meds, sds, fx, fy = [], [], [], []
    for sl in iter_slices(df[df.split == "train"], cfg["paths"]["data_dir"]):
        if not sl["liver_gt"].any():
            continue
        e = enhance_chain(sl["image"], cfg)
        g = sl["liver_gt"] & ~(sl["tumour_gt"] if sl["tumour_gt"] is not None else False)
        if g.sum() < 50:
            continue
        v = e["enhanced"][g].astype(np.float64)
        meds.append(float(np.median(v)))
        sds.append(float(v.std()))
        ys, xs = np.where(e["body"])
        ly, lx = np.where(sl["liver_gt"])
        fx.append((lx.mean() - xs.min()) / max(xs.max() - xs.min(), 1))
        fy.append((ly.mean() - ys.min()) / max(ys.max() - ys.min(), 1))
    calib = {"liver_ref": float(np.median(meds)), "liver_sd": float(np.median(sds)),
             "liver_centroid_frac": [float(np.mean(fx)), float(np.mean(fy))],
             "n_train_slices": len(meds), "phase1": phase1_fingerprint(cfg)}
    if save:
        save_json(calib, calibration_path(cfg))
    return calib


def with_input(cfg, algo):
    c = copy.deepcopy(cfg)
    c["phase1"]["selected"] = algo
    return c


def morphology_figure(e, cfg, calib, sl, path):
    """Step-by-step custom-SE morphology on one liver candidate (report figure)."""
    lcfg = cfg["liver"]
    cand = multiotsu_candidate(e["enhanced"], e["body"], lcfg["otsu_classes"], calib["liver_ref"], e["bright"])
    se_o, se_c = disk_se(lcfg["open_radius"]), disk_se(lcfg["close_radius"])
    keep = liver_prior(e["body"], lcfg["region_max_x_frac"], lcfg["region_max_y_frac"])
    er = erode(cand, se_o)
    op = dilate(er, se_o)
    cc = largest_cc(op, keep)
    cl = close_(cc, se_c) & e["body"]
    fl = fill_holes(cl)
    save_grid([mask_image(cand), mask_image(er), mask_image(op), mask_image(cc), mask_image(cl),
               overlay(e["original"], fl, sl["liver_gt"])],
              ["Multi-Otsu candidate", f"erosion (disk r={lcfg['open_radius']})",
               "dilation -> opening", "largest CC + spatial prior",
               f"closing (disk r={lcfg['close_radius']})", f"hole filling  Dice={dice(fl, sl['liver_gt']):.2f}"],
              path, ncols=3, suptitle="Custom structuring elements: erosion, dilation, opening, closing, filling")


def main(argv=None):
    args = parse_args(__doc__, argv)
    cfg = load_config(args.config, args.data_dir)
    res = Path(cfg["paths"]["results_dir"])
    fig_dir = res / "fig" / "phase2"
    mask_dir = res / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    df = load_manifest(cfg["paths"]["data_dir"])
    lcfg = cfg["liver"]
    final = lcfg["strategy"]
    sel = cfg["phase1"]["selected"]

    calib = calibrate(df, cfg)
    print(f"Phase 1 input: {sel}. Calibration (train only): liver_ref={calib['liver_ref']:.1f}, "
          f"liver_sd={calib['liver_sd']:.1f}, centroid={np.round(calib['liver_centroid_frac'], 3).tolist()} "
          f"({calib['n_train_slices']} images)")
    # One calibration per Phase 1 output, for the input ablation (all from TRAIN only)
    inputs = ["original"] + list(ALGORITHMS)
    cfg_in = {a: with_input(cfg, a) for a in inputs}
    calib_in = {a: (calib if a == sel else calibrate(df, cfg_in[a], save=False)) for a in inputs}

    rows_l, rows_se, rows_k, rows_ab, rows_nl = [], [], [], [], []
    morph_fig_done, alt_fig_done = False, False
    for sl in iter_slices(df, cfg["paths"]["data_dir"]):
        e = enhance_chain(sl["image"], cfg)
        img, body, bone = e["enhanced"], e["body"], e["bright"]
        gt_l = sl["liver_gt"]
        base = {"slice_id": sl["id"], "case": sl["case"], "split": sl["split"], "tag": sl.get("tag", ""),
                "has_tumour": int(sl["tumour_gt"] is not None and sl["tumour_gt"].any())}

        # Images without liver: Dice is undefined (empty GT), so report the false-positive area.
        if not gt_l.any():
            for strat in ("A", "B"):
                o = segment_liver(img, body, cfg, strat, calib, use_morph=True, bone=bone)
                area = float(o["mask"].sum()) * float(sl["spacing"]) ** 2 / 100.0
                rows_nl.append({**base, "strategy": strat, "pred_px": int(o["mask"].sum()), "pred_cm2": area,
                                "correct_empty": int(o["mask"].sum() == 0)})
                if strat == final:
                    cv2.imwrite(str(mask_dir / f"{sl['id']}_liver.png"), mask_image(o["mask"]))
            continue

        # A vs B (+ B seeded from A) with and without morphology --------------------
        outs = {}
        for name, kw in LIVER_RUNS:
            for morph in (False, True):
                o = segment_liver(img, body, cfg, name[0], calib, use_morph=morph, bone=bone, **kw)
                outs[(name, morph)] = o["mask"]
                rows_l.append({**base, "strategy": name, "morphology": morph, "leaked": o["leaked"],
                               **seg_scores(o["mask"], gt_l)})
        cv2.imwrite(str(mask_dir / f"{sl['id']}_liver.png"), mask_image(outs[(final, True)]))

        # Which Phase 1 output works best as segmentation input? ----------------------
        alt = {}
        for a in inputs:
            ea = e if a == sel else enhance_chain(sl["image"], cfg_in[a])
            for strat in ("A", "B"):
                m = segment_liver(ea["enhanced"], body, cfg_in[a], strat, calib_in[a], bone=bone)["mask"]
                alt[(a, strat)] = m
                rows_ab.append({**base, "input": a, "strategy": strat, "dice": dice(m, gt_l), "iou": iou(m, gt_l)})

        # Parameter sweeps (train only) -------------------------------------------------
        if sl["split"] == "train":
            for r in lcfg["open_radius_grid"]:
                for strat in ("A", "B"):
                    m = segment_liver(img, body, cfg, strat, calib, open_r=r, bone=bone)["mask"]
                    rows_se.append({**base, "strategy": strat, "open_radius": r, "dice": dice(m, gt_l)})
            for k in lcfg["rg_k_grid"]:
                m = segment_liver(img, body, cfg, "B", calib, k=k, bone=bone)["mask"]
                rows_k.append({**base, "k": k, "dice": dice(m, gt_l)})
            if not morph_fig_done:
                morphology_figure(e, cfg, calib, sl, res / "fig" / f"phase2_morphology_{sl['id']}.png")
                morph_fig_done = True

        # Figures: every test image (transparent outlines on the ORIGINAL image) --------------
        if sl["split"] == "test":
            win = e["original"]
            panels = [win, img] + [overlay(win, outs[(n, True)], gt_l) for n in ("A", "B")]
            panels += [overlay(win, outs[("B", False)], gt_l), overlay(win, outs[("B_cand", True)], gt_l),
                       agreement_overlay(win, outs[(final, True)], gt_l)]
            titles = ["original", f"Phase 1 output ({LABELS.get(sel, sel)})"]
            titles += [f"{NAMES[n]}\nDice {dice(outs[(n, True)], gt_l):.2f}  IoU {iou(outs[(n, True)], gt_l):.2f}"
                       for n in ("A", "B")]
            titles += [f"B without morphology\nDice {dice(outs[('B', False)], gt_l):.2f}",
                       f"{NAMES['B_cand']}\nDice {dice(outs[('B_cand', True)], gt_l):.2f}",
                       f"accuracy map (final {final})\nyellow agree, green missed, red extra"]
            save_grid(panels, titles, fig_dir / f"{sl['id']}.png", ncols=4,
                      suptitle=f"{sl['id']} - red: prediction, green: ground truth (final = {final})")
            if not alt_fig_done and base["has_tumour"]:
                alt_fig_done = True
                ims = [overlay(win, alt[(a, final)], gt_l) for a in inputs]
                tts = [f"input: {LABELS.get(a, a)}\nDice {dice(alt[(a, final)], gt_l):.2f}" for a in inputs]
                save_grid(ims, tts, res / "fig" / f"phase2_alternatives_{sl['id']}.png", ncols=4,
                          suptitle=f"Strategy {final} on each Phase 1 output (alternatives tried)")

    dl, dse, dk, dab, dnl = map(pd.DataFrame, (rows_l, rows_se, rows_k, rows_ab, rows_nl))
    dl.to_csv(res / "phase2_liver.csv", index=False)
    dse.to_csv(res / "phase2_se_sweep.csv", index=False)
    dk.to_csv(res / "phase2_rgk_sweep.csv", index=False)
    dab.to_csv(res / "phase2_input_ablation.csv", index=False)
    dnl.to_csv(res / "phase2_no_liver.csv", index=False)

    # The table: average Dice / IoU per strategy, PASS if mean Dice >= target -----------------
    target = lcfg.get("target_dice", 0.75)
    summ = (dl.groupby(["split", "strategy", "morphology"])
              .agg(n_images=("dice", "size"), dice_mean=("dice", "mean"), dice_sd=("dice", "std"),
                   iou_mean=("iou", "mean"), iou_sd=("iou", "std"), precision=("precision", "mean"),
                   recall=("recall", "mean"), images_dice_ge_target=("dice", lambda s: int((s >= target).sum())))
              .reset_index().sort_values(["split", "strategy", "morphology"], ascending=[False, True, True]))
    summ["meets_75pct"] = np.where(summ.dice_mean >= target, "PASS", "FAIL")
    summ.to_csv(res / "phase2_summary.csv", index=False)

    # Plots -------------------------------------------------------------------------------
    if len(dse):
        s = dse.groupby(["strategy", "open_radius"]).dice.mean().unstack(0)
        ax = s.plot(marker="o", figsize=(5, 3.5))
        ax.set_xlabel("opening disk radius (px)")
        ax.set_ylabel("mean liver Dice (train)")
        ax.set_title("Dice vs structuring-element size")
        plt.tight_layout()
        plt.savefig(res / "fig" / "phase2_se_sweep.png", dpi=110)
        plt.close()
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    labels, data = [], []
    for (st, mo), g in dl[dl.split == "test"].groupby(["strategy", "morphology"]):
        labels.append(f"{st}{' +morph' if mo else ''}")
        data.append(g.dice.values)
    if data:
        ax.boxplot(data)
        ax.set_xticks(range(1, len(labels) + 1), labels)
        ax.axhline(target, ls="--", c="r", lw=1, label=f"target Dice {target:.2f}")
        ax.legend(fontsize=8)
        ax.set_ylabel("liver Dice (10 test images)")
        ax.set_title("Liver: A = Multi-Otsu, B = region growing, B_cand = B seeded from A")
        plt.tight_layout()
        plt.savefig(res / "fig" / "phase2_boxplot.png", dpi=110)
    plt.close(fig)

    # Recommendations (train only) --------------------------------------------------------
    rec = {}
    if len(dse):
        best = summarise(dse, ["strategy", "open_radius"], ["dice"]).sort_values("dice", ascending=False)
        rec["best_liver_strategy"] = best.iloc[0]["strategy"]
        rec["best_open_radius"] = int(best.iloc[0]["open_radius"])
    if len(dk):
        rec["best_rg_k"] = float(summarise(dk, "k", ["dice"]).sort_values("dice", ascending=False).iloc[0]["k"])
    abl = dab.groupby(["split", "input", "strategy"]).dice.mean().unstack(["split", "strategy"])
    if ("train", final) in abl:
        rec["best_phase1_input_for_" + final] = abl[("train", final)].idxmax()
    trs = summ[(summ.split == "train") & summ.morphology]
    rec["best_strategy_by_train_dice"] = trs.sort_values("dice_mean").iloc[-1].strategy
    fin = summ[(summ.strategy == final) & summ.morphology].set_index("split")
    rec["final"] = {"strategy": final, "phase1_input": sel,
                    **{f"{s}_dice": round(float(fin.loc[s, "dice_mean"]), 3) for s in fin.index},
                    **{f"{s}_iou": round(float(fin.loc[s, "iou_mean"]), 3) for s in fin.index},
                    "meets_75pct_test": bool(fin.loc["test", "dice_mean"] >= target) if "test" in fin.index else None}
    if len(dnl):
        rec["no_liver_images_correct_empty"] = {
            f"{st}_{sp}": f"{int(g.correct_empty.sum())}/{len(g)}" for (st, sp), g in dnl.groupby(["strategy", "split"])}
    save_json(rec, res / "phase2_recommended.json")

    pd.set_option("display.width", 170)
    print("\n== Phase 2 table: liver Dice / IoU (images that contain liver) ==")
    print(summ.round(3).to_string(index=False))
    print("\n== Input ablation: mean Dice by Phase 1 output (with morphology) ==")
    print(abl.round(3).to_string())
    if len(dnl):
        print("\nNo-liver images (Dice undefined): correctly empty / mean false-positive area (cm2)")
        print(dnl.groupby(["split", "strategy"]).agg(correct_empty=("correct_empty", "sum"), n=("pred_px", "size"),
                                                      fp_cm2=("pred_cm2", "mean")).round(1).to_string())
    print(f"leak guard fired on {int(dl.leaked.sum())} runs")
    print("\nRecommended (train):", {k: v for k, v in rec.items() if k != "final"})
    f = rec["final"]
    print(f"FINAL: strategy {final} on {sel}: test Dice {f.get('test_dice')} / IoU {f.get('test_iou')} -> "
          f"{'PASS' if f.get('meets_75pct_test') else 'FAIL'} (target {target:.2f})")
    return rec


if __name__ == "__main__":
    main()
