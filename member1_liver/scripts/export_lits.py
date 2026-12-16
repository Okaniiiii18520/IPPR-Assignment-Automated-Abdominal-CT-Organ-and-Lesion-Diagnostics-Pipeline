"""Step 2 - Export 2D axial slices from LiTS NIfTI volumes.

Usage (from the Implementation folder):
    python scripts/export_lits.py --src <folder with volume-N.nii> --out data \
        --cases 0,1,2,3,4,5,6,7 --test-cases 2,3,4

Image set required by the lecturer (26 Nov): at least 50 images containing the
organ - 40 for training and 10 for testing - plus optional images WITHOUT the
organ, so the Phase 3 table has "0" rows. Defaults reproduce Member 1's set:
    train patients : 8 liver slices + 2 no-liver slices each  (5 x 10 = 50)
    test patients  : 10 liver slices + 10 no-liver slices in total (spread over them)
Liver slices are only taken where the liver covers >= 2% of the image (the
lecturer: "use images that contain the organ"), half with tumour, half without.
No-liver slices come from the abdomen just above/below the liver.

Each slice is written as <id>.png (the 8-bit ORIGINAL image used by the whole
pipeline), <id>_liver.png and <id>_tumour.png (ground truth, 0/255);
data/manifest.csv lists them all. No Hounsfield units are kept (lecture, 3 Dec):
the scanner values are converted once by a generic percentile stretch over the
patient's pixels (src/imaging.to_uint8) - no tissue value ranges are used.
--append adds/replaces the given cases in an existing manifest (lets the export
run one patient at a time on slow machines).

Check after running: data/_orientation_check.png - the liver (green) must be
on the image LEFT. If not, change --rot90 / --flip.
Labels: 0 = background, 1 = liver, 2 = tumour (LiTS convention).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.viz import overlay, save_grid  # noqa: E402
from src.imaging import to_uint8  # noqa: E402


def orient(a: np.ndarray, rot90: int, flip: bool) -> np.ndarray:
    """Apply the same fixed transform to images and masks."""
    a = np.rot90(a, k=rot90)
    return np.fliplr(a) if flip else a


def find_cases(src: Path) -> list[tuple[str, Path, Path]]:
    cases = []
    for vol in sorted(src.glob("volume-*.nii*")):
        m = re.match(r"volume-(\d+)\.nii", vol.name)
        if not m:
            continue
        n = m.group(1)
        seg = next(iter(src.glob(f"segmentation-{n}.nii*")), None)
        if seg is None:
            print(f"  ! no segmentation for {vol.name}, skipped")
            continue
        cases.append((f"case{int(n):03d}", vol, seg))
    return cases


def pick_evenly(idx, k: int) -> list[int]:
    idx = np.asarray(idx)
    if len(idx) == 0 or k <= 0:
        return []
    if len(idx) <= k:
        return [int(i) for i in idx]
    pos = np.linspace(0, len(idx) - 1, k + 2)[1:-1].round().astype(int)
    return [int(idx[p]) for p in pos]


def split_total(total: int, n: int) -> list[int]:
    """Distribute `total` slices over n patients as evenly as possible (10 over 3 -> 4,3,3)."""
    base, rem = divmod(total, n)
    return [base + (1 if i < rem else 0) for i in range(n)]


def select_slices(seg: np.ndarray, dz_mm: float, n_liver: int, n_no_liver: int,
                  min_liver_frac: float, min_tumour_px: int) -> list[tuple[int, str]]:
    """Return [(slice_index, tag)] with tag in {tumour, healthy, no_liver}."""
    h, w, n = seg.shape
    liver_px = (seg >= 1).reshape(-1, n).sum(0)
    tumour_px = (seg == 2).reshape(-1, n).sum(0)
    liver_ok = liver_px > min_liver_frac * h * w
    tum_idx = np.where(liver_ok & (tumour_px >= min_tumour_px))[0]
    hea_idx = np.where(liver_ok & (tumour_px == 0))[0]

    # Liver slices: half with tumour, half without (fill from the other pool if short).
    n_t = min(len(tum_idx), (n_liver + 1) // 2)
    n_h = min(len(hea_idx), n_liver - n_t)
    n_t = min(len(tum_idx), n_liver - n_h)
    chosen = [(i, "tumour") for i in pick_evenly(tum_idx, n_t)]
    chosen += [(i, "healthy") for i in pick_evenly(hea_idx, n_h)]

    # No-liver slices: abdominal slices 20-150 mm above or below the liver.
    present = np.where(liver_px > 0)[0]
    if len(present) and n_no_liver > 0:
        lo, hi = present.min(), present.max()
        k = np.arange(n)
        dist_mm = np.where(k < lo, (lo - k) * dz_mm, np.where(k > hi, (k - hi) * dz_mm, 0.0))
        cand = np.where((liver_px == 0) & (dist_mm >= 20) & (dist_mm <= 150))[0]
        chosen += [(i, "no_liver") for i in pick_evenly(cand, n_no_liver)]
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder with volume-N.nii and segmentation-N.nii")
    ap.add_argument("--out", default="data")
    ap.add_argument("--cases", default=None, help="comma-separated LiTS case numbers (this member's patients)")
    ap.add_argument("--test-cases", default=None,
                    help="comma-separated case numbers used for TESTING (patient-level split)")
    ap.add_argument("--liver-per-case", type=int, default=8, help="liver slices per TRAIN patient")
    ap.add_argument("--no-liver-per-case", type=int, default=2, help="no-liver slices per TRAIN patient")
    ap.add_argument("--test-liver-total", type=int, default=10, help="liver slices over ALL test patients")
    ap.add_argument("--test-no-liver-total", type=int, default=10, help="no-liver slices over ALL test patients")
    ap.add_argument("--min-liver-frac", type=float, default=0.02)
    ap.add_argument("--min-tumour-px", type=int, default=50)
    ap.add_argument("--rot90", type=int, default=1, help="np.rot90 k applied to each slice")
    ap.add_argument("--flip", action="store_true", help="also flip left-right")
    ap.add_argument("--append", action="store_true", help="add/replace these cases in an existing manifest")
    args = ap.parse_args()

    import nibabel as nib  # imported here so the rest of the project works without it

    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = find_cases(src)
    as_ids = lambda s: [f"case{int(c):03d}" for c in s.split(",") if c.strip()]  # noqa: E731
    if args.cases:
        wanted = set(as_ids(args.cases))
        cases = [c for c in cases if c[0] in wanted]
    if not cases:
        sys.exit(f"No matching volume-*.nii files found in {src}")
    test_ids = as_ids(args.test_cases) if args.test_cases else []
    if not test_ids:
        sys.exit("Give --test-cases (patient-level split), e.g. --test-cases 2,3,4")
    all_test = sorted(test_ids)
    t_liver = dict(zip(all_test, split_total(args.test_liver_total, len(all_test))))
    t_none = dict(zip(all_test, split_total(args.test_no_liver_total, len(all_test))))
    print(f"Exporting {len(cases)} case(s); test patients: {all_test}")

    rows = []
    for case, vol_path, seg_path in cases:
        vol = nib.load(str(vol_path))
        seg = np.asarray(nib.load(str(seg_path)).dataobj).astype(np.uint8)
        zooms = vol.header.get_zooms()
        spacing, dz = float(np.mean(zooms[:2])), float(zooms[2])
        is_test = case in test_ids
        n_l = t_liver[case] if is_test else args.liver_per_case
        n_n = t_none[case] if is_test else args.no_liver_per_case
        picks = select_slices(seg, dz, n_l, n_n, args.min_liver_frac, args.min_tumour_px)
        print(f"  {case}: {seg.shape}, {spacing:.2f} mm, {'test' if is_test else 'train'}: "
              f"{sum(t != 'no_liver' for _, t in picks)} liver + {sum(t == 'no_liver' for _, t in picks)} no-liver")
        for k, tag in picks:
            raw = orient(np.asarray(vol.dataobj[:, :, k]), args.rot90, args.flip)
            raw = np.clip(np.round(raw), -1024, 3071)          # remove out-of-range padding values
            img = to_uint8(raw)
            lab = orient(seg[:, :, k], args.rot90, args.flip)
            liver, tumour = lab >= 1, lab == 2
            sid = f"{case}_s{k:03d}"
            cv2.imwrite(str(out / f"{sid}.png"), img)
            cv2.imwrite(str(out / f"{sid}_liver.png"), liver.astype(np.uint8) * 255)
            cv2.imwrite(str(out / f"{sid}_tumour.png"), tumour.astype(np.uint8) * 255)
            rows.append({"slice_id": sid, "case": case, "slice": k, "tag": tag,
                         "split": "test" if is_test else "train",
                         "has_liver": int(liver.any()), "has_tumour": int(tumour.any()),
                         "liver_px": int(liver.sum()), "tumour_px": int(tumour.sum()),
                         "spacing_mm": spacing})

    df = pd.DataFrame(rows)
    man = out / "manifest.csv"
    if args.append and man.exists():
        old = pd.read_csv(man)
        df = pd.concat([old[~old.case.isin(df.case.unique())], df], ignore_index=True)
    df = df.sort_values(["split", "case", "slice"], ascending=[False, True, True]).reset_index(drop=True)
    df.to_csv(man, index=False)

    # Orientation check: one liver slice per case
    imgs, titles = [], []
    for case, g in df[df.has_liver == 1].groupby("case"):
        r = g.iloc[len(g) // 2]
        view = cv2.imread(str(out / f"{r.slice_id}.png"), cv2.IMREAD_GRAYSCALE)
        liver = cv2.imread(str(out / f"{r.slice_id}_liver.png"), cv2.IMREAD_GRAYSCALE) > 127
        imgs.append(overlay(view, None, liver))
        titles.append(f"{case} s{r.slice}")
    save_grid(imgs[:12], titles[:12], out / "_orientation_check.png", ncols=4,
              suptitle="Liver GT (green) must be on the image LEFT")

    # ---- Checks (lecturer: >= 40 training + >= 10 test images containing the organ) ----
    tr, te = df[df.split == "train"], df[df.split == "test"]
    n_tr_l, n_te_l = int(tr.has_liver.sum()), int(te.has_liver.sum())
    print("\nChecks:")
    print(f"  patients train/test: {tr.case.nunique()} / {te.case.nunique()}")
    print(f"  liver images  train/test: {n_tr_l} / {n_te_l}  "
          f"{'OK' if n_tr_l >= 40 and n_te_l >= 10 else '(need >= 40 / >= 10 once all cases are exported)'}")
    print(f"  no-liver images train/test: {int((tr.has_liver == 0).sum())} / {int((te.has_liver == 0).sum())}")
    print(f"  tumour images train/test: {int(tr.has_tumour.sum())} / {int(te.has_tumour.sum())}")
    assert not (set(tr.case) & set(te.case)), "patient leakage"
    print(f"  manifest: {len(df)} slices -> {man}")


if __name__ == "__main__":
    main()
