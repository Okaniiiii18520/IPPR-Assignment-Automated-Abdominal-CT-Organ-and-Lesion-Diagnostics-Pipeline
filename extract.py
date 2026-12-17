import argparse
import csv
import re
import sys
from pathlib import Path
import nibabel as nib
import numpy as np
#Extract small, shareable slice sets from LiTS NIfTI volumes
#Each patient needs a volume file and a segmentation file
#The chosen slices are saved as one patient_N.npz file per patient, with a manifest.csv that lists them
#Use --kind to pick slices with the liver, slices without it, or both (the default)

#=============================
#Task 1: Slice selection rules
#=============================
#Output sub-folders inside the data folder
LIVER_DIR, NO_LIVER_DIR = "liver_slices", "no_liver_slices"
#--- Section 1: Slices that show the liver ---
#Skip slices with almost no liver
MIN_LIVER_PX = 3000
#A slice counts as "tumor slice" above this (tumors under 200 px are too small to segment reliably)
MIN_TUMOR_PX = 200
#Max tumor slices per patient
N_TUMOR = 12
#Max liver-only (tumor-free) slices per patient
N_NORMAL = 4
#--- Section 2: Slices without the liver ---
#Body pixels (HU > BODY_HU) needed so the slice is a real abdomen / chest slice, not air
MIN_BODY_PX = 30000
BODY_HU = -300
#Max liver-free slices per patient
N_NO_LIVER = 4
#Choose up to k indices spread evenly across the list idx
def pick_evenly(idx, k):
    idx = np.asarray(idx)
    if len(idx) <= k:
        return idx
    return idx[np.linspace(0, len(idx) - 1, k).round().astype(int)]
#Indices of the slices to keep for one kind
#Returns (chosen indices, number of tumor slices among them)
def select_slices(kind, liver_px, tumor_px, body_px):
    if kind == "liver":
        tumor_idx = np.where(tumor_px >= MIN_TUMOR_PX)[0]
        normal_idx = np.where((liver_px >= MIN_LIVER_PX) & (tumor_px == 0))[0]
        tumor_pick = pick_evenly(tumor_idx, N_TUMOR)
        return np.sort(np.concatenate([tumor_pick, pick_evenly(normal_idx, N_NORMAL)])), len(tumor_pick)
    no_liver_idx = np.where((liver_px == 0) & (body_px >= MIN_BODY_PX))[0]
    return np.sort(pick_evenly(no_liver_idx, N_NO_LIVER)), 0

#======================
#Task 2: Read and write
#======================
#--- Section 1: Find the volume / segmentation pairs ---
#Returns {patient number: (volume path, segmentation path)} for every N that has both files
def find_pairs(source):
    vols = {int(re.search(r"volume-(\d+)", p.name).group(1)): p for p in source.glob("volume-*.nii*")}
    segs = {int(re.search(r"segmentation-(\d+)", p.name).group(1)): p for p in source.glob("segmentation-*.nii*")}
    print("volumes:", sorted(vols), "| segmentations:", sorted(segs))
    pairs = {n: (vols[n], segs[n]) for n in sorted(set(vols) & set(segs))}
    print("usable pairs:", list(pairs))
    return pairs
#--- Section 2: Save the chosen slices of one patient ---
#get_fdata applies the NIfTI scaling, so the values are true HU
#rot90(k = 3) matches the orientation used in the original repo's display code (utilities.load_patient rotates it back to the standard view)
def save_patient(folder, n, vol, seg, chosen):
    hu = np.stack([np.rot90(vol[:, :, i], 3) for i in chosen]).astype(np.int16)
    mk = np.stack([np.rot90(seg[:, :, i], 3) for i in chosen])
    np.savez_compressed(folder / f"patient_{n}.npz", hu=hu, mask=mk, index=chosen)
    return hu
#--- Section 3: Orientation ---
#The LiTS volumes are not all stored the same way round, so every patient is turned to the same view: front of the body up and the liver on the left of the image
#Upside down: some volumes (for example 53 to 67 and 123 to 130) have the front of the body at the low end of axis 1, which the file's affine tells
#Mirrored: some volumes (68 to 80) have the liver on the right, which the affine does not tell reliably, so the side is measured on the liver mask
#Returns the two flips (axis 0 and axis 1) as slices, so they can be applied to a whole volume or to single slices
def view_flips(seg, affine):
    same, turned = slice(None), slice(None, None, -1)
    liver_per_column = (seg >= 1).sum(axis = (1, 2))
    mirrored = liver_per_column.sum() > 0 and np.average(np.arange(len(liver_per_column)), weights = liver_per_column) > len(liver_per_column) / 2
    return turned if mirrored else same, turned if nib.aff2axcodes(affine)[1] == "P" else same
#Returns the volume and the mask, always turned together
def standard_view(vol, seg, affine):
    flips = view_flips(seg, affine)
    return vol[flips], seg[flips]
#--- Section 4: Whole extraction ---
#Extract one kind of slices ("liver" or "no_liver") of every patient into <data>/<subfolder>
def extract(pairs, data_dir, kind):
    folder = data_dir / (LIVER_DIR if kind == "liver" else NO_LIVER_DIR)
    folder.mkdir(parents = True, exist_ok = True)
    rows = []
    for n, (vol_path, seg_path) in pairs.items():
        vol_file = nib.load(str(vol_path))
        vol = vol_file.get_fdata(dtype = np.float32)
        #Read in the file's own small type to save memory
        seg = np.rint(np.asarray(nib.load(str(seg_path)).dataobj)).astype(np.uint8)
        if vol.shape != seg.shape:
            print(f"patient {n}: shape mismatch {vol.shape} vs {seg.shape}, skipped")
            continue
        vol, seg = standard_view(vol, seg, vol_file.affine)
        liver_px = (seg >= 1).sum(axis = (0, 1))
        tumor_px = (seg == 2).sum(axis = (0, 1))
        body_px = (vol > BODY_HU).sum(axis = (0, 1))
        chosen, n_tumor = select_slices(kind, liver_px, tumor_px, body_px)
        if len(chosen) == 0:
            print(f"patient {n}: no suitable {kind} slices, skipped")
            continue
        hu = save_patient(folder, n, vol, seg, chosen)
        rows += [[n, int(i), int(liver_px[i]), int(tumor_px[i])] for i in chosen]
        print(f"patient {n} ({kind}): {len(chosen)} slices ({n_tumor} tumor), HU range {hu.min()}..{hu.max()}")
    with open(folder / "manifest.csv", "w", newline = "") as f:
        w = csv.writer(f)
        w.writerow(["patient", "slice", "liver_px", "tumor_px"])
        w.writerows(rows)
    print("done ->", folder)

def main():
    parser = argparse.ArgumentParser(description = "Extract slice sets from LiTS NIfTI volumes", usage = __doc__)
    parser.add_argument("source", help = "folder with volume-N.nii and segmentation-N.nii")
    parser.add_argument("data", help = "data folder that receives liver_slices/ and no_liver_slices/")
    parser.add_argument("--kind", choices = ["liver", "no_liver", "both"], default = "both")
    args = parser.parse_args()
    pairs = find_pairs(Path(args.source))
    if not pairs:
        sys.exit("No matching volume/segmentation pairs found.")
    for kind in (["liver", "no_liver"] if args.kind == "both" else [args.kind]):
        extract(pairs, Path(args.data), kind)

if __name__ == "__main__":
    main()