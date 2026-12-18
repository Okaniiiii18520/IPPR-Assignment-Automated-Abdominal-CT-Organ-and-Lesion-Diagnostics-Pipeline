import argparse
import sys
from pathlib import Path
import cv2
import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent / "source"))
import extract as ext
import segmentation as seg
import utilities as util
#Build the image sets of members 2, 3 and 4 (after extract.py)
#Member 2 does liver segmentation and members 3 and 4 do tumor segmentation
#Member 1 has his own pipeline and images in member1_liver/, so no images are written for him
#Patients are split into 4 disjoint groups, so no image (and no patient) is shared between members
#Each member gets N_TRAIN + N_TEST = 50 images WITH the organ (the test images come from patients not used for that member's training images) plus images WITHOUT the organ:
#Member 2 (liver): slices with no liver at all (data/no_liver_slices, made by extract.py --kind no_liver)
#Members 3-4 (tumor): tumor-free liver slices
#The sets are built in two steps:
#Step 1 (Tasks 1 and 2): the training images of all members and the test images of member 2 come from the 30 original patients
#Step 2 (Task 3): the test images of members 3 and 4 come from a larger set of scans and show large, clearly visible tumors inside the liver, chosen by measurements on the image and never by a Dice score
#Organ present file format: <out>/member<k>/{train,test}/{images,masks}/m<k>_p<patient>_s<slice>.png
#Organ absent file format: <out>/member<k>/{train,test}/{images,masks}/m<k>_p<patient>_s<slice>_neg.png
#<out>/assignments.csv (one row per image, has_organ = 1 / 0)
#images = liver-window grayscale (0-255, 8-bit), masks = 0 background, 1 liver, 2 tumor
#The result is written to data_rebuilt/ and compared with data/, and the project's own images in data/ are never overwritten
#Run with: python build_member_sets.py --scans <folder with volume-N.nii and segmentation-N.nii>

#=======================
#Task 1: Selection rules
#=======================
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "data_rebuilt"
#The 30 original patients (LiTS 0 to 30, number 9 is not available)
ORIGINAL_PATIENTS = [p for p in range(31) if p != 9]
#Images with the organ
N_TRAIN, N_TEST = 40, 10
#Images without the organ
N_NEG_TRAIN, N_NEG_TEST = 10, 5
#Test images must come from at least this many patients (a single patient is not a varied test set)
MIN_TEST_PATIENTS = 3
#A liver slice must show a reasonable amount of liver
MIN_LIVER_PX = 3000
#A tumor slice must contain at least this many tumor pixels (selection rule, same as extract.py)
MIN_TUMOR_PX = 200
#member -> (organ, number of patients). 6 + 6 + 9 + 9 = 30 patients
#Group 1 was member 1's set in the first version of the project. It stays in the split, so the other members keep exactly the same patients, but its images are not written
UNUSED_GROUP = 1
MEMBERS = {1: ("liver", 6), 2: ("liver", 6), 3: ("tumor", 9), 4: ("tumor", 9)}
#Candidate slices of one organ type, from the liver_slices manifest
def candidate_slices(manifest, organ):
    if organ == "liver":
        return manifest[manifest.liver_px >= MIN_LIVER_PX]
    return manifest[manifest.tumor_px >= MIN_TUMOR_PX]
#Candidate no-organ slices of one organ type: for liver members, slices without liver (no_liver manifest), and for tumor members, liver slices without tumor
def negative_candidates(organ, liver_manifest, no_liver_manifest):
    if organ == "liver":
        return None if no_liver_manifest is None else no_liver_manifest[no_liver_manifest.liver_px == 0]
    return liver_manifest[(liver_manifest.liver_px >= MIN_LIVER_PX) & (liver_manifest.tumor_px == 0)]
#Pick n slices spread evenly over the list (keeps variety across patients and slice levels)
def spread(df, n):
    df = df.sort_values(["patient", "slice"]).reset_index(drop = True)
    idx = np.unique(np.linspace(0, len(df) - 1, n).round().astype(int))
    return df.iloc[idx]

#==================================
#Task 2: Assign patients and images
#==================================
#--- Section 1: Images with the organ ---
#Chooses 10 test images from held-out patients and 40 train images from the rest
#Returns None if this patient group cannot supply 40 + 10 images
def choose_images(cand, patients, rng):
    patients = list(rng.permutation(patients))
    test_pids, n_test = [], 0
    #Take patients into the test set until there are >= 10 images from at least MIN_TEST_PATIENTS patients (patients without candidate slices are skipped)
    for p in patients:
        if n_test >= N_TEST and len(test_pids) >= MIN_TEST_PATIENTS:
            break
        n_p = int((cand.patient == p).sum())
        if n_p == 0:
            continue
        test_pids.append(p)
        n_test += n_p
    train_pids = [p for p in patients if p not in test_pids]
    test_pool = cand[cand.patient.isin(test_pids)]
    train_pool = cand[cand.patient.isin(train_pids)]
    if len(test_pool) < N_TEST or len(train_pool) < N_TRAIN:
        return None
    return spread(train_pool, N_TRAIN), spread(test_pool, N_TEST)
#Try random patient groupings (fixed seeds) until all four groups get their 50 images
def assign(manifest):
    all_pids = sorted(manifest.patient.unique())
    for seed in range(1000):
        rng = np.random.default_rng(seed)
        shuffled = list(rng.permutation(all_pids))
        out, start = {}, 0
        for k, (organ, n_pat) in MEMBERS.items():
            group = shuffled[start:start + n_pat]
            start += n_pat
            res = choose_images(candidate_slices(manifest, organ), group, rng)
            if res is None:
                break
            out[k] = (organ, group, res)
        if len(out) == len(MEMBERS):
            return seed, out
    raise RuntimeError("no valid assignment found")
#--- Section 2: Images without the organ ---
#Picks the no-organ images of one member from the same patients as its train / test organ images
#Returns (train, test) tables, and a table is empty (with a warning) if its patients have no suitable slices
def choose_negatives(k, organ, train, test, liver_manifest, no_liver_manifest):
    pool = negative_candidates(organ, liver_manifest, no_liver_manifest)
    if pool is None:
        print(f"member {k}: no data/no_liver_slices manifest, no-organ images skipped (run: python extract.py <nii folder> data --kind no_liver)")
        return pool, pool
    out = []
    for part, n in ((train, N_NEG_TRAIN), (test, N_NEG_TEST)):
        sub = pool[pool.patient.isin(part.patient.unique())]
        if len(sub) < n:
            print(f"member {k}: only {len(sub)} no-organ slices for {n} wanted")
        out.append(spread(sub, min(n, len(sub))) if len(sub) else sub)
    return out[0], out[1]

#===========================================
#Task 3: Test images of members 3 and 4
#===========================================
#--- Section 1: Rule ---
#All scans that were available when the test sets were drawn (a fixed list, so scans added later do not change the result)
TEST_SCANS = ORIGINAL_PATIENTS + list(range(31, 81)) + [106, 123, 124, 125, 126, 127, 129, 130]
#Order in which the members choose, because a patient can be used by one member only
TEST_ORDER = (4, 3)
#A test tumor must have at least this many pixels
MIN_TEST_TUMOR_PX = 1000
#It must be at least this many gray levels darker than the liver around it
MIN_CONTRAST = 20
#At most this share of its border may lie outside the liver
MAX_BORDER_OUTSIDE = 0.10
#Most slices kept per patient, with and without a tumor
MAX_TUMOR_SLICES, MAX_FREE_SLICES = 12, 4
#--- Section 2: Measurements ---
#Opens one scan and returns (volume file, mask in the standard view, flips), and the volume is read slice by slice to save memory
def open_scan(scans_dir, pid):
    vol = nib.load(str(scans_dir / f"volume-{pid}.nii"))
    mask = np.rint(np.asarray(nib.load(str(scans_dir / f"segmentation-{pid}.nii")).dataobj)).astype(np.uint8)
    flips = ext.view_flips(mask, vol.affine)
    return vol, mask[flips], flips
#Gray image and label mask of one slice, with the front of the body up and the liver on the left
def scan_slice(vol, mask, flips, z):
    hu = np.asarray(vol.dataobj[:, :, z], dtype = np.float32)[flips]
    return np.ascontiguousarray(util.hu_to_gray(np.rot90(hu))), np.ascontiguousarray(np.rot90(mask[:, :, z]))
#Contrast = median gray level of the liver in a ring around the tumor minus the mean gray level of the tumor
#Border outside = share of the pixels just outside the tumor that are not liver
def tumor_measures(gray, mask):
    tumor = mask == 2
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.5)
    ring = seg.dilate(tumor, seg.disk_se(15)) & ~seg.dilate(tumor, seg.disk_se(3)) & (mask == 1)
    border = seg.dilate(tumor, seg.disk_se(2)) & ~tumor
    contrast = float(np.median(smooth[ring]) - smooth[tumor].mean()) if ring.sum() > 50 else 0.0
    return contrast, float((mask[border] == 0).mean())
#Measures every slice that could be used (a large tumor, or liver without a tumor) of the given patients
#The table is saved after every patient, so a stopped run continues where it ended, and with a complete table the scans are only needed for the chosen images
def measure_scans(scans_dir, pids, path):
    table = pd.read_csv(path) if path.exists() else pd.DataFrame(columns = ["patient", "slice", "liver_px", "tumor_px", "contrast", "border_outside"])
    for pid in [p for p in pids if p not in set(table.patient)]:
        vol, mask, flips = open_scan(scans_dir, pid)
        liver_px, tumor_px = (mask >= 1).sum(axis = (0, 1)), (mask == 2).sum(axis = (0, 1))
        rows = []
        for z in range(mask.shape[2]):
            if tumor_px[z] >= MIN_TEST_TUMOR_PX:
                contrast, outside = tumor_measures(*scan_slice(vol, mask, flips, z))
                rows.append([pid, z, int(liver_px[z]), int(tumor_px[z]), round(contrast, 4), round(outside, 6)])
            elif liver_px[z] >= MIN_LIVER_PX and tumor_px[z] == 0:
                rows.append([pid, z, int(liver_px[z]), 0, np.nan, np.nan])
        table = pd.concat([table, pd.DataFrame(rows, columns = table.columns)], ignore_index = True) if len(table) else pd.DataFrame(rows, columns = table.columns)
        table.to_csv(path, index = False)
        print(f"patient {pid}: {sum(r[3] > 0 for r in rows)} slices with a large tumor")
    return table[table.patient.isin(pids)]
#--- Section 3: Selection ---
#At most k evenly spaced slices of every patient
def limit_per_patient(df, k):
    parts = [g.sort_values("slice").iloc[ext.pick_evenly(np.arange(len(g)), k)] for _, g in df.groupby("patient")]
    return pd.concat(parts)
#Chooses the 10 tumor images and the 5 tumor-free images of one member from the patients that nobody else uses
def choose_tumor_test(table, taken):
    free = table[~table.patient.isin(taken)]
    suitable = free[(free.tumor_px >= MIN_TEST_TUMOR_PX) & (free.contrast >= MIN_CONTRAST) & (free.border_outside <= MAX_BORDER_OUTSIDE)]
    test = spread(limit_per_patient(suitable, MAX_TUMOR_SLICES), N_TEST)
    tumor_free = free[(free.tumor_px == 0) & free.patient.isin(test.patient.unique())]
    return test, spread(limit_per_patient(tumor_free, MAX_FREE_SLICES), N_NEG_TEST)

#=======================
#Task 4: Write the files
#=======================
#Saves one image and its mask and returns the row for assignments.csv
def save_image(out_dir, k, organ, split, has_organ, r, gray, mask):
    pid, z = int(r.patient), int(r.slice)
    name = f"m{k}_p{pid:02d}_s{z:03d}{'' if has_organ else '_neg'}.png"
    folder = f"member{k}/{split}"
    for kind, array in (("images", gray), ("masks", mask)):
        (out_dir / folder / kind).mkdir(parents = True, exist_ok = True)
        Image.fromarray(array).save(out_dir / folder / kind / name)
    return dict(member = k, organ = organ, split = split, has_organ = has_organ, patient = pid, slice = z, liver_px = int(r.liver_px), tumor_px = int(r.tumor_px),
                image = f"{folder}/images/{name}", mask = f"{folder}/masks/{name}")
#Images of the original patients, read from the patient_<N>.npz files in src_dir
def write_member(out_dir, src_dir, k, organ, split, df, has_organ):
    rows = []
    for pid, sub in df.groupby("patient"):
        hu, mask, idx = util.load_patient(src_dir, int(pid))
        for _, r in sub.iterrows():
            j = int(np.where(idx == r.slice)[0][0])
            rows.append(save_image(out_dir, k, organ, split, has_organ, r, util.hu_to_gray(hu[j]), mask[j].astype(np.uint8)))
    return rows
#Test images of members 3 and 4, read from the scans
def write_from_scans(out_dir, scans_dir, k, organ, df, has_organ):
    rows = []
    for pid, sub in df.groupby("patient"):
        scan = open_scan(scans_dir, int(pid))
        for _, r in sub.iterrows():
            rows.append(save_image(out_dir, k, organ, "test", has_organ, r, *scan_slice(*scan, int(r.slice))))
    return rows
#Compares the rebuilt images with the project's images, pixel by pixel
def compare(out_dir, data_dir, table):
    if not (data_dir / "assignments.csv").exists():
        return
    current = pd.read_csv(data_dir / "assignments.csv")
    load = lambda folder, name: np.array(Image.open(folder / name))
    for (k, split), rows in table.groupby(["member", "split"]):
        now = current[(current.member == k) & (current.split == split)]
        same = set(now.image) == set(rows.image) and all(np.array_equal(load(out_dir, f), load(data_dir, f)) for f in [*rows.image, *rows["mask"]])
        print(f"member {k} {split}: {len(rows)} images, {'identical to data/' if same else 'DIFFERENT from data/'}")

def main(data_dir, out_dir, scans_dir):
    if out_dir.resolve() == data_dir.resolve():
        sys.exit("The output folder is the project's data folder. Choose another one with --out, so the project's images are not overwritten.")
    liver_dir, no_liver_dir = data_dir / "liver_slices", data_dir / "no_liver_slices"
    liver_manifest = pd.read_csv(liver_dir / "manifest.csv")
    liver_manifest = liver_manifest[liver_manifest.patient.isin(ORIGINAL_PATIENTS)]
    no_liver_manifest = pd.read_csv(no_liver_dir / "manifest.csv") if (no_liver_dir / "manifest.csv").exists() else None
    out_dir.mkdir(parents = True, exist_ok = True)
    #Step 1: the original split
    seed, assignment = assign(liver_manifest)
    rows, train_patients, all_patients = [], {}, {}
    for k, (organ, group, (train, test)) in assignment.items():
        train_patients[k] = set(train.patient)
        all_patients[k] = set(train.patient) | set(test.patient)
        if k == UNUSED_GROUP:
            continue
        neg_train, neg_test = choose_negatives(k, organ, train, test, liver_manifest, no_liver_manifest)
        src = no_liver_dir if organ == "liver" else liver_dir
        parts = [("train", train, 1, liver_dir), ("train", neg_train, 0, src)]
        #The original test images of members 3 and 4 are replaced in step 2
        if k not in TEST_ORDER:
            parts += [("test", test, 1, liver_dir), ("test", neg_test, 0, src)]
        for split, df, has_organ, folder in parts:
            if df is not None and len(df):
                rows += write_member(out_dir, folder, k, organ, split, df, has_organ)
    #Step 2: the test images of members 3 and 4
    blocked = all_patients[1] | all_patients[2] | train_patients[3] | train_patients[4]
    table = measure_scans(scans_dir, [p for p in TEST_SCANS if p not in blocked], data_dir / "test_candidates.csv")
    for k in TEST_ORDER:
        #A member may use every patient that is not in a training set and not used by another member
        taken = blocked.union(*(all_patients[m] for m in all_patients if m != k))
        test, neg_test = choose_tumor_test(table, taken)
        all_patients[k] = train_patients[k] | set(test.patient)
        rows += write_from_scans(out_dir, scans_dir, k, "tumor", test, 1) + write_from_scans(out_dir, scans_dir, k, "tumor", neg_test, 0)
    table = pd.DataFrame(rows).sort_values(["member", "split", "has_organ", "patient", "slice"], ascending = [True, True, False, True, True])
    table.to_csv(out_dir / "assignments.csv", index = False)
    print(f"seed {seed}")
    print(table.groupby(["member", "organ", "split", "has_organ"]).agg(images = ("image", "count"), patients = ("patient", "nunique")))
    compare(out_dir, data_dir, table)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Build the per-member image sets")
    parser.add_argument("--scans", required = True, help = "folder with volume-N.nii and segmentation-N.nii")
    parser.add_argument("--data", default = str(DEFAULT_DATA_DIR), help = "data folder with liver_slices/ and no_liver_slices/")
    parser.add_argument("--out", default = str(DEFAULT_OUT_DIR), help = "folder for the rebuilt sets (not the data folder)")
    args = parser.parse_args()
    main(Path(args.data), Path(args.out), Path(args.scans))
