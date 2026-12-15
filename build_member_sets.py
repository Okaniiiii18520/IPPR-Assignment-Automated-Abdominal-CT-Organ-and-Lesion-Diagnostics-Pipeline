import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent / "source"))
import utilities as util
#Build the four per-member image sets (run once, after extract.py)
#Members 1 and 2 do liver segmentation and members 3 and 4 do tumor segmentation. Patients are split into 4 disjoint groups, so no image (and no patient) is shared between members
#Each member gets N_TRAIN + N_TEST = 50 images WITH the organ (the test images come from patients not used for that member's training images) plus images WITHOUT the organ:
#Members 1-2 (liver): slices with no liver at all (data/no_liver_slices, made by extract.py --kind no_liver)
#Members 3-4 (tumor): tumor-free liver slices (data/liver_slices)
#Organ present file format: data/member<k>/{train,test}/{images,masks}/m<k>_p<patient>_s<slice>.png
#Organ absent file format: data/member<k>/{train,test}/{images,masks}/m<k>_p<patient>_s<slice>_neg.png
#data/assignments.csv (one row per image, has_organ = 1 / 0)
#images = liver-window grayscale (0-255, 8-bit), masks = 0 background, 1 liver, 2 tumor

#=======================
#Task 1: Selection rules
#=======================
DEFAULT_DATA_DIR = Path(__file__).parent / "data"
N_TRAIN, N_TEST = 40, 10             #images with the organ
N_NEG_TRAIN, N_NEG_TEST = 10, 5      #images without the organ
MIN_TEST_PATIENTS = 3                #test images must come from at least this many patients (a single patient is not a varied test set)
MIN_LIVER_PX = 3000                  #a liver slice must show a reasonable amount of liver
MIN_TUMOR_PX = 200                   #a tumor slice must contain at least this many tumor pixels (selection rule, same as extract.py)
#member -> (organ, number of patients). 6 + 6 + 9 + 9 = 30 patients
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
#Chooses 10 test images from held-out patients and 40 train images from the rest. Returns None if this patient group cannot supply 40 + 10 images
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
#Try random patient groupings (fixed seeds) until all four members get their 50 images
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
#Picks the no-organ images of one member from the same patients as its train / test organ images. Returns (train, test) tables, and a table is empty (with a warning) if its patients have no suitable slices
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

#=======================
#Task 3: Write the files
#=======================
#Writes PNG images / masks of one member's split and returns the rows for assignments.csv. src_dir = folder with the patient_<N>.npz files these slices come from, has_organ = 1 / 0
def write_member(data_dir, src_dir, k, organ, split, df, has_organ):
    rows = []
    for pid, sub in df.groupby("patient"):
        hu, mask, idx = util.load_patient(src_dir, int(pid))
        for _, r in sub.iterrows():
            j = int(np.where(idx == r.slice)[0][0])
            name = f"m{k}_p{int(pid):02d}_s{int(r.slice):03d}{'' if has_organ else '_neg'}.png"
            folder = data_dir / f"member{k}" / split
            (folder / "images").mkdir(parents = True, exist_ok = True)
            (folder / "masks").mkdir(parents = True, exist_ok = True)
            Image.fromarray(util.hu_to_gray(hu[j])).save(folder / "images" / name)
            Image.fromarray(mask[j].astype(np.uint8)).save(folder / "masks" / name)
            rows.append(dict(member = k, organ = organ, split = split, has_organ = has_organ, patient = int(pid), slice = int(r.slice),
                             liver_px = int(r.liver_px), tumor_px = int(r.tumor_px),
                             image = f"member{k}/{split}/images/{name}", mask = f"member{k}/{split}/masks/{name}"))
    return rows

def main(data_dir):
    liver_dir, no_liver_dir = data_dir / "liver_slices", data_dir / "no_liver_slices"
    liver_manifest = pd.read_csv(liver_dir / "manifest.csv")
    no_liver_manifest = pd.read_csv(no_liver_dir / "manifest.csv") if (no_liver_dir / "manifest.csv").exists() else None
    seed, assignment = assign(liver_manifest)
    rows = []
    for k, (organ, group, (train, test)) in assignment.items():
        rows += write_member(data_dir, liver_dir, k, organ, "train", train, 1)
        rows += write_member(data_dir, liver_dir, k, organ, "test", test, 1)
        neg_train, neg_test = choose_negatives(k, organ, train, test, liver_manifest, no_liver_manifest)
        src = no_liver_dir if organ == "liver" else liver_dir
        for split, neg in (("train", neg_train), ("test", neg_test)):
            if neg is not None and len(neg):
                rows += write_member(data_dir, src, k, organ, split, neg, 0)
    table = pd.DataFrame(rows).sort_values(["member", "split", "has_organ", "patient", "slice"], ascending = [True, True, False, True, True])
    table.to_csv(data_dir / "assignments.csv", index = False)
    print(f"seed {seed}")
    print(table.groupby(["member", "organ", "split", "has_organ"]).agg(images = ("image", "count"), patients = ("patient", "nunique")))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Build the per-member image sets")
    parser.add_argument("--data", default = str(DEFAULT_DATA_DIR), help = "data folder with liver_slices/ and no_liver_slices/")
    main(Path(parser.parse_args().data))