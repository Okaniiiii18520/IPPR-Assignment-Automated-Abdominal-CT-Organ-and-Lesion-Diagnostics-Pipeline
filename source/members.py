from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

#===========================================================================
#Per-member image loader (used by every member's pipeline and the prototype)
#===========================================================================
#Reads data/assignments.csv, the list of every member's images (build_member_sets.py shows how it was made)
#Images are 8-bit grayscale PNGs (liver window) and masks use 0 = background, 1 = liver, 2 = tumor
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
#Table of one member's images (columns: split, has_organ, patient, slice, image, mask, ...)
#only_organ = True keeps just the images that show the organ (used by the segmentation and enhancement tables), while the classifier uses all images
#Old assignments files without has_organ count as "organ present"
def member_table(member, split = None, only_organ = False):
    t = pd.read_csv(DATA_DIR / "assignments.csv")
    t = t[t.member == member]
    if only_organ and "has_organ" in t.columns:
        t = t[t.has_organ == 1]
    return t if split is None else t[t.split == split]
#Load a mask file as an array. 'organ' = "liver" (labels 1+2 -> 1) or "tumor" (label 2 -> 1)
def binary_mask(mask, organ):
    return (mask >= 1) if organ == "liver" else (mask == 2)
#Load one image and its multi-label mask from the paths stored in the table
def load_image(rel_path):
    return np.array(Image.open(DATA_DIR / rel_path))
#Yield (name, gray, mask) for every image of a member (optionally one split only, optionally only images with the organ)
def iter_member(member, split = None, only_organ = False):
    for _, r in member_table(member, split, only_organ).iterrows():
        yield Path(r.image).name, load_image(r.image), load_image(r["mask"])