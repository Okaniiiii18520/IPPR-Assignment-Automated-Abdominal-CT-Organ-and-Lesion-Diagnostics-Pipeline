# Automated Abdominal CT Organ & Lesion Diagnostics Pipeline

Group assignment for CT036-3-3-IPPR. The project finds the liver and liver tumors in CT slices with classical image processing and pattern recognition only (no deep learning and no pre-trained models).

Every member runs the same three phases on their own 65 images, with their own combination of algorithms:

1. **Enhancement:** six algorithms per member, scored with PSNR and CNR
2. **Segmentation:** two algorithms per member, scored with Dice and IoU (target: pooled Dice 0.75)
3. **Classification:** 15 features per image and ten classical classifiers that answer "is the organ present?"

| Member | Target | Segmentation algorithms |
|---|---|---|
| 1 | Liver | Multi-Otsu, marker-controlled watershed |
| 2 | Liver | Adaptive threshold, seeded region growing |
| 3 | Tumor | Local-background threshold, Chan-Vese |
| 4 | Tumor | Canny edges, superpixels (SLIC) |

Member 1 also has a standalone pipeline in `member1_liver/` with its own README.

## Setup

Python 3.11 or newer is recommended.

```
pip install numpy scipy pandas pillow opencv-python scikit-image scikit-learn matplotlib openpyxl nibabel pyyaml joblib notebook
```

`tkinter` is needed for the prototype. It is included in the standard Python installer for Windows.

## How to run

**Prototype**

```
python app.py
```

1. Pick a member, an image and an algorithm. A member image is segmented as soon as it is selected.
2. Tick "Show ground truth" to see the doctor's outline in green.
3. To use another image, click "Open image file" and then "Segment". The algorithms expect 512 x 512 slices with the liver window (level 50, width 350). Dice and IoU are shown when a mask with the same file name is in a `masks` folder next to the image. `test_images/` has 10 example slices with masks for each member (`m1` to `m4`).

**Notebooks**

Open the notebooks in `notebooks/`, set `MEMBER` (1 to 4) at the top and run all cells. Tables and charts are saved to `figures/`.

| Notebook | Content |
|---|---|
| `01_phase1_enhancement.ipynb` | Six enhancement algorithms, PSNR and CNR |
| `02_phase2_segmentation.ipynb` | Two segmentation algorithms, Dice and IoU |
| `03_phase3_classification.ipynb` | Features and classifiers. `WHICH` (0 or 1) picks the segmentation algorithm, and both runs save to the same file names |

## Project structure

```
app.py                  Prototype (Tkinter)
extract.py              CT volumes (.nii) -> windowed slices
build_member_sets.py    Builds the four image sets and compares them with data/
data/
  member1/ ... member4/ Images and masks (train: 40 + 10, test: 10 + 5)
  assignments.csv       One row per image: member, split, patient, slice
  test_candidates.csv   Measurements used to choose the test images of members 3 and 4
figures/                Tables and charts saved by the notebooks
member1_liver/          Member 1's standalone pipeline
notebooks/              One notebook per phase
source/
  enhancement.py        Phase 1: filters, PSNR, CNR
  segmentation.py       Phase 2: morphology and the segmentation algorithms
  features.py           Phase 3: the 15 features
  classifiers.py        Phase 3: ten classifiers, tuning and cross-validation
  classification.py     Phase 3: feature table and experiment per member
  pipeline.py           Runs the phases for one member
  metrics.py            Dice, IoU and classification metrics
  members.py            Reads the image sets
  member1_adapter.py    Connects member 1's own pipeline to the prototype
  utilities.py          Loading and windowing helpers
test_images/            Example slices with masks (m1 to m4, 10 each), to open by hand in the prototype
```

## Data

The slices come from the LiTS (Liver Tumor Segmentation) dataset. The original CT volumes are not included because of their size. They are not needed for the prototype or the notebooks.

- Images are 8-bit grayscale PNGs. Masks use 0 = background, 1 = liver, 2 = tumor.
- The split is by patient: no patient is in both training and test, and no patient is shared between members 1 to 4.
- The test images of members 3 and 4 were replaced during the project. They now show large, clearly visible tumors inside the liver, chosen by a fixed rule and not by score: at least 1,000 tumor pixels, at least 20 gray levels darker than the liver around it, and at most 10% of the border outside the liver. The training images use a minimum of 200 tumor pixels.

To check how the image sets were made (needs the LiTS volumes, named `volume-N.nii` and `segmentation-N.nii`):

```
python extract.py <folder with the volumes> data
python build_member_sets.py --scans <folder with the volumes>
```

The second command writes a copy to `data_rebuilt/` and reports whether it is identical to `data/`. It never overwrites the images in `data/`.

## Results

Pooled Dice (all pixels of a split counted together):

| Member | Algorithm | Training (40 images) | Test (10 images) |
|---|---|---|---|
| 1 (liver) | Multi-Otsu | 0.940 | 0.941 |
| 1 (liver) | Watershed | 0.903 | 0.900 |
| 2 (liver) | Adaptive threshold | 0.737 | 0.807 |
| 2 (liver) | Seeded region growing | 0.881 | 0.940 |
| 3 (tumor) | Local-background threshold | 0.369 | 0.768 |
| 3 (tumor) | Chan-Vese | 0.453 | 0.587 |
| 4 (tumor) | Canny edges | 0.591 | 0.743 |
| 4 (tumor) | Superpixels | 0.392 | 0.765 |

The tumor test scores describe large, clearly visible tumors and not all tumors. On the original test sets, which also had small tumors, the pooled Dice was 0.639 and 0.369 for member 3 and 0.422 and 0.426 for member 4 (same algorithm order).