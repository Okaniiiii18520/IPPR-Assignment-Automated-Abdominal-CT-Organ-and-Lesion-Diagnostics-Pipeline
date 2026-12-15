# Abdominal CT Liver Pipeline – CT036-3-3-IPPR (Member 1: Shaad, organ: liver)

Classical image processing + pattern recognition on **LiTS** CT slices, following the lecturer's
notes of 26 Nov and 3 Dec 2026. **No Hounsfield units (HU) anywhere** (3 Dec: "HU is cheating"):
the program only ever sees ordinary 8-bit greyscale PNG images, and every threshold is found from
the image itself.

| Phase (lecture weight) | What happens | Validation |
|---|---|---|
| 1 Enhancement (20 %) | **6 algorithms**, each on the original image: HE, CLAHE (histogram) · median, bilateral (spatial) · Butterworth low-pass, homomorphic (frequency) | average **PSNR** + **CNR** table → best goes to Phase 2 |
| 2 Segmentation (70 %) | on the Phase 1 output: **A Multi-Otsu** (thresholding) vs **B seeded region growing** (region-based), both + custom-SE morphology | average **Dice** + **IoU**, target ≥ 75 %, green (truth) / red (prediction) transparent outlines, as brief 7.2 asks |
| 3 Features + classification (10 %) | **20 features per image**, **ranked by importance** → Excel table → SVM / k-NN; **group table** (40 records per member, ≥ 160) | CV on train patients, one test evaluation |
| Prototype | **one group app**: choose a member by name → their test images → mask, outline, accuracy, why good/bad | live Dice / IoU |

Python only (NumPy, SciPy, OpenCV, scikit-image, scikit-learn, nibabel, pandas, openpyxl,
matplotlib, Streamlit). No deep learning, no pre-trained models, no background engine.

## Data (70 images, patient-level split)

`data/` = 70 LiTS slices from cases 0–7, made by `scripts/export_lits.py`:

| | with liver (tumour / healthy) | without liver (extra) | total |
|---|---|---|---|
| train – cases 0, 1, 5, 6, 7 | 40 (20 / 20) | 10 | 50 |
| test – cases 2, 3, 4 | 10 (7 / 3) | 10 | 20 |

Each image: `<id>.png` (8-bit original), `<id>_liver.png` / `<id>_tumour.png` (ground truth),
and a row in `manifest.csv`. The CT volumes are converted to PNG **once**, with a generic
"auto-contrast" (1st–99th percentile of the patient's pixels → 0–255, `src/imaging.to_uint8`);
no tissue value ranges are used. Group mates must use **other LiTS cases (8+)**.

## Folder layout

```
Implementation/
  configs/member1.yaml        every parameter (+ the tuning grids)
  src/
    imaging.py                one-off PNG conversion, body mask, bright-structure mask (no HU)
    enhance.py                the 6 Phase 1 algorithms (ALGORITHMS registry, apply_algorithm)
    morphology.py             hand-built disk SE, erode/dilate/open/close, hole filling, CCs
    region_growing.py         seeded region growing
    segment_liver.py          Strategy A (Multi-Otsu) and B (region growing) + morphology
    segment_tumour.py         dark lesion candidates inside the liver (Phase 3 features)
    features.py               the 20 image features (shape, grey level, GLCM, lesion)
    classify.py               SVM (RBF) / k-NN with GroupKFold grid search
    metrics.py                PSNR, CNR, Dice, IoU, confusion-matrix metrics
    pipeline.py               one image end to end (used by scripts, app and plugin)
    review.py                 "why is this test result good / bad"
    viz.py                    transparent outlines, accuracy map, member colours
  experiments/                run_phase1.py, run_phase2.py, run_phase3.py, test_review.py, run_all.py
  group/                      members.yaml, registry.py, member1/plugin.py, _template/,
                              FEATURES.md (proposed shared features), build_group_table.py
  app/streamlit_app.py        the group prototype      .streamlit/config.toml  its look
  scripts/                    export_lits.py, predict.py, make_synthetic.py
  tests/test_core.py          21 pytest checks
  data/ results/ models/      images, outputs, trained models
```

## Setup and run (Windows, PowerShell, from the Implementation folder)

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q                                       # 21 passed
python experiments/run_all.py                   # Phase 1 -> 2 -> 3 -> test review (~4 min)
streamlit run app/streamlit_app.py              # group prototype (opens in the browser)
python scripts/predict.py data/case002_s450.png --out predictions   # any new 8-bit image
```

| Script | Main outputs in `results/` |
|---|---|
| `run_phase1.py` | `phase1_summary.csv` (**PSNR/CNR table**), `phase1_tuning.csv`, `phase1_noise.csv`, `fig/phase1_summary.png`, `fig/phase1/*` |
| `run_phase2.py` | `phase2_summary.csv` (**Dice/IoU table**, PASS/FAIL vs 75 %), `phase2_input_ablation.csv`, sweeps, `fig/phase2/<test image>.png`, `masks/` |
| `run_phase3.py` | `member1_features.xlsx` (**Excel table** + feature key + importance + predictions), `feature_importance.csv`, `fig/phase3_feature_importance.png`, `member1_group_rows.csv` (40 training records for the group table) |
| `glcm_angles.py` | `glcm_per_angle.csv` (GLCM at 0/45/90/135° for healthy vs tumour livers) |
| `test_review.py` | `test_review.csv` (verdict + reason per test image), `fig/test_montage.png` |
| `group/build_group_table.py` | `group/group_features.xlsx` – every member's 40 records in one table |

## The app

Sidebar = navigation in three sections plus the **Member** box (every page follows it):

* **Start** – *Home*: one card per member (choose by name), headline numbers. *How to use*: short guide.
* **Results** – *Test images*: gallery of the test images (outline, Dice, verdict good / acceptable / poor), click **Open**.
  *Image viewer*: original → mask → outline → accuracy map, Dice / IoU / precision / recall, the
  reason for the verdict, processing steps and features; ◀ ▶ to step through, or upload an image.
  *Compare members*: several members' results on one original image.
* **How it works** – *Phase 1 / 2 / 3*: the tables, figures, all algorithms on one image,
  feature importance, the Excel table and the group table.

Colours: green = ground truth, red = prediction (brief 7.2; a sidebar setting switches to blue); accuracy map
yellow = correct overlap, green = missed, red = extra. The viewer shows the liver, the tumour (lesion candidates)
or all organs together. Group mates add themselves with `group/README.md`.

## Selection rules (decided on TRAIN images only)

* Phase 1: highest mean liver CNR among algorithms with mean PSNR ≥ 20 dB and liver-edge strength
  ≥ 70 % of the original (the same rule picks each algorithm's parameters from its grid).
* Phase 2: highest mean train Dice (with morphology); opening radius and k from the train sweeps.
* Phase 3: per label, SVM vs k-NN by 5-fold GroupKFold balanced accuracy.
