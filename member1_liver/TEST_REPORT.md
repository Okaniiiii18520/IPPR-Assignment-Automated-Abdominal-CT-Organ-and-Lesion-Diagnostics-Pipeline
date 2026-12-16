# Test Report – Member 1 (liver), after the 3 Dec lecture changes (no HU)

Run date: 14 Dec 2026 · `python experiments/run_all.py` on the 70 LiTS images in `data/` (8-bit PNG).
Every number comes from the files in `results/`. Working notes for checking the code, **not report
text** – the report must be written by you.

## 1. Data

| | images with liver (tumour / healthy) | images without liver | total |
|---|---|---|---|
| train (cases 0, 1, 5, 6, 7) | 40 (20 / 20) | 10 | 50 |
| test (cases 2, 3, 4) | 10 (7 / 3) | 10 | 20 |

Split by patient. Images converted once from the CT volumes by a percentile auto-contrast; the
pipeline never reads HU.

## 2. Phase 1 – six algorithms on the original image (`phase1_summary.csv`, 40 train images)

Original image CNR 1.016. CNR = |μ_liver − μ_ring| / √(σ²_liver + σ²_ring).

| Category | Algorithm | mean PSNR (dB) | mean CNR | CNR vs original | liver edge kept |
|---|---|---|---|---|---|
| histogram | HE (body mask) | 17.82 | 1.329 | +30.7 % | 235 % |
| histogram | CLAHE (clip 1.0) | 25.88 | 1.061 | +4.4 % | 144 % |
| spatial | median 7×7 | 26.72 | 1.084 | +6.6 % | 73 % |
| spatial | bilateral (d 5, σ 25/25) | 28.32 | 1.049 | +3.2 % | 84 % |
| frequency | **Butterworth LPF (D0 60, n 2)** – selected | 26.75 | **1.089** | +7.2 % | 70 % |
| frequency | homomorphic (D0 80, γL 0.8, γH 1.2) | 23.09 | 0.919 | −9.6 % | 118 % |

Rule: best CNR with PSNR ≥ 20 dB and edge ≥ 70 %. HE has the highest CNR but fails the PSNR rule
(17.8 dB). Phase 2 agrees: region growing fed with BLPF gives the best train Dice (0.932; median 0.931,
bilateral 0.918, original 0.654, HE 0.823, CLAHE 0.677, homomorphic 0.614 – `phase2_input_ablation.csv`).

## 3. Phase 2 – liver segmentation (`phase2_summary.csv`, with morphology)

| Strategy | train Dice / IoU (40) | test Dice / IoU (10) | ≥ 75 % |
|---|---|---|---|
| A Multi-Otsu (thresholding) | 0.801 / 0.711 | 0.804 / 0.682 | PASS |
| **B seeded region growing (region-based) – final** | **0.932 ± 0.053 / 0.878** | **0.846 / 0.767** | **PASS** |
| B without morphology | 0.892 / 0.811 | 0.814 / 0.728 | PASS |

B chosen on train Dice; opening radius 5 from the train sweep (all 40 train images ≥ 0.75, worst
0.772). 8 of 10 test images ≥ 0.75. The two failures (images 58, 59, case 4) contain very large
tumours (36–41 % of the liver) that region growing leaves out.

## 4. Phase 3 – features, importance, classification

* `member1_features.xlsx`: 70 rows × F1–F20 + Liver + Tumour; sheets feature_key, feature_importance, features_by_importance,
  test_predictions, metrics.
* Feature importance (`feature_importance.csv`, train only; separation = 2·|AUC − 0.5|): top 5 are
  F1 organ area fraction, F2 area, F3 perimeter, F9 mean grey level, F8 centroid y. For tumour alone
  the best are F19 lesion area fraction, F6 eccentricity, F5 solidity.
* Group table: `member1_group_rows.csv` holds the 40 training records; `group/build_group_table.py`
  merges every member's file into `group/group_features.xlsx` (needs the group to agree the columns –
  proposal in `group/FEATURES.md`).

| Label | chosen (CV balanced accuracy) | test accuracy | sensitivity | specificity |
|---|---|---|---|---|
| Liver (20 test images) | SVM (0.975) | 0.95 | 0.90 | 1.00 |
| Tumour (10 test images with liver) | SVM (0.800) | 0.30 | 0.00 | 1.00 |

Tumour detection does not generalise to the test patients: the features barely separate tumour from
healthy slices (best separation 0.37), the large tumours fall outside the liver mask and the small
ones are only 8–10 grey levels darker than the liver. It is the extra yes/no column, but say so in the
critical analysis.

## 5. Test-image review (`test_review.csv`, app page *Test images*)

Images 51, 52, 55, 56, 57 good (Dice 0.93–0.97); 53 good segmentation (0.93) but the liver classifier
said "no liver"; 54 acceptable (0.80, leak, precision 0.66); 60 acceptable (0.88, edge tumour left out);
58 (0.72) and 59 (0.37) poor (large tumours). All 10 no-liver images correctly rejected.
Liver presence correct 19/20.

## 6. Lecture checklist (26 Nov + 3 Dec)

| Requirement | Status |
|---|---|
| no HU in segmentation / enhancement (whole project) | 8-bit PNG input only; thresholds from the image |
| ≥ 40 train + 10 test images, members use different images | 40 + 10 (+ 20 without liver), cases 0–7 |
| 6 enhancement algorithms, average PSNR / CNR table, best → Phase 2 | yes |
| 2 segmentation algorithms (2 categories), average Dice / IoU, ≥ 75 % | test 0.846 PASS |
| segmentation shown visually with lines and overlays, accuracy calculated | red (prediction) / green (truth) outlines, accuracy map, Dice/IoU everywhere; liver, tumour and all-organs views |
| ≥ 10 features, ranked by importance | 20 features, `feature_importance.csv` + chart |
| group feature table, 40 records per member (≥ 160) | builder ready; 40/160 until teammates add theirs |
| classification (lecturer's notebook to come) | SVM / k-NN in place; the group table can go straight into the notebook |
| one group UI, choose a member by name, their test images, see output | `app/streamlit_app.py` |

## 7. Checks run

`pytest -q` 21 passed · Streamlit AppTest: all 8 pages open without errors, organ switch (liver / tumour / all organs) works, member-card button and
◀ ▶ work · browser screenshots of Home, Test images, Image viewer checked · app Dice (0.846) equals
`phase2_summary.csv`.
