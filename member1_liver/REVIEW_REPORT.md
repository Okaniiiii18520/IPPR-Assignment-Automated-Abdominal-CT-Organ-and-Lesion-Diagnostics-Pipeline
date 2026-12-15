> **Note (11 Dec 2026):** this review predates both lecture updates (26 Nov; 3 Dec - no HU). The pipeline has since been restructured (six Phase 1 algorithms on the original image, liver-only Phase 2 with a 75 % target, image-level Excel feature table, group prototype). See `TEST_REPORT.md` and `README.md` for the current state.

# Project Review – Liver CT CAD Pipeline vs. CT036-3-3-IPPR Assignment Brief

Review date: 17 Nov 2026 · Scope: the `Implementation/` code (Member 1, LiTS liver + tumour).
Documentation, slides and video are out of scope; they come later.

## 1. How the review was done

1. Every requirement was extracted from the brief: Sections 3–7 and 9, plus the general guidelines in Section 5.
2. Each requirement was traced to the code and to the outputs it produces.
3. Every path was run, not just read:
   - 16 unit and integration tests
   - the full `run_all.py` on a synthetic phantom dataset (8 patients, 56 slices), run twice to check reproducibility
   - the LiTS export on fake NIfTI volumes
   - `predict.py`
   - the Streamlit app, through Streamlit's test harness
4. Every error found was fixed and re-tested.

**Important:** the real LiTS data hasn't been downloaded yet. All numbers so far come from synthetic phantoms. They prove the code works, but they say nothing about real performance and must never be reported.

## 2. Requirement matrix

Status key: **Met**, **Partial**, **Not met**. "Before" is the first version; "Now" is after this review.

| # | Requirement (brief section) | Before | Now | Where it is met |
|---|---|---|---|---|
| G1 | One dataset (LiTS), 2D axial slices (§4) | Met | Met | `scripts/export_lits.py` |
| G2 | Each member uses different patients (§5) | Partial | Met | `export_lits.py --cases` |
| G3 | ≥ 10 test images per organ (§5) | Partial | Met | export prints OK/FAIL; warns if < 5 train patients for 5-fold CV |
| G4 | No DL, pre-trained models, Haar, TensorFlow or template matching (§5) | Met | Met | only classical OpenCV/scikit-image/scikit-learn |
| G5 | Python as the development language (§9) | Met | Met | `requirements.txt`, README |
| P1.1 | Clip HU and normalise to 8-bit 0–255 (§6 Ph1-1) | Met | Met | `windowing.window`; two windows compared |
| P1.2a | Different algorithms for different organs (§6 Ph1-2) | **Not met** | Met | `phase1.chosen.liver` / `.tumour`; the Phase 1 recommender forces different filter families |
| P1.2b | Edge-preserving (Bilateral) vs Median, *against CT streaking noise* (§6 Ph1-2) | Partial | Met | PSNR now measured under Gaussian noise **and** synthetic streak artefacts (`add_streak_noise`) |
| P1.2c | CLAHE vs HE on the windowed band, compared (§6 Ph1-2) | Met | Met | `phase1_contrast.csv` per organ, histogram figures |
| P1.3 | 2D-DFT + log-magnitude spectrum; BLPF or homomorphic (§6 Ph1-3) | Met | Met | `enhance.log_spectrum/blpf`; ideal-LPF ringing figure |
| P1.4 | PSNR and CNR validation (§6 Ph1-4) | Partial | Met | added `phase1_chain.csv`: CNR + PSNR at every stage of the final chain |
| P2.1 | Custom SEs for erosion, dilation, opening, closing (§6 Ph2-1) | Partial | Met | hand-built `disk_se`; step-by-step figure `phase2_morphology_*.png`; radius sweep |
| P2.2a | Strategy A: Multi-Otsu (§6 Ph2-2) | Met | Met | `segment_liver`, `segment_tumour` |
| P2.2b | Strategy B: seeded region growing *initialised via spatial centroids* (§6 Ph2-2) | Partial | Met | atlas seed = train-set mean liver centroid, so it no longer depends on A; A-seeded variant kept as an ablation (`B_cand`) |
| P2.3 | Dice and Jaccard/IoU against GT (§6 Ph2-3) | Met | Met | `phase2_liver.csv`, `phase2_tumour.csv` |
| P3.1a | Shape descriptors (§6 Ph3-1) | Met | Met | `features.shape_features` (8 descriptors) |
| P3.1b | GLCM energy/contrast/homogeneity/correlation/entropy at 0/45/90/135° (§6 Ph3-1) | Partial | Met | per-angle table `glcm_per_angle.csv`; texture now measured on the unfiltered windowed slice |
| P3.1c | First-order HU mean/variance/skewness/kurtosis (§6 Ph3-1) | Met | Met | computed on raw HU |
| P3.2 | Normalised feature vector, classical classifier, 70/30 + 5-fold CV (§6 Ph3-2) | Met | Met | Scaler + SVM Pipeline, patient-level split, GroupKFold(5); ROI split ratio now reported |
| P3.3 | Confusion matrix, accuracy, sensitivity, specificity, F1 (§6 Ph3-3) | Met | Met | `phase3_metrics.json`, confusion figures, candidate-only and slice-level metrics |
| D1 | Commented, modular, reproducible code from raw slice to final class (§7.1) | Partial | Met | `scripts/predict.py`; identical reruns verified |
| D2 | All test files provided (§7.1) | Met | Met | `data/` export (HU `.npy` + GT `.png` + preview) |
| D3.1 | Prototype: load an image or a group of images (§7.2) | Met | Met | sidebar: manifest selection or multi-upload |
| D3.2 | Show the segmented mask for each organ (§7.2) | Met | Met | Segmentation tab |
| D3.3 | Red predicted / green GT overlays, per organ and all together (§7.2) | Met | Met | Segmentation tab, `viz.overlay/overlay_all` |
| D3.4 | Show Dice, accuracy, F1, recall (§7.2) | Partial | Met | classification metrics now computed **on the loaded images** too, not only from saved results |
| D4 | Testing on many images, critical analysis of failed images (§7) | Not supported | Met (tooling) | `experiments/failure_analysis.py` → `failures.csv` + figures with likely causes |
| D5 | Report material: formulas, raw vs enhanced visuals, overlays, GLCM tables (§7.3) | Partial | Mostly met | figures + tables generated; block diagram and written report are still to do |
| D6 | Report, slides, video, contribution matrix (§7.3–7.4, §11) | Not met | Not met | out of scope for now (documentation phase) |

## 3. Errors and limitations found, and how each was fixed

| # | Problem in the first version | Effect | Fix |
|---|---|---|---|
| E1 | Liver and tumour used **one** enhancement chain | Broke the brief's "different algorithms for different organs" rule | One chain per organ (liver: Bilateral → CLAHE; tumour: Median k=3 → CLAHE by default). `run_phase1` recommends a different filter family for each organ |
| E2 | Filters were only tested against Gaussian noise | The brief asks specifically about **streak** artefacts | Added a synthetic radial-streak model centred on the densest structure; PSNR is reported for it |
| E3 | Strategy B took its seed **and** σ from Strategy A's candidate | A and B weren't independent: if A failed, B failed too, so the comparison was biased | Atlas seed (train-set mean liver centroid, moved to the nearest pixel at liver intensity); σ calibrated from train ground truth |
| E4 | When region growing hit the leak guard, the result was a **truncated, irregular** region | Bad masks whenever the liver touched the stomach or wall (leak guard fired in 102 synthetic runs) | Growth is restricted to an *opened* liver-intensity band, so thin bridges are cut before growing; adaptive k retries with a stricter predicate. Leak-guard firings dropped to 28 |
| E5 | Bone was detected as "enhanced pixel = 255" | After CLAHE, bright liver pixels can also reach 255, while some bone falls below it | Bone mask now comes from HU (≥ 300 HU, configurable); the integration test checks the liver never includes bone |
| E6 | Tumour Strategy B seeded from A's blobs | B could only find lesions A had already found, so the A-vs-B comparison wasn't independent | Seeds now come from grey-level regional minima (grey-scale erosion, Ch 8). Testing the new version exposed a second bug: one seed on noise leaked into healthy liver, merged with a real lesion, and the contrast filter deleted both. Each grown region is now validated before merging. Synthetic test slices, GT liver ROI: B Dice 0.98 with 0 false-positive components (A: 0.98 with 33) |
| E7 | GLCM was computed on the bilateral + CLAHE image | Smoothing removes texture and CLAHE changes statistics tile by tile, which distorts texture features | GLCM is now computed on the windowed, unfiltered slice |
| E8 | `SVC(probability=True)` | Deprecated in scikit-learn 1.9, to be removed in 1.11; the code would break on newer installs | Uses `decision_function` (SVM margin) and `predict` |
| E9 | `boxplot(labels=...)` | Crashed on new matplotlib (fixed during the first build) | Tick labels are set separately |
| E10 | The app only showed classification metrics from the last offline run | Didn't reflect the images actually loaded | Live ROI-level and slice-level metrics for the loaded batch |
| E11 | Calibration could silently go stale after Phase 1 settings changed | Wrong liver intensity reference → poor segmentation, with no warning | A fingerprint of the Phase 1 settings is stored in the calibration; the app warns on a mismatch |
| E12 | Export took every volume in the folder; the ≥ 10-image rule was only printed | Risk of members overlapping on patients or falling short of the minimum | `--cases` option; explicit OK/FAIL lines; train-patient warning |

## 4. Parts that were missing and are now added

- `scripts/predict.py`: runs the end-to-end pipeline on any new slice (`.npy`, NIfTI + slice index, or `.png`). It writes the masks, the overlay and `predictions.csv`.
- `experiments/failure_analysis.py`: finds the worst test slices per organ and saves a red/green figure for each, with a rule-based likely cause (leak, lost lobe, small / low-contrast / hyperdense tumour, false positive). It also runs as part of `run_all.py`.
- `phase1_chain.csv` and `fig/phase1/*_chain.png`: raw → windowed → filtered → enhanced, per organ.
- `fig/phase2_morphology_*.png`: erosion, dilation, opening, largest component, closing and hole filling, with Dice.
- `glcm_per_angle.csv`: each GLCM property at 0°, 45°, 90° and 135° for each class.
- Candidate-only test metrics: the subset the deployed app actually classifies.
- Four new tests: streak noise, minima seeds, GLCM per angle, and an end-to-end phantom test of both strategies, including bone exclusion.

## 5. Improvements to existing parts

- Calibration now stores liver intensity, liver SD, liver centroid and the Phase 1 fingerprint, all from **train** patients only.
- Phase 1 and Phase 2 print a ready-to-paste YAML snippet of their recommendations.
- Phase 2 warns when the tumour detection rate on train is below 70%, because missed tumours can't be recovered by the classifier.
- Phase 3 reports the actual ROI train/test ratio and warns if fewer than 5 train patients force fewer CV folds.
- The Enhancement tab of the app shows both organ chains and the CNR at each stage.

## 6. Remaining limitations (to handle with real data, or to discuss in the report)

1. **No real-data results yet.** Every default parameter is a starting point. Tune on the 5 LiTS train patients, then test once.
2. **Orientation:** the default `--rot90 1` is the usual LiTS convention but hasn't been checked on real files. Check `_orientation_check.png`.
3. **Hyperdense tumours** (brighter than liver) aren't targeted. `failure_analysis` flags them, and they belong in the critical analysis.
4. **2D only:** no information from neighbouring slices. Top-of-liver slices (next to the heart) and split lobes are expected failure cases; 3D context is natural future work.
5. **The spatial prior** assumes the standard supine orientation with the liver on the image left.
6. **Healthy ROIs** are partly SLIC superpixels, which come from a different generator than the tumour candidates. That could bias the shape features, which is why candidate-only metrics are reported alongside.
7. **BLPF** smooths noise but doesn't correct uneven brightness (a homomorphic filter would). Homomorphic filtering is allocated to other members; note this when justifying BLPF.
8. **Still pending:** a block diagram for the report, the report itself, slides and video, and the lecturer's confirmation of the algorithm allocation.

## 7. Files changed in this review

- **New:** `scripts/predict.py`, `experiments/failure_analysis.py`, `REVIEW_REPORT.md`
- **Rewritten:** `experiments/run_phase1.py`, `experiments/run_phase2.py`, `src/segment_tumour.py`
- **Updated:** `configs/member1.yaml`, `src/enhance.py`, `src/segment_liver.py`, `src/features.py`, `src/pipeline.py`, `src/classify.py`, `src/config.py`, `experiments/run_phase3.py`, `experiments/run_all.py`, `experiments/_common.py`, `scripts/export_lits.py`, `app/streamlit_app.py`, `tests/test_core.py`, `README.md`

## 8. Verification after the fixes

| Check | Result |
|---|---|
| `pytest` | 16 / 16 pass |
| `run_all.py` on synthetic data | completes in ~50 s, all phases plus failure analysis |
| Reproducibility | two full runs give identical CSV/JSON outputs (only `runtime_s` differs) |
| Export on fake NIfTI | correct orientation, OK/FAIL checks, `--cases` filter works |
| `predict.py` | works on `.npy` and NIfTI input |
| Streamlit app | no exceptions; liver Dice matches `phase2_liver.csv`; switching strategies recomputes |
