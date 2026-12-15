# Proposed group feature set (to agree with the group)

The lecturer (3 Dec) wants ONE feature table for the whole group: everyone uses the
same feature columns, each member adds their 40 training records (>= 160 rows), then
the table is classified. These 20 features work for any organ - they only need the
member's 8-bit original image and their Phase 2 organ mask (no HU).

The code is in `src/features.py` (`image_features(img, body, organ_mask, lesion_masks, spacing, cfg)`),
so teammates can call it directly with their own mask.

| Column | Feature | How |
|---|---|---|
| F1 | organ_area_frac | organ area / body area |
| F2 | organ_area_cm2 | area x pixel spacing^2 |
| F3 | organ_perimeter_cm | outline length |
| F4 | compactness | P^2 / (4 pi A) |
| F5 | solidity | area / convex-hull area |
| F6 | eccentricity | of the fitted ellipse |
| F7 | centroid_x | centroid x / body width |
| F8 | centroid_y | centroid y / body height |
| F9 | grey_mean | mean grey level inside the organ |
| F10 | grey_sd | SD of grey levels |
| F11 | grey_skew | skewness of grey levels |
| F12-F16 | glcm_contrast, homogeneity, energy, correlation, entropy | GLCM at 0/45/90/135 deg, d = 1, 2, 32 levels, inside the mask |
| F17 | dark_frac | fraction of organ pixels darker than median - 2.5 robust SD |
| F18 | n_lesion_cand | number of dark lesion candidates inside the organ |
| F19 | lesion_area_frac | lesion-candidate area / organ area |
| F20 | lesion_contrast | organ median grey - lesion mean grey |

Label columns: `Organ_present` (1/0) and `Lesion_present` (1/0, tumour). Also `Member`,
`Organ`, `image_id`. Each member writes `results/<id>_group_rows.csv`; then
`python group/build_group_table.py` builds `group/group_features.xlsx`.
