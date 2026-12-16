import pandas as pd
from scipy.stats import f_oneway
import classifiers as clf
import features as feat
import members as mem
import segmentation as seg
#Phase 3: Image-level Feature Table & Classification
#Every member classifies whole images: is the organ (liver for members 1-2, tumor for members 3-4) present or not? The table has one row per image with columns F1..F15 (features of the mask found by the member's segmentation algorithm) and the label Organ = 1 (present) or 0 (absent) taken from the ground-truth mask
#The classifiers and cross-validation are in classifiers.py, and the older ROI-based healthy-vs-tumor experiment is kept in classification_roi.py

#===========================
#Task 1: Image Feature Table
#===========================
#--- Section 1: Feature columns and labels ---
#Columns F1..F15; FEATURE_MAP gives the feature behind each column (at least 10 are required, 15 are used)
FEATURE_COLUMNS = [f"F{i + 1}" for i in range(len(feat.IMAGE_FEATURE_NAMES))]
FEATURE_MAP = dict(zip(FEATURE_COLUMNS, feat.IMAGE_FEATURE_NAMES))
#Minimum number of ground-truth pixels for an organ to count as "present" in an image
MIN_ORGAN_PX = {"liver": 500, "tumor": 30}
#Organ handled by a member
def member_organ(member):
    return "liver" if member in (1, 2) else "tumor"
#1 if the ground-truth mask contains the organ, else 0
def organ_label(gt_mask, organ):
    return int(mem.binary_mask(gt_mask, organ).sum() >= MIN_ORGAN_PX[organ])
#--- Section 2: Build the table of one member ---
#Builds the rows of a member's images (train, test or both) with the features of the mask predicted by algorithm number 'which' (0 or 1)
#Columns: Image, Split, Patient, F1..F15, Organ
#Images without the organ are included automatically once they are listed in assignments.csv
def build_image_table(member, which = 0, split = None):
    organ = member_organ(member)
    rows = []
    for _, r in mem.member_table(member, split).iterrows():
        gray, gt = mem.load_image(r.image), mem.load_image(r["mask"])
        pred = seg.segment(gray, member, which)
        row = {"Image": r.image.split("/")[-1], "Split": r.split, "Patient": int(r.patient)}
        row.update(dict(zip(FEATURE_COLUMNS, feat.extract_image_features(gray, pred))))
        row["Organ"] = organ_label(gt, organ)
        rows.append(row)
    return pd.DataFrame(rows)
#Feature matrix, labels and patient groups of a table
def table_arrays(table):
    return table[FEATURE_COLUMNS].to_numpy(float), table["Organ"].to_numpy(int), table["Patient"].to_numpy(int)
#Save the table as an Excel file (sheet 1: the data, sheet 2: what F1..F15 mean)
def export_excel(table, path):
    names = pd.DataFrame({"Column": FEATURE_COLUMNS, "Feature": [FEATURE_MAP[c] for c in FEATURE_COLUMNS]})
    with pd.ExcelWriter(path) as xw:
        table.to_excel(xw, sheet_name = "Features", index = False)
        names.to_excel(xw, sheet_name = "Feature names", index = False)

#========================================
#Task 2: Member Classification Experiment
#========================================
#--- Section 1: Hyper-parameter grids (small data) ---
#Smaller hyper-parameter grids than the ROI experiment: a member has only 40 training images
SMALL_GRIDS = {
    "svm": clf.CLASSIFIERS["svm"][1],
    "knn": {"clf__n_neighbors": [3, 5, 7], "clf__weights": ["uniform", "distance"]},
    "rf": {"clf__max_depth": [2, 3, None], "clf__min_samples_leaf": [1, 2]},
}
#The other classifiers keep the grids defined in classifiers.py (they are already small)
SMALL_GRIDS.update({n: g for n, (_, g) in clf.CLASSIFIERS.items() if n not in SMALL_GRIDS})
#Choose the hyper-parameters of one classifier with 5-fold cross-validation using the small grids
def tune_classifier(name, X, y, groups, seed = 0):
    return clf.tune_classifier(name, X, y, groups, seed, SMALL_GRIDS)
#--- Section 2: Experiment of one member ---
#Runs one member's full experiment: for each classifier, tune and cross-validate on the training images, then evaluate once on the test images
#Needs images with and without the organ in both the training and test sets
def run_member_classification(member, which = 0, names = tuple(clf.CLASSIFIERS), seed = 42):
    train = build_image_table(member, which, "train")
    test = build_image_table(member, which, "test")
    for part, t in (("train", train), ("test", test)):
        if t["Organ"].nunique() < 2:
            raise ValueError(f"The {part} images of member {member} all have Organ = {t['Organ'].iloc[0]}: "
                             "add images without the organ (see assignments.csv) before classifying")
    Xtr, ytr, gtr = table_arrays(train)
    Xte, yte, _ = table_arrays(test)
    results = {}
    for name in names:
        model, best = tune_classifier(name, Xtr, ytr, gtr, seed)
        folds = clf.cross_validate_model(model, Xtr, ytr, gtr, seed)
        model.fit(Xtr, ytr)
        cm, m, pred = clf.evaluate_model(model, Xte, yte)
        results[name] = {"best_params": best, "cv": clf.summarize_folds(folds), "test_confusion": cm, "test_metrics": m, "test_pred": pred, "model": model}
    return results, {"train": train, "test": test}

#===============================================
#Task 3: Feature Analysis Table (for the report)
#===============================================
#Compares each feature between images without and with the organ (mean, std and a one-way ANOVA F-test)
#Returns a list of rows (name, mean_absent, std_absent, mean_present, std_present, F, p)
def feature_table(table):
    X, y, _ = table_arrays(table)
    rows = []
    for j, n in enumerate(feat.IMAGE_FEATURE_NAMES):
        a, b = X[y == 0, j], X[y == 1, j]
        F, p = f_oneway(a, b) if a.std() + b.std() > 0 else (0.0, 1.0)
        rows.append((n, a.mean(), a.std(), b.mean(), b.std(), float(F), float(p)))
    return rows