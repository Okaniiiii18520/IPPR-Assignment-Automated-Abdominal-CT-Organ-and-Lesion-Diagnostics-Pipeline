"""Phase 3 - image features -> Excel table -> classification (Liver and Tumour columns).

Lecture requirements (26 Nov): at least 10 numeric features per image; an Excel
table with rows Image 1, 2, ... and columns F1 ... Fn followed by one column per
organ (1 = present, 0 = absent; the extra images without liver have 0); then
classification of the table.

Each image goes through the final pipeline (Phase 1 selected algorithm -> Phase 2
liver segmentation -> lesion candidates) and src/features.image_features gives
F1..F20. For each organ column an SVM (RBF) and a k-NN classifier are trained on
the training images (5-fold GroupKFold by patient + grid search); the one with
the better cross-validation score (balanced accuracy) is kept (decided on TRAIN only) and evaluated once
on the test images. The Tumour classifier is trained and tested on the images
that contain liver: the pipeline only asks "tumour?" once the liver is found, and
the all-zero rows of the no-liver images would otherwise dominate it.

Writes (results/):
    member1_features.xlsx   sheets: features (THE TABLE), feature_key, test_predictions, metrics,
                            feature_importance, features_by_importance
    feature_importance.csv  feature ranking: single-feature separation (AUC) + permutation importance
    member1_group_rows.csv  the 40 training records for the GROUP feature table
    features.csv            same table as CSV
    feature_stats.csv       class means per feature + Mann-Whitney p (train)
    phase3_metrics.json     CV + test metrics for each label and classifier
    phase3_test_predictions.csv  every test image: truth vs prediction (+ SVM score)
    fig/phase3_confusion_<label>.png
    models/<member>_classifier.joblib  (loaded by predict.py and the app)
Run:  python experiments/run_phase3.py [--data-dir data] [--from-features]
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from _common import parse_args  # noqa: E402
from src.classify import evaluate, save_model, train_cv  # noqa: E402
from src.config import calibration_path, load_config, load_json, model_path, save_json  # noqa: E402
from src.dataset import iter_slices, load_manifest  # noqa: E402
from src.features import FEATURE_COLUMNS, FEATURE_NAMES, FEATURES  # noqa: E402
from src.metrics import confusion  # noqa: E402
from src.pipeline import run_slice  # noqa: E402

LABEL_COLS = {"liver": "Liver", "tumour": "Tumour"}


def plot_confusion(cm, labels, title, path):
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=12)
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close(fig)


def build_table(df, cfg, calib) -> pd.DataFrame:
    rows = []
    for i, sl in enumerate(iter_slices(df, cfg["paths"]["data_dir"])):
        o = run_slice(sl["image"], cfg, calib, sl["spacing"])
        rows.append({"image_id": sl["id"], "case": sl["case"], "split": sl["split"], "tag": sl.get("tag", ""),
                     **o["features"],
                     "Liver": int(sl["liver_gt"].any()),
                     "Tumour": int(sl["tumour_gt"] is not None and sl["tumour_gt"].any())})
    t = pd.DataFrame(rows)
    # Lecture layout: training images first (Image 1..N), then the test images.
    t = t.sort_values(["split", "Liver", "case", "image_id"], ascending=[False, False, True, True]).reset_index(drop=True)
    t.insert(0, "Image", [f"Image {i + 1}" for i in range(len(t))])
    return t


def main(argv=None):
    args = parse_args(__doc__, argv)
    cfg = load_config(args.config, args.data_dir)
    res = Path(cfg["paths"]["results_dir"])
    (res / "fig").mkdir(parents=True, exist_ok=True)
    df = load_manifest(cfg["paths"]["data_dir"])
    calib = load_json(calibration_path(cfg)) if calibration_path(cfg).exists() else {}
    if not calib:
        print("! no calibration found - run run_phase2.py first for best results")

    csv = res / "features.csv"
    if args.from_features and csv.exists():
        table = pd.read_csv(csv)
        print(f"Re-using {csv} ({len(table)} images)")
    else:
        table = build_table(df, cfg, calib)
        table.to_csv(csv, index=False)

    tr, te = table[table.split == "train"], table[table.split == "test"]
    Xte = te[FEATURE_NAMES].to_numpy(float)

    metrics, models, preds = {}, {}, te[["Image", "image_id", "case", "tag"]].copy()
    for label, col in LABEL_COLS.items():
        sub_tr = tr if label == "liver" else tr[tr.Liver == 1]
        sub_te = te if label == "liver" else te[te.Liver == 1]
        Xa, Xb = sub_tr[FEATURE_NAMES].to_numpy(float), sub_te[FEATURE_NAMES].to_numpy(float)
        ytr, yte = sub_tr[col].to_numpy(int), sub_te[col].to_numpy(int)
        metrics[label] = {"train_images": "all" if label == "liver" else "images with liver",
                          "train_counts": {"present": int(ytr.sum()), "absent": int(len(ytr) - ytr.sum())},
                          "test_counts": {"present": int(yte.sum()), "absent": int(len(yte) - yte.sum())}}
        fitted = {}
        for kind in ("svm", "knn"):
            model, cv = train_cv(Xa, ytr, sub_tr.case.to_numpy(), cfg, kind=kind)
            fitted[kind] = model
            metrics[label][kind] = {"cv": cv, "test": evaluate(model, Xb, yte)}
        best = max(("svm", "knn"), key=lambda k: (round(metrics[label][k]["cv"]["cv_mean"], 3), k == "svm"))
        metrics[label]["chosen"] = best
        models[label] = fitted[best]
        # Predictions for every test image (the pipeline gates Tumour by the Liver prediction)
        p = fitted[best].predict(Xte)
        if label == "tumour":
            p = p * preds["Liver_pred"].to_numpy()
        preds[f"{col}_true"] = te[col].to_numpy(int)
        preds[f"{col}_pred"] = p
        names = ["absent", "present"]
        plot_confusion(confusion(yte, fitted[best].predict(Xb)), names,
                       f"{col} ({best.upper()}, test{'' if label == 'liver' else ', liver images'})",
                       res / "fig" / f"phase3_confusion_{label}.png")
    preds["correct"] = (preds.Liver_true == preds.Liver_pred) & (preds.Tumour_true == preds.Tumour_pred)
    preds.to_csv(res / "phase3_test_predictions.csv", index=False)
    save_model(models, FEATURE_NAMES, model_path(cfg), {"labels": list(LABEL_COLS), "member": cfg["member"]})
    save_json(metrics, res / "phase3_metrics.json")

    # Which features separate the classes? (train only) ---------------------------------
    stats = []
    for col in LABEL_COLS.values():
        for n in FEATURE_NAMES:
            a, b = tr.loc[tr[col] == 1, n], tr.loc[tr[col] == 0, n]
            p = mannwhitneyu(a, b).pvalue if len(a) > 1 and len(b) > 1 and (a.std() > 0 or b.std() > 0) else np.nan
            stats.append({"label": col, "feature": n, "mean_present": a.mean(), "mean_absent": b.mean(),
                          "mannwhitney_p": p})
    st = pd.DataFrame(stats)
    st.to_csv(res / "feature_stats.csv", index=False)

    # Feature importance (lecture 3 Dec: "which features are important?") ---------------
    # Two measures, both on the TRAINING images only:
    #   separation  = 2 * |AUC - 0.5| of the feature ALONE (0 = useless, 1 = separates the
    #                 classes perfectly) - easy to explain, not affected by other features
    #   permutation = drop in the CV score of the chosen classifier when the column is shuffled
    #                 (30 repeats) - how much the trained model relies on the feature
    # Features are ranked by separation, averaged over the Liver and Tumour labels.
    imp_rows = []
    for label, col in LABEL_COLS.items():
        sub = tr if label == "liver" else tr[tr.Liver == 1]
        X, y = sub[FEATURE_NAMES].to_numpy(float), sub[col].to_numpy(int)
        pi = permutation_importance(models[label], X, y, scoring=cfg["classifier"]["scoring"], n_repeats=30, random_state=cfg["seed"])
        for j, n in enumerate(FEATURE_NAMES):
            auc = roc_auc_score(y, X[:, j]) if len(np.unique(y)) == 2 else 0.5
            imp_rows.append({"label": col, "feature": n, "separation": 2 * abs(auc - 0.5),
                             "higher_when_present": auc > 0.5, "permutation": pi.importances_mean[j]})
    imp = pd.DataFrame(imp_rows)
    sep = imp.pivot(index="feature", columns="label", values="separation")
    perm = imp.pivot(index="feature", columns="label", values="permutation")
    overall = sep.mean(axis=1).sort_values(ascending=False)
    ranking = pd.DataFrame({"overall_rank": range(1, len(overall) + 1), "feature": overall.index,
                            "column": [FEATURE_COLUMNS[FEATURE_NAMES.index(f)] for f in overall.index],
                            "mean_separation": overall.values})
    for col in LABEL_COLS.values():
        ranking[f"{col}_separation"] = ranking.feature.map(sep[col])
        ranking[f"{col}_permutation"] = ranking.feature.map(perm[col])
    ranking["description"] = ranking.feature.map(dict(FEATURES))
    ranking.to_csv(res / "feature_importance.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.2))
    for a, col in zip(ax, LABEL_COLS.values()):
        r = ranking.sort_values(f"{col}_separation")
        a.barh(r.feature, r[f"{col}_separation"], color="#3a6fd8")
        a.set_xlim(0, 1)
        a.set_xlabel("separation = 2 |AUC - 0.5| (single feature, train)")
        a.set_title(f"{col} present vs absent")
        a.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    plt.savefig(res / "fig" / "phase3_feature_importance.png", dpi=110)
    plt.close(fig)

    # Rows for the GROUP feature table (lecture 3 Dec: 40 records per member, >= 160) ------
    grp = tr[tr.Liver == 1].copy()
    grp.insert(0, "Member", cfg.get("member_name", cfg["member"]))
    grp.insert(1, "Organ", cfg.get("organ", "liver"))
    grp["Organ_present"] = grp.Liver
    grp["Lesion_present"] = grp.Tumour
    grp[["Member", "Organ", "image_id"] + FEATURE_NAMES + ["Organ_present", "Lesion_present"]].to_csv(
        res / f"{cfg['member']}_group_rows.csv", index=False)

    # Excel table (lecture layout) --------------------------------------------------------
    xl = table.rename(columns=dict(zip(FEATURE_NAMES, FEATURE_COLUMNS)))
    xl = xl[["Image", "image_id", "case", "split"] + FEATURE_COLUMNS + ["Liver", "Tumour"]]
    key = pd.DataFrame({"column": FEATURE_COLUMNS, "feature": FEATURE_NAMES, "description": [d for _, d in FEATURES]})
    mrows = [{"label": LABEL_COLS[lab], "classifier": k.upper(), "chosen": k == m["chosen"],
              "trained_on": m["train_images"], "cv_score": m[k]["cv"]["cv_mean"],
              "best_params": str(m[k]["cv"]["best_params"]), **{f"test_{a}": b for a, b in m[k]["test"].items()}}
             for lab, m in metrics.items() for k in ("svm", "knn")]
    xlsx = res / f"{cfg['member']}_features.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        xl.round(4).to_excel(w, sheet_name="features", index=False)
        key.to_excel(w, sheet_name="feature_key", index=False)
        preds.round(3).to_excel(w, sheet_name="test_predictions", index=False)
        pd.DataFrame(mrows).round(3).to_excel(w, sheet_name="metrics", index=False)
        ranking.round(4).to_excel(w, sheet_name="feature_importance", index=False)
        byimp = table[["Image", "image_id", "split"] + list(ranking.feature) + ["Liver", "Tumour"]]
        byimp.round(4).to_excel(w, sheet_name="features_by_importance", index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "B2"
            for colcells in ws.columns:
                ws.column_dimensions[colcells[0].column_letter].width = max(
                    8, min(40, max(len(str(c.value)) for c in colcells if c.value is not None) + 2))

    pd.set_option("display.width", 170)
    print(f"Feature table: {len(table)} images x {len(FEATURE_NAMES)} features -> {xlsx}")
    print(f"train: {len(tr)} images ({int(tr.Liver.sum())} with liver, {int(tr.Tumour.sum())} with tumour); "
          f"test: {len(te)} images ({int(te.Liver.sum())} with liver, {int(te.Tumour.sum())} with tumour)")
    print("\n== Classification (CV on train, then the held-out test images) ==")
    print(pd.DataFrame(mrows).drop(columns=["best_params", "trained_on"]).round(3).to_string(index=False))
    print("(Tumour rows: trained and tested on the images that contain liver)")
    print("\nMost discriminative features (train, Mann-Whitney):")
    print(st.sort_values("mannwhitney_p").groupby("label").head(5).round(4).to_string(index=False))
    print("\nFeature importance (train) - top 10:")
    print(ranking.head(10)[["overall_rank", "feature", "Liver_separation", "Tumour_separation",
                            "Liver_permutation", "Tumour_permutation"]].round(3)
          .to_string(index=False))
    print(f"Group-table rows: {len(grp)} -> {res / (cfg['member'] + '_group_rows.csv')}")
    print("\nTest predictions:")
    print(preds.drop(columns=["image_id"]).round(2).to_string(index=False))
    return metrics


if __name__ == "__main__":
    main()
