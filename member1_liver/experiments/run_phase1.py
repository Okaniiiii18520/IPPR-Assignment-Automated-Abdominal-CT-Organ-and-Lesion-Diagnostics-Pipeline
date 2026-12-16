"""Phase 1 - six enhancement algorithms on the original image, validated with PSNR and CNR.

Lecture requirements (26 Nov): 2 histogram (HE, CLAHE), 2 spatial (Member 1:
median, bilateral) and 2 frequency-domain (Butterworth LPF, homomorphic)
algorithms, each applied to the ORIGINAL image; average PSNR and CNR shown in a
table; compare, justify and take the best into Phase 2.

    PSNR = 10 log10(255^2 / MSE(original, enhanced))   higher = closer to the original
    CNR  = |mu_liver - mu_bg| / sqrt(sd_liver^2 + sd_bg^2)   higher = liver stands out more
           (bg = 10-px ring of tissue around the ground-truth liver; both noise terms count)

Writes (results/):
    phase1_algorithms.csv    one row per image x algorithm
    phase1_summary.csv       THE TABLE: average PSNR / CNR (+ SD) per algorithm, train and test
    phase1_tuning.csv        parameter grid of each algorithm (train images only)
    phase1_noise.csv         supplementary: median vs bilateral against Gaussian noise / CT streaks
    phase1_recommended.json  best algorithm on TRAIN images by the selection rule
    fig/phase1_summary.png   bar charts of average PSNR and CNR
    fig/phase1/<slice>_all.png        original + all six outputs
    fig/phase1/<slice>_histogram.png  HE vs CLAHE with histograms
    fig/phase1/<slice>_frequency.png  spectrum, transfer functions, outputs
Run:  python experiments/run_phase1.py [--data-dir data]
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _common import parse_args  # noqa: E402
from src.config import load_config, save_json  # noqa: E402
from src.dataset import iter_slices, load_manifest  # noqa: E402
from src.enhance import (ALGORITHMS, LABELS, add_gaussian_noise, add_streak_noise,  # noqa: E402
                         apply_algorithm, butterworth_lpf, homomorphic_H, log_spectrum)
from src.metrics import cnr, edge_score, psnr, ring  # noqa: E402
from src.viz import save_grid, save_hist_compare  # noqa: E402
from src.imaging import body_mask  # noqa: E402


def liver_cnr(img, sl):
    return cnr(img, sl["liver_gt"], ring(sl["liver_gt"], 10))


def tumour_cnr(img, sl):
    t = sl["tumour_gt"]
    if t is None or not t.any():
        return np.nan
    return cnr(img, t, sl["liver_gt"] & ~t)


def frequency_figure(win, body, cfg, path):
    """Spectrum of the original, both transfer-function profiles and both outputs."""
    pb, ph = cfg["phase1"]["params"]["blpf"], cfg["phase1"]["params"]["homomorphic"]
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.6))
    ax[0].imshow(win, cmap="gray")
    ax[0].set_title("original")
    ax[1].imshow(log_spectrum(win), cmap="gray")
    ax[1].set_title("log |F(u,v)|")
    shape = (513, 513)
    d = np.arange(256)
    prof_b = butterworth_lpf(shape, pb["d0"], pb["order"])[256, 256:512]
    prof_h = homomorphic_H(shape, ph["d0"], ph["gamma_l"], ph["gamma_h"], ph["c"])[256, 256:512]
    ax[2].plot(d, prof_b, label=f"Butterworth LPF D0={pb['d0']}, n={pb['order']}")
    ax[2].plot(d, prof_h, label=f"homomorphic D0={ph['d0']}, gL={ph['gamma_l']}, gH={ph['gamma_h']}")
    ax[2].set_xlabel("D(u,v)")
    ax[2].set_ylabel("H(u,v)")
    ax[2].legend(fontsize=7)
    ax[2].set_title("transfer functions")
    ax[3].imshow(apply_algorithm("blpf", win, body, cfg), cmap="gray")
    ax[3].set_title("Butterworth LPF")
    ax[4].imshow(apply_algorithm("homomorphic", win, body, cfg), cmap="gray")
    ax[4].set_title("homomorphic")
    for a in (ax[0], ax[1], ax[3], ax[4]):
        a.axis("off")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def summary_figure(summ, path):
    tr = summ[summ.split == "train"].set_index("algorithm").loc[list(ALGORITHMS)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    cols = ["#4C72B0" if c == "histogram" else "#55A868" if c == "spatial" else "#C44E52" for c in tr.category]
    names = [LABELS[a] for a in tr.index]
    ax[0].bar(names, tr.psnr_mean, yerr=tr.psnr_sd, color=cols)
    ax[0].set_ylabel("PSNR vs original (dB)")
    ax[1].bar(names, tr.cnr_mean, yerr=tr.cnr_sd, color=cols)
    ax[1].axhline(tr.cnr_original.iloc[0], ls="--", c="k", lw=1, label="original image")
    ax[1].set_ylabel("liver CNR")
    ax[1].legend(fontsize=8)
    for a in ax:
        a.tick_params(axis="x", rotation=30, labelsize=8)
    n = int(tr.n_images.iloc[0])
    ax[0].set_title(f"Average PSNR ({n} training images)")
    ax[1].set_title(f"Average CNR ({n} training images)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    args = parse_args(__doc__, argv)
    cfg = load_config(args.config, args.data_dir)
    p1 = cfg["phase1"]
    res = Path(cfg["paths"]["results_dir"])
    fig_dir = res / "fig" / "phase1"
    df = load_manifest(cfg["paths"]["data_dir"])
    if "has_liver" in df:
        df = df[df.has_liver == 1]                       # Phase 1 is measured on images containing the organ
    rng = np.random.default_rng(cfg["seed"])

    rows_a, rows_n, rows_t = [], [], []
    n_fig = 0
    for sl in iter_slices(df, cfg["paths"]["data_dir"]):
        win = sl["image"]                                  # the original 8-bit image (no HU)
        base = {"slice_id": sl["id"], "case": sl["case"], "split": sl["split"]}
        body = body_mask(win, cfg.get("body_grey", 0))
        cnr0, cnr_t0, edge0 = liver_cnr(win, sl), tumour_cnr(win, sl), edge_score(win, sl["liver_gt"])

        # The six algorithms, each on the ORIGINAL image ---------------------------
        outs = {}
        for name, cat in ALGORITHMS.items():
            t0 = time.perf_counter()
            out = apply_algorithm(name, win, body, cfg)
            outs[name] = out
            rows_a.append({**base, "algorithm": name, "category": cat, "runtime_s": time.perf_counter() - t0,
                           "psnr": psnr(win, out), "cnr": liver_cnr(out, sl), "cnr_tumour": tumour_cnr(out, sl),
                           "edge": edge_score(out, sl["liver_gt"]), "cnr_original": cnr0,
                           "cnr_tumour_original": cnr_t0, "edge_original": edge0})

        # Parameter tuning (train images only) ------------------------------------
        if sl["split"] == "train":
            for name, grid in p1.get("grids", {}).items():
                for g in grid:
                    c = {**cfg, "phase1": {**p1, "params": {**p1["params"], name: {**p1["params"][name], **g}}}}
                    o = apply_algorithm(name, win, body, c)
                    rows_t.append({**base, "algorithm": name, "params": str(g), "psnr": psnr(win, o),
                                   "cnr": liver_cnr(o, sl), "edge": edge_score(o, sl["liver_gt"]) / max(edge0, 1e-9)})

        # Supplementary: the two spatial filters against synthetic noise -------------
        noisy = {f"gauss_s{s}": add_gaussian_noise(win, s, rng) for s in p1["noise_sigmas"]}
        noisy["streak"] = add_streak_noise(win, p1["streak"]["n_streaks"], p1["streak"]["amplitude"], rng)
        for key, nz in noisy.items():
            row = {**base, "noise": key, "psnr_noisy": psnr(win, nz)}
            for name in ("median", "bilateral"):
                row[f"psnr_{name}"] = psnr(win, apply_algorithm(name, nz, body, cfg))
            rows_n.append(row)

        # Figures (a few training images with tumour) --------------------------------
        if sl["split"] == "train" and n_fig < p1["n_figure_slices"] and sl["tumour_gt"].any():
            n_fig += 1
            sid = sl["id"]
            imgs = [win] + [outs[n] for n in ALGORITHMS]
            titles = ["original image"]
            titles += [f"{LABELS[n]}\nPSNR {psnr(win, outs[n]):.1f} dB  CNR {liver_cnr(outs[n], sl):.2f}"
                       for n in ALGORITHMS]
            save_grid(imgs, titles, fig_dir / f"{sid}_all.png", ncols=4,
                      suptitle="Phase 1: each algorithm applied to the original image")
            save_hist_compare([win, outs["he"], outs["clahe"]], ["original", "histogram equalisation", "CLAHE"],
                              fig_dir / f"{sid}_histogram.png", mask=body)
            frequency_figure(win, body, cfg, fig_dir / f"{sid}_frequency.png")

    da, dn = map(pd.DataFrame, (rows_a, rows_n))
    da.to_csv(res / "phase1_algorithms.csv", index=False)
    dn.to_csv(res / "phase1_noise.csv", index=False)
    tune = pd.DataFrame(rows_t)
    if len(tune):
        tune = tune.groupby(["algorithm", "params"])[["psnr", "cnr", "edge"]].mean().reset_index()
        tune["best_in_grid"] = False
        for name, g in tune.groupby("algorithm"):
            ok = g[(g.psnr >= p1["min_psnr_db"]) & (g.edge >= p1.get("min_edge_kept", 0))]
            tune.loc[(ok if len(ok) else g).cnr.idxmax(), "best_in_grid"] = True
        tune.to_csv(res / "phase1_tuning.csv", index=False)

    # The table: average PSNR / CNR per algorithm (train = 40 images, test = 10) --------
    summ = (da.groupby(["split", "algorithm", "category"])
              .agg(n_images=("psnr", "size"), psnr_mean=("psnr", "mean"), psnr_sd=("psnr", "std"),
                   cnr_mean=("cnr", "mean"), cnr_sd=("cnr", "std"), cnr_original=("cnr_original", "mean"),
                   cnr_tumour_mean=("cnr_tumour", "mean"), edge_mean=("edge", "mean"),
                   edge_original=("edge_original", "mean"), runtime_ms=("runtime_s", lambda s: 1000 * s.mean()))
              .reset_index())
    summ["cnr_gain_pct"] = 100 * (summ.cnr_mean / summ.cnr_original - 1)
    summ["edge_kept_pct"] = 100 * summ.edge_mean / summ.edge_original
    order = {a: i for i, a in enumerate(ALGORITHMS)}
    summ = summ.sort_values(["split", "algorithm"], key=lambda s: s.map(order) if s.name == "algorithm" else s,
                            ascending=[False, True]).reset_index(drop=True)

    # Selection rule (train only): highest average liver CNR among outputs that stay
    # faithful to the original (average PSNR >= min_psnr_db) and keep the liver edge
    # (edge strength >= min_edge_kept). A very low PSNR means the algorithm changed the
    # image so much that new artefacts can appear; a low edge score means blurring.
    tr = summ[summ.split == "train"]
    ok = tr[(tr.psnr_mean >= p1["min_psnr_db"]) & (tr.edge_kept_pct >= 100 * p1.get("min_edge_kept", 0))]
    best = (ok if len(ok) else tr).sort_values("cnr_mean").iloc[-1]
    summ["selected_by_rule"] = summ.algorithm == best.algorithm
    summ.to_csv(res / "phase1_summary.csv", index=False)
    summary_figure(summ, res / "fig" / "phase1_summary.png")
    rec = {"rule": f"highest mean liver CNR on train among algorithms with mean PSNR >= {p1['min_psnr_db']} dB "
                   f"and edge strength >= {100 * p1.get('min_edge_kept', 0):.0f}% of the original",
           "selected": best.algorithm, "cnr": round(float(best.cnr_mean), 3), "psnr": round(float(best.psnr_mean), 2)}
    save_json(rec, res / "phase1_recommended.json")

    pd.set_option("display.width", 170)
    show = ["category", "algorithm", "n_images", "psnr_mean", "psnr_sd", "cnr_mean", "cnr_sd", "cnr_gain_pct",
            "cnr_tumour_mean", "edge_kept_pct"]
    for split in ("train", "test"):
        sub = summ[summ.split == split]
        print(f"\n== Phase 1 table: {split} images (CNR of the original image = {sub.cnr_original.iloc[0]:.3f}) ==")
        print(sub[show].round(3).to_string(index=False))
    if len(tune):
        print("\nParameter tuning (train means; * = best in grid):")
        print(tune.round(3).to_string(index=False))
    print("\nNoise test (train means, PSNR in dB against the clean original):")
    print(dn[dn.split == "train"].groupby("noise")[["psnr_noisy", "psnr_median", "psnr_bilateral"]].mean().round(2))
    print(f"\nSelected by rule: {best.algorithm} (config currently: phase1.selected = {p1['selected']}); "
          "run_phase2.py also compares all six as segmentation input.")
    return rec


if __name__ == "__main__":
    main()
