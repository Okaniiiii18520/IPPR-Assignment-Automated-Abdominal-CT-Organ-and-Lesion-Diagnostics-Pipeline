"""Shared CLI helpers for the experiment scripts."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args(description: str, argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default="configs/member1.yaml")
    ap.add_argument("--data-dir", default=None, help="override paths.data_dir (e.g. data_synthetic)")
    ap.add_argument("--top", type=int, default=5, help="failure_analysis: worst N slices per organ")
    ap.add_argument("--from-features", action="store_true",
                    help="run_phase3: reuse results/features.csv and only retrain/evaluate the SVM "
                         "(seconds; use after installing on a new machine / scikit-learn version)")
    return ap.parse_args(argv)


def summarise(df, by, cols, split="train"):
    """Mean of `cols` grouped by `by` on one split (tuning is done on train only)."""
    sub = df[df.split == split] if split else df
    return sub.groupby(by)[cols].mean().reset_index()
