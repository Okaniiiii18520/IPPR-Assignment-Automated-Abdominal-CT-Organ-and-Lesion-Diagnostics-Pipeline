"""Build the GROUP feature table (lecture 3 Dec).

The whole group agrees on the same feature columns (group/FEATURES.md); each member
contributes their 40 training records, giving at least 4 x 40 = 160 rows. The table
can then be classified with the lecturer's notebook (or experiments/run_phase3.py).

Each member puts a CSV with the agreed columns in their results folder:
    <results>/<member id>_group_rows.csv
    columns: Member, Organ, image_id, <the agreed feature names>, Organ_present, Lesion_present
Member 1's file is written by experiments/run_phase3.py.

Run:  python group/build_group_table.py      -> group/group_features.xlsx (+ .csv)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from group.registry import load_members  # noqa: E402
from src.features import FEATURE_NAMES, FEATURES  # noqa: E402

LABELS = ["Organ_present", "Lesion_present"]


def main():
    parts, report = [], []
    for m in load_members():
        f = (m["results"] / f"{m['id']}_group_rows.csv") if m["results"] else None
        if f is None or not f.exists():
            report.append(f"- {m['label']}: no {m['id']}_group_rows.csv yet")
            continue
        d = pd.read_csv(f)
        missing = [c for c in FEATURE_NAMES + LABELS if c not in d]
        if missing:
            report.append(f"- {m['label']}: MISSING agreed columns {missing} - not added")
            continue
        d["Member"] = m.get("name") or d.get("Member", m["label"])
        parts.append(d[["Member", "Organ", "image_id"] + FEATURE_NAMES + LABELS])
        report.append(f"- {m['label']}: {len(d)} records" + ("" if len(d) >= 40 else "  (lecture: 40 needed)"))
    print("\n".join(report))
    if not parts:
        sys.exit("No member rows found.")
    t = pd.concat(parts, ignore_index=True)
    t.insert(0, "Record", range(1, len(t) + 1))
    t = t.rename(columns={n: f"F{i + 1}_{n}" for i, n in enumerate(FEATURE_NAMES)})
    out = ROOT / "group" / "group_features.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        t.round(4).to_excel(w, sheet_name="group_features", index=False)
        pd.DataFrame({"column": [f"F{i + 1}_{n}" for i, n in enumerate(FEATURE_NAMES)],
                      "description": [d for _, d in FEATURES]}).to_excel(w, sheet_name="feature_key", index=False)
    t.to_csv(out.with_suffix(".csv"), index=False)
    print(f"{len(t)} records (target >= 160) -> {out}")


if __name__ == "__main__":
    main()
