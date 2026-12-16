"""Reproduce every result from the raw slices in one command.

    python experiments/run_all.py                       # real LiTS data in data/
    python experiments/run_all.py --data-dir data_synthetic   # smoke test
"""
from __future__ import annotations

import sys
import time

from _common import parse_args
import run_phase1
import run_phase2
import run_phase3
import glcm_angles
import test_review


def main(argv=None):
    args = parse_args(__doc__, argv)
    fwd = ["--config", args.config] + (["--data-dir", args.data_dir] if args.data_dir else [])
    t0 = time.time()
    for name, mod in (("Phase 1", run_phase1), ("Phase 2", run_phase2), ("Phase 3", run_phase3), ("GLCM per angle", glcm_angles),
                      ("Test-image review", test_review)):
        print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
        mod.main(fwd)
    print(f"\nAll phases finished in {time.time() - t0:.0f} s. Results in results/.")


if __name__ == "__main__":
    main(sys.argv[1:])
