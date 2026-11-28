"""Price valuation (Oussama Hamdaoui) — run the whole valuation pipeline (Tasks 1 → 4) in order.

    python src/price_valuation/run_pipeline.py --split_file /kaggle/working/output/leakage_resistant_split/split_indices.json

  1. src/price_valuation/structural_rf.py       Random Forest on structural features (train)
  2. src/price_valuation/visual_integration.py  e0 CNN scores for val/test (fingerprint-verified)
  3. src/price_valuation/price_regression.py    final Linear Regression (fitted on val)
  4. src/price_valuation/price_evaluate.py      ONE-TIME test evaluation + report

``--skip`` lets you resume, e.g. ``--skip 1 2`` after the CNN scores exist.
"""
from __future__ import annotations

import argparse
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.price_valuation import price_evaluate, price_regression, structural_rf  # noqa: E402
from src.price_valuation.data import DEFAULT_CSV_PATH, DEFAULT_IMAGES_DIR, DEFAULT_OUTPUT_ROOT, DEFAULT_SPLIT_FILE, utf8_console  # noqa: E402


def main(argv=None) -> None:
    utf8_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv_path", default=DEFAULT_CSV_PATH)
    p.add_argument("--images_dir", default=DEFAULT_IMAGES_DIR)
    p.add_argument("--split_file", default=DEFAULT_SPLIT_FILE)
    p.add_argument("--checkpoint", default=None, help="Defaults to the tracked e0 checkpoint.")
    p.add_argument("--output_root", default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--grid", default="full", choices=["full", "quick"])
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--skip", type=int, nargs="*", default=[], choices=[1, 2, 3, 4])
    args = p.parse_args(argv)

    d = {name: os.path.join(args.output_root, name) for name in ("structural", "visual", "price_model", "evaluation")}
    common = ["--csv_path", args.csv_path, "--images_dir", args.images_dir, "--split_file", args.split_file]
    if 1 not in args.skip:
        print("\n=== Task 1: Random Forest (structural) ===")
        structural_rf.main(common + ["--output_dir", d["structural"], "--grid", args.grid])
    if 2 not in args.skip:
        print("\n=== Task 2: CNN integration (visual scores) ===")
        from src.price_valuation import visual_integration  # lazy: needs torch
        extra = ["--checkpoint", args.checkpoint] if args.checkpoint else []
        visual_integration.main(common + ["--output_dir", d["visual"], "--device", args.device] + extra)
    if 3 not in args.skip:
        print("\n=== Task 3: Linear Regression (final price) ===")
        price_regression.main(["--structural_dir", d["structural"], "--visual_dir", d["visual"],
                               "--output_dir", d["price_model"]])
    if 4 not in args.skip:
        print("\n=== Task 4: Evaluation (one-time test) ===")
        price_evaluate.main(["--structural_dir", d["structural"], "--visual_dir", d["visual"],
                             "--price_model_dir", d["price_model"], "--output_dir", d["evaluation"]])


if __name__ == "__main__":
    main()
