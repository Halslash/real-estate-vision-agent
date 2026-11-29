"""Refit price artifacts from canonical TRAIN/VAL rows only.

Never reads sealed test rows for fitting, scoring, selection or evaluation.
All outputs go to a new root so historical results stay untouched.

    python scripts/refit_price_valuation.py \
      --csv_path /path/to/socal2.csv \
      --images_dir /path/to/socal_pics \
      --split_file /home/hal/DMPROJ/reports/split/split_indices.json \
      --output_root /home/hal/DMPROJ/runs/price_refit
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.paths import (  # noqa: E402
    get_csv_path,
    get_images_dir,
    get_split_file,
    get_visual_e0_checkpoint_path,
)
from src.price_valuation.data import (  # noqa: E402
    assign_split,
    apply_group_manifest,
    dump_json,
    ensure_dir,
    load_split,
    load_structural_frame,
    sha256_file,
    split_summary,
)
from src.price_valuation.features import StructuralFeatureBuilder  # noqa: E402
from src.price_valuation.metrics import regression_metrics  # noqa: E402
from src.price_valuation.price_regression import run as fit_price_regression  # noqa: E402
from src.price_valuation.structural_rf import (  # noqa: E402
    GRIDS,
    check_member_a_counts,
    grouped_cv,
    make_forest,
)
from src.price_valuation import price_regression  # noqa: E402
from src.price_valuation import visual_integration  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv_path", default=str(get_csv_path()))
    p.add_argument("--images_dir", default=str(get_images_dir()))
    p.add_argument("--split_file", default=str(get_split_file()))
    p.add_argument("--checkpoint", default=str(get_visual_e0_checkpoint_path()))
    p.add_argument("--output_root", default=str(ROOT / "runs" / "price_refit"))
    p.add_argument("--grid", choices=sorted(GRIDS), default="quick")
    p.add_argument("--n_estimators", type=int, default=300)
    p.add_argument("--cv_folds", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_jobs", type=int, default=12)
    p.add_argument("--n_boot", type=int, default=200)
    p.add_argument("--allow_existing", action="store_true")
    return p


def main(argv=None) -> dict:
    args = build_parser().parse_args(argv)
    output_root = Path(args.output_root).resolve()
    dirs = {name: ensure_dir(str(output_root / name)) for name in ("structural", "visual", "price_model")}
    for path in (
        output_root / "structural" / "structural_rf.joblib",
        output_root / "price_model" / "price_models.joblib",
    ):
        if path.exists() and not args.allow_existing:
            raise FileExistsError(f"Refusing to overwrite {path}; use a new --output_root.")

    frame = apply_group_manifest(
        assign_split(load_structural_frame(args.csv_path, args.images_dir), load_split(args.split_file)),
        args.split_file,
    )
    # Hard boundary: sealed test rows are never used below this line.
    frame = frame[frame["split"].isin(["train", "val"])].reset_index(drop=True)
    counts = split_summary(frame)
    print(f"Working split counts (test excluded): {counts}")
    if counts.get("test", 0) != 0:
        raise AssertionError("Sealed test rows entered the refit frame.")

    train = frame[frame["split"] == "train"].reset_index(drop=True)
    val = frame[frame["split"] == "val"].reset_index(drop=True)

    # -- Task 1: structural RF ------------------------------------------------
    cv_results, oof_by_combo = grouped_cv(
        train, GRIDS[args.grid], args.n_estimators, args.cv_folds,
        10.0, args.seed, args.n_jobs,
    )
    best = min(cv_results, key=lambda row: row["cv_rmse_log_mean"])
    params = {key: best[key] for key in GRIDS[args.grid]}
    builder = StructuralFeatureBuilder(shrinkage_k=10.0)
    x_train = builder.fit_transform(train, seed=args.seed)
    x_val = builder.transform(val)
    forest = make_forest(params, args.n_estimators, args.seed, args.n_jobs)
    forest.fit(x_train, train["log_price"].to_numpy())
    rf_train = oof_by_combo[best["combo_id"]]
    rf_val = forest.predict(x_val)
    pred_frame = pd.concat([
        train.assign(rf_log_price=rf_train, rf_source="train_group_cv_oof"),
        val.assign(rf_log_price=rf_val, rf_source="final_model"),
    ], ignore_index=True)
    columns = ["image_id", "split", "group_key", "city", "bed", "bath", "sqft", "price",
               "log_price", "rf_log_price", "rf_source", "city_log_count"]
    pred_frame = pred_frame.join(
        pd.concat([x_train, x_val], ignore_index=True)[["city_log_count"]]
    )[columns]
    structural_csv = Path(dirs["structural"]) / "structural_predictions.csv"
    pred_frame.to_csv(structural_csv, index=False)
    joblib.dump({"builder": builder, "forest": forest, "params": params},
                Path(dirs["structural"]) / "structural_rf.joblib")
    val_rf_metrics = regression_metrics(val["log_price"].to_numpy(), rf_val)
    structural_summary = {
        "task": "task1_structural_random_forest_refit",
        "split_file": os.path.abspath(args.split_file),
        "split_file_sha256": sha256_file(args.split_file),
        "split_counts": counts,
        "matches_member_a_counts": check_member_a_counts(counts),
        "test_scored": False,
        "grid": args.grid,
        "selected_params": params,
        "cv_results": cv_results,
        "val_random_forest": val_rf_metrics,
        "predictions_sha256": sha256_file(str(structural_csv)),
    }
    dump_json(str(Path(dirs["structural"]) / "structural_metrics.json"), structural_summary)
    print(f"Validation RF MAE ${val_rf_metrics['mae']:,.0f} | R² {val_rf_metrics['r2']:.3f}")

    # -- Task 2: val-only e0 visual scores -----------------------------------
    import torch

    from src.vision_agent import VisionAgent

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    fingerprint = visual_integration.checkpoint_fingerprint_problems(payload["label_stats"], train)
    if fingerprint:
        raise ValueError(f"Checkpoint fingerprint mismatch: {fingerprint}")
    checkpoint_sha = sha256_file(args.checkpoint)
    agent = VisionAgent(checkpoint_path=args.checkpoint, device=args.device)
    visual_rows = visual_integration.score_heldout(agent, val, args.checkpoint, checkpoint_sha, args.batch_size)
    visual_csv = Path(dirs["visual"]) / "visual_scores.csv"
    visual_rows.to_csv(visual_csv, index=False)
    visual_manifest = {
        "visual_source": visual_integration.HELDOUT_SOURCE,
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "split_file": os.path.abspath(args.split_file),
        "split_file_sha256": sha256_file(args.split_file),
        "rows_by_split": visual_rows["split"].value_counts().to_dict(),
        "test_scored": False,
        "visual_scores_sha256": sha256_file(str(visual_csv)),
        "note": "Only validation images were scored with the final e0 checkpoint.",
    }
    dump_json(str(Path(dirs["visual"]) / "visual_manifest.json"), visual_manifest)

    # -- Task 3: LR fitted on honest val e0 scores ----------------------------
    fit_args = argparse.Namespace(
        structural_dir=dirs["structural"],
        visual_dir=dirs["visual"],
        output_dir=dirs["price_model"],
        fit_split="val",
        cv_folds=args.cv_folds,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    price_summary = price_regression.run(fit_args)

    # City mapping for live inference: n_citi -> citi, built from TRAIN rows only.
    raw = pd.read_csv(args.csv_path, dtype={"image_id": str})
    raw["image_id"] = raw["image_id"].astype(str).str.strip()
    train_ids = set(train["image_id"].astype(str))
    city_map = (
        raw[raw["image_id"].isin(train_ids)]
        .dropna(subset=["citi", "n_citi"])
        .groupby("n_citi")["citi"]
        .agg(lambda values: values.mode().iloc[0]).to_dict()
    )
    city_path = Path(dirs["price_model"]) / "city_id_to_name.json"
    city_path.write_text(json.dumps({str(k): str(v) for k, v in city_map.items()}, indent=2), encoding="utf-8")

    manifest = {
        "purpose": "live price valuation refit; not the historical sealed evaluation",
        "test_rows_used": False,
        "split_counts": counts,
        "split_file_sha256": sha256_file(args.split_file),
        "checkpoint_sha256": checkpoint_sha,
        "selected_price_model": price_summary["selected"],
        "fit_split": price_summary["fit_split"],
        "n_fit_rows": price_summary["n_fit_rows"],
        "validation_rf_metrics": val_rf_metrics,
        "price_cv_rmse_log": {
            name: value["cv_rmse_log_mean"] for name, value in price_summary["cv"].items()
        },
        "artifact_sha256": {
            name: sha256_file(str(path)) for name, path in {
                "structural_predictions.csv": structural_csv,
                "visual_scores.csv": visual_csv,
                "city_id_to_name.json": city_path,
                "structural_rf.joblib": Path(dirs["structural"]) / "structural_rf.joblib",
                "price_models.joblib": Path(dirs["price_model"]) / "price_models.joblib",
            }.items()
        },
        "limitations": [
            "The final regression is fitted on validation rows with honest e0 held-out scores, as in the documented pipeline; train-only OOF visual scores were not available locally.",
            "Historical sealed test metrics were not recomputed and must not be claimed for this refit.",
        ],
    }
    dump_json(str(output_root / "refit_manifest.json"), manifest)
    print(f"Wrote live price artifacts under {output_root}")
    return manifest


if __name__ == "__main__":
    main()
