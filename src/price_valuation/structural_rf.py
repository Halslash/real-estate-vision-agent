"""Price valuation (Oussama Hamdaoui) — Task 1: Random Forest on the STRUCTURAL characteristics of houses.

    python src/price_valuation/structural_rf.py --split_file <member_a_split_indices.json>

Model:  log(price) ~ RandomForest(bed, bath, sqft, layout ratios, location stats)

Protocol (no test-set access here):
  * fitted on Member A's TRAIN partition only (property-disjoint split);
  * hyper-parameters chosen by GROUP-aware 5-fold CV on train (same address
    never on both sides of a fold); location features are rebuilt inside every
    inner fold, so CV scores are honest;
  * the validation partition is scored once for reporting and is later used as
    the fitting set for the final Linear Regression (Task 3);
  * test predictions are WRITTEN but NOT scored — only Task 4 scores them.

Outputs (``--output_dir``):
  structural_predictions.csv   image_id, split, log_price, rf_log_price, rf_source, ...
  structural_metrics.json      CV grid, selected params, train-CV + validation metrics
  feature_importance.csv       impurity and validation permutation importance
  structural_rf.joblib         fitted feature builder + forest
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.price_valuation.data import (  # noqa: E402
    utf8_console,
    DEFAULT_CSV_PATH,
    DEFAULT_IMAGES_DIR,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_SPLIT_FILE,
    apply_group_manifest,
    assign_split,
    check_member_a_counts,
    dump_json,
    ensure_dir,
    load_split,
    load_structural_frame,
    sha256_file,
    split_summary,
)
from src.price_valuation.features import FEATURE_COLUMNS, StructuralFeatureBuilder, _group_kfold  # noqa: E402
from src.price_valuation.metrics import regression_metrics, rmse_log  # noqa: E402

GRIDS = {
    "full": {"max_features": [0.33, 0.6, 1.0], "min_samples_leaf": [1, 3, 5, 10, 20]},
    "quick": {"max_features": [0.6], "min_samples_leaf": [3]},
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv_path", default=DEFAULT_CSV_PATH)
    p.add_argument("--images_dir", default=DEFAULT_IMAGES_DIR,
                   help="Used only to keep the rows Member A kept (image file must exist).")
    p.add_argument("--no_image_check", action="store_true",
                   help="Skip the image-existence filter (only if the split was built the same way).")
    p.add_argument("--split_file", default=DEFAULT_SPLIT_FILE)
    p.add_argument("--output_dir", default=os.path.join(DEFAULT_OUTPUT_ROOT, "structural"))
    p.add_argument("--grid", choices=sorted(GRIDS), default="full")
    p.add_argument("--n_estimators", type=int, default=300)
    p.add_argument("--cv_folds", type=int, default=5)
    p.add_argument("--shrinkage_k", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_jobs", type=int, default=-1)
    return p


def make_forest(params: Dict[str, Any], n_estimators: int, seed: int, n_jobs: int) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_features=params["max_features"],
        min_samples_leaf=params["min_samples_leaf"],
        random_state=seed,
        n_jobs=n_jobs,
    )


def grouped_cv(
    train: pd.DataFrame,
    grid: Dict[str, List[Any]],
    n_estimators: int,
    cv_folds: int,
    shrinkage_k: float,
    seed: int,
    n_jobs: int,
) -> Tuple[List[Dict[str, Any]], Dict[int, np.ndarray]]:
    """Group-aware CV over the grid. Returns per-combo results and OOF preds."""
    groups = train["group_key"].to_numpy()
    folds = list(_group_kfold(cv_folds, seed).split(train, groups=groups))
    combos = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    results, oof_by_combo = [], {}
    y = train["log_price"].to_numpy()
    for combo_id, params in enumerate(combos):
        oof = np.full(len(train), np.nan)
        fold_scores = []
        start = time.time()
        for fit_idx, held_idx in folds:
            inner_train, inner_held = train.iloc[fit_idx], train.iloc[held_idx]
            builder = StructuralFeatureBuilder(shrinkage_k=shrinkage_k)
            x_fit = builder.fit_transform(inner_train, seed=seed)
            forest = make_forest(params, n_estimators, seed, n_jobs).fit(x_fit, y[fit_idx])
            oof[held_idx] = forest.predict(builder.transform(inner_held))
            fold_scores.append(rmse_log(y[held_idx], oof[held_idx]))
        results.append({
            "combo_id": combo_id,
            **params,
            "cv_rmse_log_mean": float(np.mean(fold_scores)),
            "cv_rmse_log_std": float(np.std(fold_scores)),
            "fold_rmse_log": [float(s) for s in fold_scores],
            "seconds": round(time.time() - start, 1),
        })
        oof_by_combo[combo_id] = oof
        print(f"  combo {combo_id}: {params} -> CV RMSE(log) "
              f"{results[-1]['cv_rmse_log_mean']:.4f} ± {results[-1]['cv_rmse_log_std']:.4f}")
    return results, oof_by_combo


def run(args: argparse.Namespace) -> Dict[str, Any]:
    utf8_console()
    out_dir = ensure_dir(args.output_dir)
    images_dir = None if args.no_image_check else args.images_dir
    frame = assign_split(load_structural_frame(args.csv_path, images_dir), load_split(args.split_file))
    frame = apply_group_manifest(frame, args.split_file)
    counts = split_summary(frame)
    print(f"Split counts: {counts}")
    matches_member_a = check_member_a_counts(counts)

    train = frame[frame["split"] == "train"].reset_index(drop=True)
    held = frame[frame["split"] != "train"].reset_index(drop=True)

    print(f"Grouped {args.cv_folds}-fold CV on train ({len(train)} rows, "
          f"{train['group_key'].nunique()} property groups)")
    cv_results, oof_by_combo = grouped_cv(
        train, GRIDS[args.grid], args.n_estimators, args.cv_folds, args.shrinkage_k, args.seed, args.n_jobs,
    )
    best = min(cv_results, key=lambda r: r["cv_rmse_log_mean"])
    best_params = {k: best[k] for k in GRIDS[args.grid]}
    print(f"Selected by CV RMSE(log): {best_params}")

    # Final fit on all train rows (cross-fitted location features for train).
    builder = StructuralFeatureBuilder(shrinkage_k=args.shrinkage_k)
    x_train = builder.fit_transform(train, seed=args.seed)
    forest = make_forest(best_params, args.n_estimators, args.seed, args.n_jobs)
    forest.fit(x_train, train["log_price"].to_numpy())
    x_held = builder.transform(held)
    held_pred = forest.predict(x_held)

    # Predictions table: train rows carry their honest OOF CV prediction.
    train_out = train.assign(rf_log_price=oof_by_combo[best["combo_id"]], rf_source="train_group_cv_oof")
    held_out = held.assign(rf_log_price=held_pred, rf_source="final_model")
    keep = ["image_id", "split", "group_key", "city", "bed", "bath", "sqft", "price", "log_price",
            "rf_log_price", "rf_source"]
    predictions = pd.concat([train_out, held_out], ignore_index=True)
    predictions = predictions.join(
        pd.concat([x_train, x_held], ignore_index=True)[["city_log_count"]]
    )[keep + ["city_log_count"]]
    pred_path = os.path.join(out_dir, "structural_predictions.csv")
    predictions.to_csv(pred_path, index=False)

    # Metrics: train OOF CV and validation. Test is intentionally NOT scored.
    val_mask = held["split"] == "val"
    train_median = float(np.median(train["log_price"]))
    metrics = {
        "train_group_cv_oof": regression_metrics(train["log_price"], train_out["rf_log_price"]),
        "val_random_forest": regression_metrics(held.loc[val_mask, "log_price"], held_pred[val_mask.to_numpy()]),
        "val_train_median_baseline": regression_metrics(
            held.loc[val_mask, "log_price"], np.full(int(val_mask.sum()), train_median)
        ),
    }
    print(f"Validation RF: MAE ${metrics['val_random_forest']['mae']:,.0f} | "
          f"MAPE {metrics['val_random_forest']['mape']:.1%} | R² {metrics['val_random_forest']['r2']:.3f} | "
          f"RMSE(log) {metrics['val_random_forest']['rmse_log']:.4f}")

    # Importance: impurity (train) and permutation on validation (honest).
    perm = permutation_importance(
        forest, x_held[val_mask.to_numpy()], held.loc[val_mask, "log_price"],
        n_repeats=10, random_state=args.seed, n_jobs=args.n_jobs, scoring="neg_root_mean_squared_error",
    )
    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "impurity_importance": forest.feature_importances_,
        "val_permutation_rmse_log_increase": perm.importances_mean,
        "val_permutation_std": perm.importances_std,
    }).sort_values("val_permutation_rmse_log_increase", ascending=False)
    importance.to_csv(os.path.join(out_dir, "feature_importance.csv"), index=False)

    joblib.dump({"builder": builder, "forest": forest, "params": best_params},
                os.path.join(out_dir, "structural_rf.joblib"))
    summary = {
        "task": "task1_structural_random_forest",
        "target": "log(price)",
        "split_file": os.path.abspath(args.split_file),
        "split_file_sha256": sha256_file(args.split_file),
        "split_counts": counts,
        "matches_member_a_counts": matches_member_a,
        "n_property_groups_train": int(train["group_key"].nunique()),
        "feature_builder": builder.to_dict(),
        "grid": args.grid,
        "n_estimators": args.n_estimators,
        "cv_folds": args.cv_folds,
        "seed": args.seed,
        "cv_results": cv_results,
        "selected_params": best_params,
        "train_median_log_price": train_median,
        "metrics": metrics,
        "test_scored": False,
        "predictions_sha256": sha256_file(pred_path),
    }
    dump_json(os.path.join(out_dir, "structural_metrics.json"), summary)
    print(f"Wrote {pred_path} and structural_metrics.json")
    return summary


def main(argv=None) -> Dict[str, Any]:
    utf8_console()
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
