"""Price valuation (Oussama Hamdaoui) — Task 3: Linear Regression for the FINAL market price.

    python src/price_valuation/price_regression.py

Combines the structural estimate from the Random Forest (Task 1) with Member
A's visual-condition features (Task 2) in a transparent linear model:

    log(price) = b0 + b1 * rf_log_price + b2 * condition_score            (combined_lr)
    log(price) = b0 + b1 * rf_log_price + b2 * p_low + b3 * p_high        (combined_probs_lr)

``condition_score = 0.5 + 0.5*(p_high - p_low)`` is an exact linear function
of the probabilities, so it is never put in the same model as ``p_low`` and
``p_high`` (perfect collinearity).

Why the regression is fitted on the VALIDATION partition (default
``--fit_split val``): this is the stacking / blending set-up. On validation
rows BOTH inputs are genuinely out-of-sample — the Random Forest was fitted on
train only, and Member A's e0 CNN never trained on val images. On train rows
the e0 scores are in-sample (the CNN saw those photos), so a regression fitted
there would over-trust the visual feature. ``--fit_split train_oof`` is the
alternative when group-aware OOF CNN scores for train rows exist (Task 2
``--oof_csv``); then RF OOF predictions + OOF visual scores are used.

Ablations fitted the same way, on the same rows:
  structural_lr  [rf_log_price]           — recalibrated structural model only
  visual_lr      [condition_score]        — image only
The final model is chosen among the two COMBINED variants by group-aware
5-fold CV on the fitting rows. The test partition is not read here.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.price_valuation.data import DEFAULT_OUTPUT_ROOT, dump_json, ensure_dir, require_columns, sha256_file, utf8_console  # noqa: E402
from src.price_valuation.features import _group_kfold  # noqa: E402
from src.price_valuation.metrics import regression_metrics, rmse_log  # noqa: E402

VARIANTS: Dict[str, List[str]] = {
    "structural_lr": ["rf_log_price"],
    "visual_lr": ["condition_score"],
    "combined_lr": ["rf_log_price", "condition_score"],
    "combined_probs_lr": ["rf_log_price", "p_low", "p_high"],
}
COMBINED_VARIANTS = ("combined_lr", "combined_probs_lr")
VISUAL_COLUMNS = ["condition_score", "p_low", "p_average", "p_high", "label", "confidence"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structural_dir", default=os.path.join(DEFAULT_OUTPUT_ROOT, "structural"))
    p.add_argument("--visual_dir", default=os.path.join(DEFAULT_OUTPUT_ROOT, "visual"))
    p.add_argument("--output_dir", default=os.path.join(DEFAULT_OUTPUT_ROOT, "price_model"))
    p.add_argument("--fit_split", choices=["val", "train_oof"], default="val")
    p.add_argument("--cv_folds", type=int, default=5)
    p.add_argument("--n_boot", type=int, default=1000, help="Group bootstrap draws for coefficient CIs.")
    p.add_argument("--seed", type=int, default=42)
    return p


def load_valuation_frame(structural_dir: str, visual_dir: str) -> pd.DataFrame:
    """Join RF predictions with CNN scores on image_id (Task 2 integration)."""
    structural = pd.read_csv(os.path.join(structural_dir, "structural_predictions.csv"), dtype={"image_id": str})
    visual = pd.read_csv(os.path.join(visual_dir, "visual_scores.csv"), dtype={"image_id": str})
    require_columns(structural, ["image_id", "split", "group_key", "log_price", "rf_log_price"], "structural_predictions.csv")
    require_columns(visual, ["image_id", "split", "visual_source"] + VISUAL_COLUMNS, "visual_scores.csv")
    if visual["image_id"].duplicated().any():
        raise ValueError("visual_scores.csv has duplicate image_id rows.")
    merged = structural.merge(
        visual[["image_id", "split", "visual_source"] + VISUAL_COLUMNS],
        on="image_id", how="left", suffixes=("", "_visual"), validate="one_to_one",
    )
    scored = merged["condition_score"].notna()
    mismatch = scored & (merged["split"] != merged["split_visual"])
    if mismatch.any():
        raise ValueError(f"{int(mismatch.sum())} rows have a different split in the visual file.")
    return merged.drop(columns=["split_visual"])


def fitting_rows(frame: pd.DataFrame, fit_split: str) -> pd.DataFrame:
    if fit_split == "val":
        rows = frame[frame["split"] == "val"]
        bad = rows["visual_source"] != "e0_final_checkpoint_heldout"
    else:
        rows = frame[frame["split"] == "train"]
        bad = rows["visual_source"] != "group_aware_oof"
        if (rows["rf_source"] != "train_group_cv_oof").any():
            raise ValueError("train_oof mode needs out-of-fold RF predictions for every train row.")
    if rows["condition_score"].isna().any():
        raise ValueError(f"{int(rows['condition_score'].isna().sum())} fitting rows have no visual score.")
    if bad.any():
        raise ValueError(
            f"{int(bad.sum())} fitting rows use visual scores from a non-honest source "
            f"(expected {'e0 held-out' if fit_split == 'val' else 'group-aware OOF'})."
        )
    return rows.reset_index(drop=True)


def grouped_cv_variant(rows: pd.DataFrame, columns: List[str], folds) -> Dict[str, Any]:
    y = rows["log_price"].to_numpy()
    x = rows[columns].to_numpy(float)
    oof = np.empty(len(rows))
    scores = []
    for fit_idx, held_idx in folds:
        model = LinearRegression().fit(x[fit_idx], y[fit_idx])
        oof[held_idx] = model.predict(x[held_idx])
        scores.append(rmse_log(y[held_idx], oof[held_idx]))
    return {
        "cv_rmse_log_mean": float(np.mean(scores)),
        "cv_rmse_log_std": float(np.std(scores)),
        "fold_rmse_log": [float(s) for s in scores],
        "cv_oof_metrics": regression_metrics(y, oof),
    }


def coefficient_table(rows: pd.DataFrame, columns: List[str], n_boot: int, seed: int) -> List[Dict[str, Any]]:
    """Point estimates + group-bootstrap 95 % CIs (resampling property groups)."""
    y = rows["log_price"].to_numpy()
    x = rows[columns].to_numpy(float)
    model = LinearRegression().fit(x, y)
    codes = pd.factorize(rows["group_key"])[0]
    members = [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, len(columns) + 1))
    for i in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        boot = LinearRegression().fit(x[idx], y[idx])
        draws[i] = np.r_[boot.intercept_, boot.coef_]
    names = ["intercept"] + columns
    estimates = np.r_[model.intercept_, model.coef_]
    table = []
    for j, name in enumerate(names):
        lo, hi = np.percentile(draws[:, j], [2.5, 97.5])
        entry = {"term": name, "coef": float(estimates[j]), "ci95_low": float(lo), "ci95_high": float(hi),
                 "ci_excludes_zero": bool(lo > 0 or hi < 0)}
        if name in ("condition_score", "p_low", "p_high"):
            # +0.1 change in the visual feature -> multiplicative price change.
            entry["price_change_per_+0.1"] = float(np.exp(0.1 * estimates[j]) - 1.0)
        table.append(entry)
    return table


def run(args: argparse.Namespace) -> Dict[str, Any]:
    utf8_console()
    out_dir = ensure_dir(args.output_dir)
    frame = load_valuation_frame(args.structural_dir, args.visual_dir)
    rows = fitting_rows(frame, args.fit_split)
    print(f"Fitting Linear Regression on {len(rows)} '{args.fit_split}' rows "
          f"({rows['group_key'].nunique()} property groups)")
    folds = list(_group_kfold(args.cv_folds, args.seed).split(rows, groups=rows["group_key"].to_numpy()))

    cv = {}
    for name, columns in VARIANTS.items():
        cv[name] = {"features": columns, **grouped_cv_variant(rows, columns, folds)}
        print(f"  {name:18s} CV RMSE(log) {cv[name]['cv_rmse_log_mean']:.4f} ± {cv[name]['cv_rmse_log_std']:.4f}"
              f" | CV MAPE {cv[name]['cv_oof_metrics']['mape']:.1%}")
    selected = min(COMBINED_VARIANTS, key=lambda n: cv[n]["cv_rmse_log_mean"])
    print(f"Selected final price model (by CV on fitting rows): {selected}")

    models, coefficients = {}, {}
    for name, columns in VARIANTS.items():
        models[name] = LinearRegression().fit(rows[columns].to_numpy(float), rows["log_price"].to_numpy())
        coefficients[name] = coefficient_table(rows, columns, args.n_boot, args.seed)
    joblib.dump({"models": models, "variants": VARIANTS, "selected": selected, "fit_split": args.fit_split},
                os.path.join(out_dir, "price_models.joblib"))

    pd.DataFrame(
        [{"variant": n, **c} for n, table in coefficients.items() for c in table]
    ).to_csv(os.path.join(out_dir, "coefficients.csv"), index=False)

    gain = cv["structural_lr"]["cv_rmse_log_mean"] - cv[selected]["cv_rmse_log_mean"]
    summary = {
        "task": "task3_final_linear_regression",
        "target": "log(price)",
        "fit_split": args.fit_split,
        "n_fit_rows": int(len(rows)),
        "n_fit_groups": int(rows["group_key"].nunique()),
        "variants": VARIANTS,
        "cv_folds": args.cv_folds,
        "cv": cv,
        "selected": selected,
        "selection_rule": "lowest grouped-CV RMSE(log) among combined variants; test not used",
        "cv_rmse_log_gain_vs_structural_lr": float(gain),
        "coefficients": coefficients,
        "inputs_sha256": {
            "structural_predictions.csv": sha256_file(os.path.join(args.structural_dir, "structural_predictions.csv")),
            "visual_scores.csv": sha256_file(os.path.join(args.visual_dir, "visual_scores.csv")),
        },
        "test_scored": False,
    }
    dump_json(os.path.join(out_dir, "price_model_summary.json"), summary)
    sel_coef = {c["term"]: c for c in coefficients[selected]}
    if "condition_score" in sel_coef:
        c = sel_coef["condition_score"]
        print(f"condition_score coef {c['coef']:+.4f} (95% CI {c['ci95_low']:+.4f}..{c['ci95_high']:+.4f}) "
              f"-> {c['price_change_per_+0.1']:+.2%} price per +0.1 score")
    print(f"Wrote price_models.joblib, coefficients.csv, price_model_summary.json to {out_dir}")
    return summary


def main(argv=None) -> Dict[str, Any]:
    utf8_console()
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
