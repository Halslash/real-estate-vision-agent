"""Price valuation (Oussama Hamdaoui) — Task 4: ONE-TIME evaluation of the price predictions on test.

    python src/price_valuation/price_evaluate.py

Scores every model on the sealed test partition exactly once and writes an
evaluation gate. All choices (RF hyper-parameters, the LR variant) were made
before this script runs; nothing here is tuned. A second run refuses unless
``--allow_reevaluation`` is passed, and the gate then records that the test set
has been looked at more than once.

Compared on the same test rows:
  train_median        constant: median train price (sanity floor)
  rf_structural       Task 1 Random Forest, structural features only
  structural_lr       LR on [rf_log_price]              (no image information)
  visual_lr           LR on [condition_score]           (image only)
  combined_lr         LR on [rf_log_price, condition_score]
  combined_probs_lr   LR on [rf_log_price, p_low, p_high]

The key question — does the CNN add information? — is answered by a paired,
property-group bootstrap of the selected combined model against structural_lr
(same rows, same fitting set, only the visual feature differs).

Outputs: test_metrics.csv/json, bootstrap_comparison.json, subgroup_metrics.csv,
test_predictions.csv, figures/*.png, evaluation_report.md, price_evaluation_gate.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import os
import sys
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.price_valuation.price_regression import VARIANTS, load_valuation_frame  # noqa: E402
from src.price_valuation.data import DEFAULT_OUTPUT_ROOT, dump_json, ensure_dir, load_json, sha256_file, utf8_console  # noqa: E402
from src.price_valuation.metrics import paired_bootstrap, regression_metrics, subgroup_metrics  # noqa: E402

GATE_NAME = "price_evaluation_gate.json"
HEADLINE = ["mae", "rmse", "r2", "mape", "median_ape", "within_10pct", "within_20pct", "rmse_log", "r2_log"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structural_dir", default=os.path.join(DEFAULT_OUTPUT_ROOT, "structural"))
    p.add_argument("--visual_dir", default=os.path.join(DEFAULT_OUTPUT_ROOT, "visual"))
    p.add_argument("--price_model_dir", default=os.path.join(DEFAULT_OUTPUT_ROOT, "price_model"))
    p.add_argument("--output_dir", default=os.path.join(DEFAULT_OUTPUT_ROOT, "evaluation"))
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--allow_reevaluation", action="store_true",
                   help="Re-run on an already-inspected test set (recorded in the gate).")
    p.add_argument("--no_figures", action="store_true")
    return p


def predict_all(test: pd.DataFrame, bundle: Dict[str, Any], train_median: float) -> pd.DataFrame:
    preds = pd.DataFrame({"image_id": test["image_id"]})
    preds["train_median"] = train_median
    preds["rf_structural"] = test["rf_log_price"].to_numpy()
    for name, columns in VARIANTS.items():
        preds[name] = bundle["models"][name].predict(test[columns].to_numpy(float))
    return preds


def _figures(test: pd.DataFrame, preds: pd.DataFrame, selected: str, structural_dir: str,
             price_model_dir: str, fig_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ensure_dir(fig_dir)
    price = test["price"].to_numpy()
    sel = np.exp(preds[selected].to_numpy())

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(price, sel, s=6, alpha=0.35)
    lo, hi = min(price.min(), sel.min()), max(price.max(), sel.max())
    ax.plot([lo, hi], [lo, hi], color="black", lw=1)
    ax.set(xscale="log", yscale="log", xlabel="Actual price (USD)", ylabel="Predicted price (USD)",
           title=f"Test set — {selected}")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "pred_vs_actual.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for name in ("structural_lr", selected):
        ax.hist(preds[name] - test["log_price"].to_numpy(), bins=60, alpha=0.5, label=name)
    ax.axvline(0, color="black", lw=1)
    ax.set(xlabel="log(predicted) − log(actual)", ylabel="Count", title="Test residuals")
    ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "residuals.png"), dpi=150); plt.close(fig)

    buckets = pd.qcut(test["price"], 5)
    ape = pd.DataFrame({
        name: np.abs(np.exp(preds[name].to_numpy()) - price) / price
        for name in ("rf_structural", "structural_lr", "visual_lr", selected)
    })
    table = ape.groupby(buckets.to_numpy(), observed=True).median()
    fig, ax = plt.subplots(figsize=(8, 4))
    table.plot.bar(ax=ax)
    ax.set(xlabel="Actual price quintile", ylabel="Median absolute % error", title="Error by price level (test)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xticklabels([f"Q{i + 1}" for i in range(len(table))], rotation=0)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "error_by_price_quintile.png"), dpi=150); plt.close(fig)

    imp_path = os.path.join(structural_dir, "feature_importance.csv")
    if os.path.isfile(imp_path):
        imp = pd.read_csv(imp_path).sort_values("val_permutation_rmse_log_increase")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(imp["feature"], imp["val_permutation_rmse_log_increase"], xerr=imp["val_permutation_std"])
        ax.set(xlabel="Increase in validation RMSE(log) when permuted", title="Random Forest feature importance")
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "rf_feature_importance.png"), dpi=150); plt.close(fig)

    coef_path = os.path.join(price_model_dir, "coefficients.csv")
    if os.path.isfile(coef_path):
        coef = pd.read_csv(coef_path)
        coef = coef[(coef["variant"] == selected) & (coef["term"] != "intercept")]
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.errorbar(coef["coef"], coef["term"],
                    xerr=[coef["coef"] - coef["ci95_low"], coef["ci95_high"] - coef["coef"]], fmt="o")
        ax.axvline(0, color="black", lw=1)
        ax.set(xlabel="Coefficient on log(price) (95% group-bootstrap CI)", title=f"{selected} coefficients")
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "lr_coefficients.png"), dpi=150); plt.close(fig)


def _report(metrics: pd.DataFrame, boot: Dict[str, Any], selected: str, summary: Dict[str, Any],
            n_test: int, groups: int) -> str:
    def fmt(row: pd.Series) -> str:
        return (f"| `{row['model']}` | ${row['mae']:,.0f} | ${row['rmse']:,.0f} | {row['r2']:.3f} | "
                f"{row['mape']:.1%} | {row['median_ape']:.1%} | {row['within_10pct']:.1%} | "
                f"{row['within_20pct']:.1%} | {row['rmse_log']:.4f} |")

    lines = [
        "# Price valuation — one-time test evaluation",
        "",
        f"Test rows: **{n_test}** ({groups} property groups). Selected final model: **`{selected}`** "
        "(chosen by grouped CV on the fitting rows, before this evaluation).",
        "",
        "| Model | MAE | RMSE | R² | MAPE | Median APE | ±10 % | ±20 % | RMSE(log) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *[fmt(r) for _, r in metrics.iterrows()],
        "",
        f"## Does the CNN help? `{selected}` vs `structural_lr` (paired group bootstrap)",
        "",
        "| Metric | Δ (combined − structural) | 95 % CI | P(combined better) |",
        "|---|---:|---:|---:|",
    ]
    for key, label, scale in (("mae", "MAE (USD)", 1), ("mape", "MAPE", 100), ("rmse_log", "RMSE(log)", 1)):
        b = boot["selected_vs_structural_lr"][key]
        unit = "pp" if key == "mape" else ""
        lines.append(f"| {label} | {b['observed_diff_b_minus_a'] * scale:+,.4g}{unit} | "
                     f"[{b['ci95_low'] * scale:+,.4g}, {b['ci95_high'] * scale:+,.4g}]{unit} | {b['p_b_better']:.1%} |")
    coef = {c["term"]: c for c in summary["coefficients"][selected]}
    lines += ["", "## Final regression coefficients (fitted on the validation partition)", "",
              "| Term | Coef | 95 % CI | Price change per +0.1 |", "|---|---:|---:|---:|"]
    for term, c in coef.items():
        change = f"{c['price_change_per_+0.1']:+.2%}" if "price_change_per_+0.1" in c else "—"
        lines.append(f"| `{term}` | {c['coef']:+.4f} | [{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}] | {change} |")
    lines += ["", "Negative Δ = lower error with the visual feature. Prices are `exp` of log predictions "
              "(median-type estimates). The visual score is a market-derived proxy, not a verified "
              "physical-condition grade (see `docs/MODEL_CARD.md`)."]
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> Dict[str, Any]:
    utf8_console()
    out_dir = ensure_dir(args.output_dir)
    gate_path = os.path.join(out_dir, GATE_NAME)
    previous = load_json(gate_path) if os.path.isfile(gate_path) else None
    if previous and not args.allow_reevaluation:
        raise FileExistsError(
            f"{gate_path} exists: the test set was already evaluated on {previous.get('evaluated_at')}. "
            "Refusing to look at it again (pass --allow_reevaluation to override; it will be recorded)."
        )

    structural_summary = load_json(os.path.join(args.structural_dir, "structural_metrics.json"))
    price_summary = load_json(os.path.join(args.price_model_dir, "price_model_summary.json"))
    bundle = joblib.load(os.path.join(args.price_model_dir, "price_models.joblib"))
    selected = bundle["selected"]

    frame = load_valuation_frame(args.structural_dir, args.visual_dir)
    test = frame[frame["split"] == "test"].reset_index(drop=True)
    if test.empty:
        raise ValueError("No test rows found.")
    if test["condition_score"].isna().any():
        raise ValueError(f"{int(test['condition_score'].isna().sum())} test rows have no visual score.")
    if (test["visual_source"] != "e0_final_checkpoint_heldout").any():
        raise ValueError("Test visual scores must come from the verified held-out e0 scoring (Task 2).")
    if bundle["fit_split"] == "val" and (frame.loc[frame["split"] == "val", "image_id"].isin(test["image_id"])).any():
        raise AssertionError("Validation and test rows overlap.")

    # Seal BEFORE any test metric is computed: if anything below crashes, the
    # look at the test set is still recorded (status stays "started").
    gate = {
        "evaluated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "status": "started",
        "evaluation_count": (previous or {}).get("evaluation_count", 0) + 1,
        "reevaluation": bool(previous),
        "previous_status": (previous or {}).get("status"),
        "selected_model": selected,
        "n_test_rows": int(len(test)),
        "inputs_sha256": {
            "structural_predictions.csv": sha256_file(os.path.join(args.structural_dir, "structural_predictions.csv")),
            "visual_scores.csv": sha256_file(os.path.join(args.visual_dir, "visual_scores.csv")),
            "price_models.joblib": sha256_file(os.path.join(args.price_model_dir, "price_models.joblib")),
        },
    }
    dump_json(gate_path, gate)

    preds = predict_all(test, bundle, structural_summary["train_median_log_price"])
    models = ["train_median", "rf_structural", "structural_lr", "visual_lr", "combined_lr", "combined_probs_lr"]
    metrics = pd.DataFrame([{"model": m, **regression_metrics(test["log_price"], preds[m])} for m in models])
    metrics["selected"] = metrics["model"] == selected
    metrics.to_csv(os.path.join(out_dir, "test_metrics.csv"), index=False)

    groups = test["group_key"].to_numpy()
    y = test["log_price"].to_numpy()
    boot = {
        "selected_vs_structural_lr": paired_bootstrap(y, preds["structural_lr"], preds[selected], groups, args.n_boot, args.seed),
        "selected_vs_rf_structural": paired_bootstrap(y, preds["rf_structural"], preds[selected], groups, args.n_boot, args.seed),
        "selected_vs_visual_lr": paired_bootstrap(y, preds["visual_lr"], preds[selected], groups, args.n_boot, args.seed),
    }
    dump_json(os.path.join(out_dir, "bootstrap_comparison.json"), boot)

    # Subgroups: price quintile, CNN label, city support (train listings in the city).
    sub = test.assign(**{f"pred_{m}": preds[m] for m in ("structural_lr", selected)})
    sub["price_quintile"] = pd.qcut(sub["price"], 5, labels=[f"Q{i}" for i in range(1, 6)])
    sub["city_support"] = pd.cut(np.rint(np.expm1(sub["city_log_count"])), [-1, 9, 49, 199, np.inf],
                                 labels=["<10", "10-49", "50-199", "200+"])
    frames = []
    for by in ("price_quintile", "label", "city_support"):
        for m in ("structural_lr", selected):
            part = subgroup_metrics(sub, by, f"pred_{m}")
            if not part.empty:
                frames.append(part.rename(columns={by: "subgroup_value"}).assign(subgroup=by, model=m))
    subgroups = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    subgroups.to_csv(os.path.join(out_dir, "subgroup_metrics.csv"), index=False)

    out_preds = test[["image_id", "group_key", "city", "price", "condition_score", "label"]].copy()
    for m in models:
        out_preds[f"pred_price_{m}"] = np.exp(preds[m])
    out_preds.to_csv(os.path.join(out_dir, "test_predictions.csv"), index=False)

    if not args.no_figures:
        _figures(test, preds, selected, args.structural_dir, args.price_model_dir, os.path.join(out_dir, "figures"))

    report = _report(metrics, boot, selected, price_summary, len(test), int(test["group_key"].nunique()))
    with open(os.path.join(out_dir, "evaluation_report.md"), "w", encoding="utf-8") as handle:
        handle.write(report)

    gate.update(
        status="completed",
        completed_at=_dt.datetime.now(_dt.timezone.utc).isoformat(),
        selected_test_metrics=metrics.loc[metrics["selected"]].drop(columns="selected").iloc[0].to_dict(),
    )
    dump_json(gate_path, gate)
    dump_json(os.path.join(out_dir, "test_metrics.json"), {"selected": selected, "metrics": metrics.to_dict("records")})
    print(metrics[["model"] + HEADLINE].to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    print(report.split("## Final")[0])
    print(f"Wrote evaluation to {out_dir}")
    return gate


def main(argv=None) -> Dict[str, Any]:
    utf8_console()
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
