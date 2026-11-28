"""Price valuation (Oussama Hamdaoui) — price-error metrics and paired bootstrap comparison (torch-free).

All models predict ``log(price)``. Metrics are reported in two spaces:

  * dollar space (``exp`` of the log prediction, i.e. a median-type estimate):
    MAE, RMSE, R², MAPE, median absolute percentage error, and the share of
    homes predicted within ±10 % / ±20 % of the listed price;
  * log space: RMSE and R² of ``log(price)``. A log error of 0.10 is roughly a
    10 % price error, which makes this the natural scale for model selection.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd


def regression_metrics(y_log_true: Sequence[float], y_log_pred: Sequence[float]) -> Dict[str, float]:
    y_log_true = np.asarray(y_log_true, dtype=float)
    y_log_pred = np.asarray(y_log_pred, dtype=float)
    if y_log_true.shape != y_log_pred.shape or y_log_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and of equal length.")
    if not (np.isfinite(y_log_true).all() and np.isfinite(y_log_pred).all()):
        raise ValueError("Non-finite values in y_true or y_pred.")
    price = np.exp(y_log_true)
    pred = np.exp(y_log_pred)
    abs_err = np.abs(pred - price)
    ape = abs_err / price
    log_res = y_log_pred - y_log_true
    return {
        "n": int(price.size),
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt(np.mean((pred - price) ** 2))),
        "r2": _r2(price, pred),
        "mape": float(ape.mean()),
        "median_ape": float(np.median(ape)),
        "within_10pct": float(np.mean(ape <= 0.10)),
        "within_20pct": float(np.mean(ape <= 0.20)),
        "rmse_log": float(np.sqrt(np.mean(log_res ** 2))),
        "r2_log": _r2(y_log_true, y_log_pred),
    }


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot == 0:
        return float("nan")
    return float(1.0 - np.sum((y - p) ** 2) / ss_tot)


def rmse_log(y_log_true, y_log_pred) -> float:
    diff = np.asarray(y_log_pred, float) - np.asarray(y_log_true, float)
    return float(np.sqrt(np.mean(diff ** 2)))


_LOSSES: Dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    # per-row losses whose mean is the metric (RMSE is sqrt of a mean, handled below)
    "mae": lambda y, p: np.abs(np.exp(p) - np.exp(y)),
    "mape": lambda y, p: np.abs(np.exp(p) - np.exp(y)) / np.exp(y),
    "mse_log": lambda y, p: (p - y) ** 2,
}


def paired_bootstrap(
    y_log_true: Sequence[float],
    pred_a: Sequence[float],
    pred_b: Sequence[float],
    groups: Optional[Sequence[str]] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Bootstrap the difference ``metric(B) - metric(A)`` on the SAME rows.

    Negative differences mean B has lower error than A. Resampling is done at
    the property-group level when ``groups`` is given, so duplicate listings of
    one address do not shrink the confidence interval artificially.
    Returns, per metric, the observed difference, a 95 % percentile CI and the
    fraction of resamples in which B was better.
    """
    y = np.asarray(y_log_true, float)
    a = np.asarray(pred_a, float)
    b = np.asarray(pred_b, float)
    if not (y.shape == a.shape == b.shape):
        raise ValueError("Inputs must have equal length.")
    if groups is None:
        codes = np.arange(y.size)
    else:
        codes = pd.factorize(pd.Series(list(groups)))[0]
    n_groups = int(codes.max()) + 1
    members = [np.flatnonzero(codes == g) for g in range(n_groups)]
    rng = np.random.default_rng(seed)

    loss_a = {name: fn(y, a) for name, fn in _LOSSES.items()}
    loss_b = {name: fn(y, b) for name, fn in _LOSSES.items()}

    def summarize(name: str, values_a: np.ndarray, values_b: np.ndarray) -> float:
        if name == "mse_log":
            return float(np.sqrt(values_b.mean()) - np.sqrt(values_a.mean()))
        return float(values_b.mean() - values_a.mean())

    observed = {name: summarize(name, loss_a[name], loss_b[name]) for name in _LOSSES}
    samples = {name: np.empty(n_boot) for name in _LOSSES}
    for i in range(n_boot):
        picked = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([members[g] for g in picked])
        for name in _LOSSES:
            samples[name][i] = summarize(name, loss_a[name][idx], loss_b[name][idx])

    out: Dict[str, Dict[str, float]] = {}
    for name in _LOSSES:
        label = "rmse_log" if name == "mse_log" else name
        lo, hi = np.percentile(samples[name], [2.5, 97.5])
        out[label] = {
            "observed_diff_b_minus_a": observed[name],
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "p_b_better": float(np.mean(samples[name] < 0)),
        }
    out["_meta"] = {"n_boot": int(n_boot), "n_groups": n_groups, "seed": int(seed)}  # type: ignore[assignment]
    return out


def subgroup_metrics(frame: pd.DataFrame, by: str, pred_col: str, y_col: str = "log_price") -> pd.DataFrame:
    """Per-subgroup metrics (rows with fewer than 20 samples are dropped)."""
    rows = []
    for key, group in frame.groupby(by, observed=True):
        if len(group) < 20:
            continue
        metrics = regression_metrics(group[y_col], group[pred_col])
        rows.append({by: str(key), **metrics})
    return pd.DataFrame(rows)
