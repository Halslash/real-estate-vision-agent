"""Price valuation (Oussama Hamdaoui) — structural feature engineering (torch-free, leakage-aware).

Structural features describe the house itself and its location:

    bed, bath, sqft              raw attributes (bed/bath imputed with TRAIN medians)
    sqft_per_bed, bath_per_bed   layout ratios
    rooms                        bed + bath
    city_log_pps                 location premium: shrunken city mean of log(price/sqft)
    city_log_price               shrunken city mean of log(price)
    city_log_count               log(1 + number of TRAIN listings in the city)

Location is the only feature that uses the price target, so it is the leakage
hot spot. Two rules are enforced here:

  1. statistics are fitted on TRAIN rows only and simply looked up for val/test
     (an unseen city falls back to the global train value);
  2. TRAIN rows get CROSS-FITTED (out-of-fold) city statistics with group-aware
     folds, so a row's own price — or a duplicate listing of the same address —
     never feeds its own location feature. Without this the Random Forest would
     learn an in-sample target encoding that does not exist at prediction time.

Shrinkage (pseudo-count ``k``) pulls small cities toward the global mean, the
same idea as Member A's shrunken city medians (K=10).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

FEATURE_COLUMNS: List[str] = [
    "bed",
    "bath",
    "sqft",
    "sqft_per_bed",
    "bath_per_bed",
    "rooms",
    "city_log_pps",
    "city_log_price",
    "city_log_count",
]
UNKNOWN_CITY = "__unknown_city__"


class CityEncoder:
    """Shrunken per-city target statistics fitted on one training frame."""

    def __init__(self, shrinkage_k: float = 10.0) -> None:
        if shrinkage_k < 0:
            raise ValueError("shrinkage_k must be non-negative.")
        self.shrinkage_k = float(shrinkage_k)
        self.global_log_pps: Optional[float] = None
        self.global_log_price: Optional[float] = None
        self.table: Dict[str, Dict[str, float]] = {}

    def fit(self, frame: pd.DataFrame) -> "CityEncoder":
        if frame.empty:
            raise ValueError("Cannot fit CityEncoder on an empty frame.")
        log_pps = np.log(frame["price"].to_numpy(float) / frame["sqft"].to_numpy(float))
        log_price = np.log(frame["price"].to_numpy(float))
        self.global_log_pps = float(np.mean(log_pps))
        self.global_log_price = float(np.mean(log_price))
        work = pd.DataFrame({
            "city": frame["city"].fillna(UNKNOWN_CITY).astype(str).to_numpy(),
            "log_pps": log_pps,
            "log_price": log_price,
        })
        k = self.shrinkage_k
        self.table = {}
        for city, group in work.groupby("city"):
            n = float(len(group))
            self.table[str(city)] = {
                "n": n,
                "log_pps": (group["log_pps"].sum() + k * self.global_log_pps) / (n + k),
                "log_price": (group["log_price"].sum() + k * self.global_log_price) / (n + k),
            }
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.global_log_pps is None:
            raise RuntimeError("CityEncoder is not fitted.")
        cities = frame["city"].fillna(UNKNOWN_CITY).astype(str)
        default = {"n": 0.0, "log_pps": self.global_log_pps, "log_price": self.global_log_price}
        stats = [self.table.get(c, default) for c in cities]
        return pd.DataFrame(
            {
                "city_log_pps": [s["log_pps"] for s in stats],
                "city_log_price": [s["log_price"] for s in stats],
                "city_log_count": [np.log1p(s["n"]) for s in stats],
            },
            index=frame.index,
        )


class StructuralFeatureBuilder:
    """Fit-on-train / transform-anywhere builder for ``FEATURE_COLUMNS``."""

    def __init__(self, shrinkage_k: float = 10.0, n_cross_fit_folds: int = 5) -> None:
        self.shrinkage_k = float(shrinkage_k)
        self.n_cross_fit_folds = int(n_cross_fit_folds)
        self.bed_median: Optional[float] = None
        self.bath_median: Optional[float] = None
        self.city_encoder: Optional[CityEncoder] = None

    # -- base (non-target) features -------------------------------------
    def _base(self, frame: pd.DataFrame) -> pd.DataFrame:
        bed = frame["bed"].astype(float).fillna(self.bed_median)
        bath = frame["bath"].astype(float).fillna(self.bath_median)
        sqft = frame["sqft"].astype(float)
        return pd.DataFrame(
            {
                "bed": bed,
                "bath": bath,
                "sqft": sqft,
                "sqft_per_bed": sqft / np.maximum(bed, 1.0),
                "bath_per_bed": bath / np.maximum(bed, 1.0),
                "rooms": bed + bath,
            },
            index=frame.index,
        )

    def fit(self, train: pd.DataFrame) -> "StructuralFeatureBuilder":
        bed = train["bed"].astype(float)
        bath = train["bath"].astype(float)
        self.bed_median = float(bed.median()) if bed.notna().any() else 0.0
        self.bath_median = float(bath.median()) if bath.notna().any() else 0.0
        self.city_encoder = CityEncoder(self.shrinkage_k).fit(train)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Features for rows NOT used to fit (val/test, or a held-out CV fold)."""
        if self.city_encoder is None:
            raise RuntimeError("StructuralFeatureBuilder is not fitted.")
        features = pd.concat([self._base(frame), self.city_encoder.transform(frame)], axis=1)
        return features[FEATURE_COLUMNS]

    def fit_transform(self, train: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
        """Fit on ``train`` and return CROSS-FITTED features for the same rows.

        City statistics for each training row come from an encoder fitted on
        the other group-folds only (``group_key`` column), so no row sees its
        own target. Base imputation medians are non-target and use all train.
        """
        self.fit(train)
        base = self._base(train)
        groups = train["group_key"].to_numpy() if "group_key" in train else train.index.to_numpy()
        n_groups = len(pd.unique(groups))
        n_folds = min(self.n_cross_fit_folds, n_groups)
        city = pd.DataFrame(index=train.index, columns=["city_log_pps", "city_log_price", "city_log_count"], dtype=float)
        if n_folds < 2:
            city.loc[:, :] = self.city_encoder.transform(train).to_numpy()
        else:
            splitter = _group_kfold(n_folds, seed)
            for fit_idx, held_idx in splitter.split(train, groups=groups):
                encoder = CityEncoder(self.shrinkage_k).fit(train.iloc[fit_idx])
                city.iloc[held_idx] = encoder.transform(train.iloc[held_idx]).to_numpy()
            # The listing count uses no price, so it needs no cross-fitting; take it
            # from the full-train encoder so train and val/test see the same scale.
            city["city_log_count"] = self.city_encoder.transform(train)["city_log_count"].to_numpy()
        features = pd.concat([base, city.astype(float)], axis=1)
        return features[FEATURE_COLUMNS]

    def to_dict(self) -> Dict[str, object]:
        return {
            "feature_columns": FEATURE_COLUMNS,
            "shrinkage_k": self.shrinkage_k,
            "n_cross_fit_folds": self.n_cross_fit_folds,
            "bed_median": self.bed_median,
            "bath_median": self.bath_median,
            "n_cities_fitted": len(self.city_encoder.table) if self.city_encoder else 0,
            "global_log_pps": self.city_encoder.global_log_pps if self.city_encoder else None,
        }


def _group_kfold(n_splits: int, seed: int) -> GroupKFold:
    """GroupKFold with shuffling when the installed scikit-learn supports it."""
    try:
        return GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    except TypeError:  # scikit-learn < 1.6 has no shuffle option
        return GroupKFold(n_splits=n_splits)
