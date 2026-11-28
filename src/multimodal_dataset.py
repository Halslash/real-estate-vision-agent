
"""Multimodal dataset: real-estate images + property metadata.

Uses the existing validated records and target-label pipeline.
Label statistics and metadata preprocessing are fitted on training data only.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.dataset import (
    _normalize_image_id,
    _positive_float,
    _city_key,
    load_and_validate_records,
    fit_preprocessing_stats,
    compute_labels,
)


NUMERIC_COLUMNS = ("bed", "bath")


def load_multimodal_records(
    csv_path: str,
    images_dir: str,
) -> List[Dict[str, Any]]:
    """Load validated image records and join bedroom/bathroom/city metadata."""

    df = pd.read_csv(csv_path)

    required = {"image_id", "bed", "bath", "citi", "n_citi"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing multimodal columns: {sorted(missing)}")

    records, skipped, _ = load_and_validate_records(
        csv_path=csv_path,
        images_dir=images_dir,
        verbose=False,
    )

    metadata_by_id: Dict[str, Dict[str, Any]] = {}

    for _, row in df.iterrows():
        image_id = _normalize_image_id(row["image_id"])
        if image_id is None or image_id in metadata_by_id:
            continue

        metadata_by_id[image_id] = {
            "bed": _positive_float(row["bed"]),
            "bath": _positive_float(row["bath"]),
            "city": _city_key(row["citi"]),
            "city_id_raw": _city_key(row["n_citi"]),
        }

    for record in records:
        image_id = record["image_id"]
        metadata = metadata_by_id.get(image_id)

        if metadata is None:
            raise ValueError(f"Metadata missing for image_id={image_id}")

        record.update(metadata)

    print(
        f"Loaded {len(records)} multimodal records "
        f"({skipped} skipped by the original image loader)."
    )
    return records


def fit_labels(
    records: List[Dict[str, Any]],
    train_ids: Sequence[str],
    *,
    label_config_version: str = "v2_log_shrunk",
    shrinkage_k: float = 10.0,
) -> Dict[str, Any]:
    """Fit target statistics on training IDs, then label every record."""

    train_id_set = {str(value) for value in train_ids}
    train_records = [
        record for record in records
        if str(record["image_id"]) in train_id_set
    ]

    if len(train_records) != len(train_id_set):
        found = {str(r["image_id"]) for r in train_records}
        missing = train_id_set - found
        raise ValueError(
            f"{len(missing)} training IDs were not found. "
            f"Examples: {list(missing)[:5]}"
        )

    if not train_records:
        raise ValueError("Cannot fit target statistics on an empty training set.")

    stats = fit_preprocessing_stats(
        train_records,
        label_config_version=label_config_version,
        shrinkage_k=shrinkage_k,
    )

    compute_labels(records, stats, inplace=True)
    return stats


def fit_metadata_preprocessing(
    train_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Fit numeric normalization and city vocabulary on training data only."""

    if not train_records:
        raise ValueError("Cannot fit metadata preprocessing on an empty dataset.")

    numeric_stats: Dict[str, Dict[str, float]] = {}

    for column in NUMERIC_COLUMNS:
        values = np.asarray(
            [
                np.nan if record[column] is None else float(record[column])
                for record in train_records
            ],
            dtype=np.float64,
        )

        valid = values[np.isfinite(values)]
        if len(valid) == 0:
            raise ValueError(f"No valid training values for {column!r}.")

        median = float(np.median(valid))
        values = np.where(np.isfinite(values), values, median)

        numeric_stats[column] = {
            "median": median,
            "mean": float(values.mean()),
            "std": max(float(values.std()), 1e-6),
        }

    cities = sorted({
        record["city_id_raw"]
        for record in train_records
        if record["city_id_raw"] is not None
    })

    # 0 is reserved for missing or unseen cities.
    city_to_idx = {
        city: index + 1 for index, city in enumerate(cities)
    }

    return {
        "numeric": numeric_stats,
        "city_to_idx": city_to_idx,
        "numeric_columns": list(NUMERIC_COLUMNS),
    }


def apply_metadata_preprocessing(
    records: Sequence[Dict[str, Any]],
    preprocessing: Dict[str, Any],
) -> None:
    """Apply train-fitted numeric scaling and city vocabulary."""

    for record in records:
        features = []

        for column in NUMERIC_COLUMNS:
            config = preprocessing["numeric"][column]
            value = record[column]

            if value is None or not np.isfinite(float(value)):
                value = config["median"]

            normalized = (
                float(value) - config["mean"]
            ) / config["std"]

            features.append(normalized)

        city = record["city_id_raw"]
        city_index = preprocessing["city_to_idx"].get(city, 0)

        record["numeric_features"] = np.asarray(
            features, dtype=np.float32
        )
        record["city_index"] = int(city_index)


class MultimodalHouseDataset(Dataset):
    """Returns image, numeric metadata, city index and class label."""

    def __init__(self, records: Sequence[Dict[str, Any]], transform=None):
        self.records = list(records)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]

        try:
            with Image.open(record["image_path"]) as image:
                image = image.convert("RGB")
                if self.transform is not None:
                    image = self.transform(image)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load image: {record['image_path']}"
            ) from exc

        numeric = torch.as_tensor(
            record["numeric_features"], dtype=torch.float32
        )
        city_index = torch.tensor(
            record["city_index"], dtype=torch.long
        )
        label = torch.tensor(record["label"], dtype=torch.long)

        return image, numeric, city_index, label
