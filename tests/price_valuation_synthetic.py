"""Synthetic socal2-like data for the price-valuation tests (no Kaggle data needed).

Price depends on sqft, bedrooms/bathrooms, city and a latent visual quality
``q``. A fake CNN agent returns a noisy version of ``q``, so a correct pipeline
must find that the visual feature adds information beyond structure.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from PIL import Image

CITIES = [f"City{i}" for i in range(12)]


def make_dataset(root: str, n: int = 700, seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    images = os.path.join(root, "pics")
    os.makedirs(images, exist_ok=True)
    city_effect = dict(zip(CITIES, rng.normal(0, 0.35, len(CITIES))))
    rows, quality = [], {}
    for i in range(n):
        # every 10th listing re-uses the previous address (duplicate property)
        address_id = i - 1 if i % 10 == 9 else i
        city = CITIES[address_id % len(CITIES)]
        bed = int(rng.integers(1, 6))
        bath = max(1.0, bed - float(rng.integers(0, 2)))
        sqft = float(max(400, rng.normal(450 * bed + 300, 250)))
        q = float(rng.uniform(0, 1))
        log_price = 5.6 + np.log(sqft) + city_effect[city] + 0.05 * bath + 0.6 * (q - 0.5) + rng.normal(0, 0.12)
        rows.append({"image_id": i, "street": f"{100 + address_id} Main Street", "citi": city,
                     "n_citi": CITIES.index(city), "bed": bed, "bath": bath, "sqft": round(sqft),
                     "price": round(float(np.exp(log_price)))})
        quality[str(i)] = q
        Image.new("RGB", (8, 8), (int(255 * q), 120, 80)).save(os.path.join(images, f"{i}.jpg"))
    # a few invalid rows that both Member A and B must skip
    rows.append({"image_id": n, "street": "1 Bad Road", "citi": "City0", "n_citi": 0, "bed": 2, "bath": 1, "sqft": 0, "price": 1})
    rows.append({"image_id": n + 1, "street": "2 Bad Road", "citi": "City0", "n_citi": 0, "bed": 2, "bath": 1, "sqft": 900, "price": 5e5})
    csv_path = os.path.join(root, "socal2.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    # property-disjoint 70/15/15 split by address
    address_of = {str(r["image_id"]): r["street"] for r in rows[:n]}
    addresses = sorted(set(address_of.values()))
    order = rng.permutation(len(addresses))
    cut1, cut2 = int(0.7 * len(addresses)), int(0.85 * len(addresses))
    owner = {}
    for rank, idx in enumerate(order):
        owner[addresses[idx]] = "train" if rank < cut1 else "val" if rank < cut2 else "test"
    split: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    for image_id, address in address_of.items():
        split[owner[address]].append(image_id)
    split_path = os.path.join(root, "split_indices.json")
    with open(split_path, "w", encoding="utf-8") as handle:
        json.dump(split, handle)
    group_ids = {a: f"g{k}" for k, a in enumerate(addresses)}
    with open(os.path.join(root, "group_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump({"group_of_image_id": {i: group_ids[a] for i, a in address_of.items()}}, handle)
    return {"csv": csv_path, "images": images, "split": split_path, "quality": quality, "split_ids": split}


def member_a_label_stats(train: pd.DataFrame) -> Dict[str, Any]:
    """Re-implements the fingerprint fields of src.dataset label statistics."""
    log_pps = np.log(train["price"].to_numpy(float) / train["sqft"].to_numpy(float))
    p1, p99 = (float(v) for v in np.percentile(log_pps, [1, 99]))
    return {
        "n_train_records": int(len(train)),
        "city_counts": train["city"].astype(str).value_counts().to_dict(),
        "clip_log_p1": p1,
        "clip_log_p99": p99,
        "global_median_log": float(np.median(np.clip(log_pps, p1, p99))),
    }


class FakeAgent:
    """Mimics VisionAgent.score_batch: a noisy read of the latent quality."""

    def __init__(self, quality: Dict[str, float], label_stats: Dict[str, Any], seed: int = 1) -> None:
        self.quality = quality
        self.label_stats = label_stats
        self.rng = np.random.default_rng(seed)

    def score_batch(self, paths, batch_size: int = 64):
        out = []
        for path in paths:
            q = self.quality[os.path.splitext(os.path.basename(path))[0]]
            z = np.array([-(q - 0.2) ** 2, -(q - 0.5) ** 2, -(q - 0.8) ** 2]) * 25 + self.rng.normal(0, 0.8, 3)
            p = np.exp(z - z.max()); p /= p.sum()
            labels = ["low", "average", "high"]
            out.append({"condition_score": float(0.5 * p[1] + p[2]), "label": labels[int(np.argmax(p))],
                        "probabilities": dict(zip(labels, map(float, p))), "confidence": float(p.max()),
                        "model": "fake_cnn", "score_type": "market_derived_visual_proxy"})
        return out
