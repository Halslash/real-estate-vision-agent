"""Visual-score contract: real multimodal adapter + audited score import.

The handoff's multimodal model (:mod:`src.multimodal_model`) emits three logits
in class order ``[Low, Average, High]``. That is the *same* target definition as
the price-valuation visual feature, so a real checkpoint can be adapted without
inventing a new label space:

    p_low, p_average, p_high = softmax(logits)
    condition_score = 0.5 + 0.5 * (p_high - p_low)

No multimodal checkpoint is included in this repository. When one is supplied,
:class:`MultimodalVisualScorer` loads it directly (never the tabular checkpoint)
and produces the contract above. When it is absent, :func:`read_score_csv`
imports previously generated scores with an explicit, checked provenance label.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

OOF_COLUMNS = (
    "image_id", "fold", "condition_score", "p_low", "p_average", "p_high",
    "label", "confidence", "model", "checkpoint",
)
VISUAL_COLUMNS = [
    "image_id", "split", "condition_score", "p_low", "p_average", "p_high",
    "label", "confidence", "model", "checkpoint", "checkpoint_sha256", "visual_source",
]
PROBABILITY_COLUMNS = ("p_low", "p_average", "p_high")
CLASS_ORDER = ("low", "average", "high")
KNOWN_SOURCES = {
    "e0_final_checkpoint_heldout",
    "group_aware_oof",
    "multimodal_checkpoint",
    "imported_unverified",
}


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def condition_score_from_probabilities(p_low: float, p_average: float, p_high: float) -> float:
    """Exact linear form used by the price regression (sum of probabilities = 1)."""
    return float(0.5 * p_average + p_high)


def normalize_probabilities(result: Mapping[str, Any]) -> Dict[str, float]:
    """Read one scorer result into the documented three-class probability map."""
    raw = result.get("probabilities")
    if isinstance(raw, Mapping):
        values = tuple(float(raw[name]) for name in CLASS_ORDER)
    else:
        values = tuple(float(result[f"p_{name}"]) for name in CLASS_ORDER)
    if not all(np.isfinite(value) and 0.0 <= value <= 1.0 for value in values):
        raise ValueError(f"Invalid class probabilities: {values}")
    if abs(sum(values) - 1.0) > 1e-4:
        raise ValueError(f"Class probabilities do not sum to one: {values}")
    return dict(zip(CLASS_ORDER, values))


def make_visual_row(
    image_id: str,
    split: str,
    result: Mapping[str, Any],
    checkpoint: str,
    checkpoint_sha256: str,
    source: str,
) -> Dict[str, Any]:
    """Build one validated visual-score row (the downstream join contract)."""
    if source not in KNOWN_SOURCES:
        raise ValueError(f"Unknown visual_source {source!r}; expected one of {sorted(KNOWN_SOURCES)}")
    probabilities = normalize_probabilities(result)
    scores = tuple(probabilities[name] for name in CLASS_ORDER)
    score = condition_score_from_probabilities(*scores)
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"Invalid condition_score for {image_id}: {score}")
    label = str(result["label"]).lower()
    if label not in CLASS_ORDER:
        raise ValueError(f"Invalid visual label for {image_id}: {label}")
    confidence = float(result.get("confidence", max(scores)))
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"Invalid confidence for {image_id}: {confidence}")
    return {
        "image_id": str(image_id),
        "split": split,
        "condition_score": score,
        "p_low": scores[0],
        "p_average": scores[1],
        "p_high": scores[2],
        "label": label,
        "confidence": confidence,
        "model": str(result.get("model", "unknown")),
        "checkpoint": checkpoint,
        "checkpoint_sha256": checkpoint_sha256,
        "visual_source": source,
    }


def read_score_csv(
    path: str | os.PathLike[str],
    *,
    source: Optional[str] = None,
    expected_ids: Optional[Iterable[str]] = None,
    heldout_ids: Optional[Iterable[str]] = None,
    split: Optional[str] = None,
) -> pd.DataFrame:
    """Import precomputed scores; fail closed on malformed or leaking input."""
    frame = pd.read_csv(path, dtype={"image_id": str})
    missing = [column for column in VISUAL_COLUMNS if column not in frame.columns]
    if missing:
        raise KeyError(f"visual score CSV is missing columns: {missing}")
    if frame["image_id"].duplicated().any():
        raise ValueError("visual score CSV has duplicate image_id rows.")
    probabilities = frame[list(PROBABILITY_COLUMNS)].to_numpy(float)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("visual score CSV has probabilities outside [0, 1].")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("visual score CSV rows must have probabilities summing to one.")
    scores = frame["condition_score"].to_numpy(float)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("visual score CSV has condition_score outside [0, 1].")
    if not frame["label"].str.lower().isin(CLASS_ORDER).all():
        raise ValueError("visual score CSV has labels outside low/average/high.")

    ids = set(frame["image_id"])
    if expected_ids is not None:
        expected = {str(value) for value in expected_ids}
        if ids != expected:
            raise ValueError(
                f"visual score CSV must cover exactly the requested ids "
                f"(missing {len(expected - ids)}, extra {len(ids - expected)})."
            )
    if heldout_ids is not None and bool(ids & {str(value) for value in heldout_ids}):
        raise ValueError("final-checkpoint scores must not contain held-out ids when importing OOF scores.")
    if split is not None and (frame["split"] != split).any():
        raise ValueError(f"visual score CSV must contain only split={split!r} rows.")
    if source is not None:
        frame = frame.assign(visual_source=source)
    invalid = set(frame["visual_source"]) - KNOWN_SOURCES
    if invalid:
        raise ValueError(f"unsupported visual_source value(s): {sorted(invalid)}")
    return frame[VISUAL_COLUMNS]


class MultimodalVisualScorer:
    """Score images with a real multimodal checkpoint (torch loaded once).

    The checkpoint must come from ``src/train_multimodal.py`` (it carries a
    ``config`` with an ``architecture`` and ``visual.*`` weights). A tabular
    checkpoint is explicitly rejected: it has no image branch.
    """

    def __init__(self, checkpoint_path: str | os.PathLike[str], device: str = "auto") -> None:
        import torch  # lazy: the import interface stays torch-free

        self.torch = torch
        self.checkpoint_path = str(Path(checkpoint_path).resolve())
        self.checkpoint_sha256 = sha256_file(self.checkpoint_path)
        payload = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        config = payload.get("config") or {}
        state = payload.get("model_state_dict") or {}
        architecture = config.get("architecture")
        if not architecture or not any(key.startswith("visual.") for key in state):
            raise ValueError(
                "This is not a multimodal checkpoint: no visual branch found. "
                "Refusing to substitute the tabular checkpoint for a visual model."
            )

        from src.backbones import BACKBONES, create_backbone_model
        from src.dataset import build_eval_transform
        from src.multimodal_model import MultimodalFusionModel

        if architecture not in BACKBONES:
            raise ValueError(f"Unsupported architecture {architecture!r} in checkpoint config.")
        spec = BACKBONES[architecture]
        preprocessing = payload.get("metadata_preprocessing") or {}
        self.model = MultimodalFusionModel(
            num_cities=int(config.get("num_cities", 400)),
            num_numeric=int(config.get("num_numeric", 2)),
            num_classes=int(config.get("num_classes", 3)),
            architecture=architecture,
            pretrained=False,
            image_size=int(config.get("image_size", spec.default_image_size)),
        )
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.metadata_preprocessing = preprocessing
        self.config = dict(config)
        self.transform = build_eval_transform({
            "image_size": spec.default_image_size if spec.size_dependent else int(config.get("image_size", spec.default_image_size)),
            "mean": list(spec.mean),
            "std": list(spec.std),
        })
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        )
        self.model.to(self.device)
        stats = payload.get("target_stats") or {}
        self.label_stats = {
            "n_train_records": stats.get("n_train_records"),
            "city_counts": stats.get("city_counts"),
            "clip_log_p1": stats.get("clip_log_p1"),
            "clip_log_p99": stats.get("clip_log_p99"),
            "global_median_log": stats.get("global_median_log"),
        }
        self.label_names = [str(name).lower() for name in stats.get("label_names", CLASS_ORDER)]

    def _metadata_tensors(self, metadata: Sequence[Mapping[str, Any]]) -> tuple:
        numeric_columns = self.metadata_preprocessing.get("numeric_columns", ["bed", "bath"])
        numeric = []
        cities = []
        for row in metadata:
            values = []
            for column in numeric_columns:
                config = self.metadata_preprocessing["numeric"][column]
                value = row.get(column)
                try:
                    value = float(value) if value is not None and np.isfinite(float(value)) else config["median"]
                except (TypeError, ValueError):
                    value = config["median"]
                values.append((value - float(config["mean"])) / float(config["std"]))
            numeric.append(values)
            city = row.get("city_id_raw", row.get("city"))
            city_to_idx = self.metadata_preprocessing["city_to_idx"]
            if city is None:
                # Index 0 is the legitimate padding index when no city is supplied.
                cities.append(0)
            elif str(city) not in city_to_idx:
                raise ValueError(
                    f"City {city} was not seen during training and has no learned "
                    "embedding; refusing to substitute the padding index."
                )
            else:
                cities.append(int(city_to_idx[str(city)]))
        return (
            self.torch.as_tensor(numeric, dtype=self.torch.float32),
            self.torch.as_tensor(cities, dtype=self.torch.long),
        )

    def score_pil(self, image, metadata: Mapping[str, Any]) -> Dict[str, Any]:
        """Score one already-decoded image with its property metadata."""
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        numeric, cities = self._metadata_tensors([metadata])
        with self.torch.no_grad():
            logits = self.model(
                tensor,
                numeric.to(self.device),
                cities.to(self.device),
            )
            values = self.torch.softmax(logits, dim=1)[0].cpu().numpy()
        return self._format_result(np.asarray(values, dtype=float))

    def _format_result(self, values: np.ndarray) -> Dict[str, Any]:
        probabilities = {name: float(values[i]) for i, name in enumerate(CLASS_ORDER)}
        label = CLASS_ORDER[int(np.argmax(values))]
        return {
            "condition_score": condition_score_from_probabilities(
                probabilities["low"], probabilities["average"], probabilities["high"]
            ),
            "probabilities": probabilities,
            "p_low": probabilities["low"],
            "p_average": probabilities["average"],
            "p_high": probabilities["high"],
            "label": label,
            "confidence": float(np.max(values)),
            "model": self.config.get("architecture", "multimodal"),
            "score_type": "market_derived_visual_proxy",
            "provenance": "restored_multimodal_checkpoint",
            "checkpoint_sha256": self.checkpoint_sha256,
        }

    def score_batch(
        self,
        paths: Sequence[str | os.PathLike[str]],
        batch_size: int = 64,
        metadata: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Return one contract-compatible result per image path."""
        from PIL import Image

        paths = list(paths)
        if metadata is None:
            metadata = [{} for _ in paths]
        if len(metadata) != len(paths):
            raise ValueError("metadata must have one entry per image path.")
        results: List[Dict[str, Any]] = []
        with self.torch.no_grad():
            for start in range(0, len(paths), max(1, batch_size)):
                batch_paths = paths[start:start + batch_size]
                batch_meta = metadata[start:start + batch_size]
                images = []
                for path in batch_paths:
                    with Image.open(path) as image:
                        images.append(self.transform(image.convert("RGB")))
                tensors = self.torch.stack(images).to(self.device)
                numeric, cities = self._metadata_tensors(batch_meta)
                logits = self.model(
                    tensors,
                    numeric.to(self.device),
                    cities.to(self.device),
                )
                probabilities = self.torch.softmax(logits, dim=1).cpu().numpy()
                for probability in probabilities:
                    results.append(self._format_result(np.asarray(probability, dtype=float)))
        return results
