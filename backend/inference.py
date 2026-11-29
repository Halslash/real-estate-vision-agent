"""Reusable inference layer around the repository's real ML artifacts.

The tabular checkpoint shipped with the handoff is loaded once (cached) and
used directly for structural classification. The visual and price models are
reported honestly as unavailable: no checkpoint or fitted price model exists in
this repository, and this module never substitutes the tabular checkpoint for
a visual model or fabricates a price.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from backend.config import settings

_LABEL_NAMES = ("low", "average", "high")


class UnknownCityError(ValueError):
    """Raised when a city is outside the checkpoint's train-fitted vocabulary."""

    def __init__(self, city_id: int, supported: tuple[int, ...]) -> None:
        self.city_id = city_id
        self.supported_count = len(supported)
        self.supported_range = [supported[0], supported[-1]]
        super().__init__(
            f"City {city_id} was not seen during training and has no learned embedding. "
            f"Only {len(supported)} city IDs are supported (range {supported[0]}–{supported[-1]}, "
            "with gaps). Choose a supported city ID — the model will not guess for unknown cities."
        )


class TabularInference:
    """Single cached wrapper for the seed-43 tabular classifier."""

    def __init__(self, checkpoint: Path) -> None:
        import torch

        self.torch = torch
        self.checkpoint = checkpoint
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config = payload["model_config"]
        from src.train_tabular import TabularClassifier

        self.model = TabularClassifier(
            num_cities=int(config["num_cities"]),
            num_numeric=int(config.get("num_numeric", 2)),
            num_classes=int(config.get("num_classes", 3)),
        )
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        self.model.eval()

        metadata = payload["metadata_preprocessing"]
        self.numeric_columns = list(metadata["numeric_columns"])
        self.numeric_stats = metadata["numeric"]
        self.city_to_idx = {str(k): int(v) for k, v in metadata["city_to_idx"].items()}
        self.known_city_ids = tuple(sorted(int(k) for k in self.city_to_idx))
        self.label_names = [str(name).lower() for name in payload["target_stats"]["label_names"]]
        self.num_classes = int(config.get("num_classes", 3))

    def validate_city(self, city_id: int) -> None:
        """Refuse cities outside the train-fitted vocabulary (no padding fallback)."""
        if str(city_id) not in self.city_to_idx:
            raise UnknownCityError(city_id, self.known_city_ids)

    def predict(self, bed: float, bath: float, city_id: int) -> Dict[str, Any]:
        """Return a 3-class probability vector from the real checkpoint."""
        self.validate_city(city_id)
        values = []
        for column, raw in zip(self.numeric_columns, (bed, bath)):
            stats = self.numeric_stats[column]
            value = float(raw)
            value = (value - float(stats["mean"])) / float(stats["std"])
            values.append(value)
        numeric = self.torch.tensor([values], dtype=self.torch.float32)
        city = self.torch.tensor([self.city_to_idx[str(city_id)]], dtype=self.torch.long)
        with self.torch.no_grad():
            logits = self.model(numeric, city)
            probabilities = self.torch.softmax(logits, dim=1)[0].cpu().numpy()
        dispatch = {name: float(probabilities[i]) for i, name in enumerate(self.label_names)}
        ordered = {name: dispatch.get(name, 0.0) for name in _LABEL_NAMES}
        total = sum(ordered.values())
        ordered = {name: value / total for name, value in ordered.items()}
        label = max(ordered, key=ordered.get)
        return {
            "label": label,
            "confidence": ordered[label],
            "probabilities": ordered,
        }


_tabular: Optional[TabularInference] = None
_tabular_error: Optional[str] = None


def get_tabular() -> Optional[TabularInference]:
    """Load the tabular model once; return None with a recorded reason on error."""
    global _tabular, _tabular_error
    if _tabular is not None or _tabular_error is not None:
        return _tabular
    checkpoint = settings.tabular_checkpoint()
    if not checkpoint.is_file():
        _tabular_error = "tabular checkpoint not found"
        return None
    try:
        _tabular = TabularInference(checkpoint)
    except Exception as exc:  # noqa: BLE001 - surface a safe, generic message
        _tabular_error = f"tabular checkpoint could not be loaded: {type(exc).__name__}"
    return _tabular


def tabular_error() -> Optional[str]:
    get_tabular()
    return _tabular_error


def model_status() -> Dict[str, Dict[str, Any]]:
    """Report model availability without leaking filesystem paths."""
    status: Dict[str, Dict[str, Any]] = {}

    model = get_tabular()
    status["tabular_classifier"] = {
        "available": model is not None,
        "kind": "seed43_tabular_multilayer_perceptron",
        "detail": (
            "Loaded from the shipped checkpoint; structural inputs bed/bath/city."
            if model is not None else (tabular_error() or "unavailable")
        ),
    }

    multimodal = settings.multimodal_checkpoint()
    status["visual_classifier"] = {
        "available": multimodal is not None and multimodal.is_file(),
        "kind": "dino_fusion_multimodal",
        "detail": (
            "A real multimodal checkpoint is not included in this handoff; "
            "visual scoring is therefore disabled."
        ),
    }

    price_dir = settings.price_model_dir()
    price_ready = (price_dir / "price_models.joblib").is_file()
    status["price_valuation"] = {
        "available": price_ready,
        "kind": "rf_structural_plus_visual_regression",
        "detail": (
            "Fitted price model not included in this handoff; documented metrics "
            "are shown for reference only."
        ),
    }
    return status


def demo_mode() -> bool:
    """Demo mode is explicit or implied when no usable model is present."""
    return settings.demo_mode() or get_tabular() is None


def model_info() -> Dict[str, Any]:
    """Model metadata and documented metrics (never presented as live scores)."""
    return {
        "description": (
            "Property condition is a market-derived 3-class proxy (Low/Average/High). "
            "The tabular classifier uses only bed, bath and city, matching the "
            "documented experiment contract (price, sqft and image excluded)."
        ),
        "label_names": list(_LABEL_NAMES),
        "tabular_input_features": ["bed", "bath", "city_id"],
        "metrics": [
            {
                "name": "macro_f1",
                "value": "51.08%",
                "split": "sealed_test",
                "source": "docs/FINAL_EXPERIMENT_REPORT.md",
            },
            {
                "name": "macro_precision",
                "value": "51.07%",
                "split": "sealed_test",
                "source": "docs/FINAL_EXPERIMENT_REPORT.md",
            },
            {
                "name": "macro_recall",
                "value": "51.14%",
                "split": "sealed_test",
                "source": "docs/FINAL_EXPERIMENT_REPORT.md",
            },
            {
                "name": "validation_macro_f1_best_tabular_seed",
                "value": "54.19%",
                "split": "validation_only",
                "source": "docs/FINAL_EXPERIMENT_REPORT.md",
            },
            {
                "name": "price_test_mae",
                "value": "$119,689",
                "split": "sealed_test",
                "source": "docs/price_valuation/README.md",
            },
            {
                "name": "price_test_r2",
                "value": "0.726",
                "split": "sealed_test",
                "source": "docs/price_valuation/README.md",
            },
        ],
        "documented_limitations": [
            "The sealed test set was evaluated once; those metrics are reported, not recomputed.",
            "Validation-only tuning results are labelled and must not be read as test performance.",
            "No real visual or price checkpoint is shipped; image and price outputs are disabled.",
            "City IDs not seen during training are rejected; the padding index is never used as a silent fallback.",
            "Class labels are a market-derived proxy, not a physical inspection.",
        ],
    }
