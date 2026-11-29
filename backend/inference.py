"""Inference layer around the repository's real ML artifacts.

Tabular, image-only, multimodal (when a real checkpoint is supplied) and price
outputs all come from loaded artifacts. Missing or incompatible artifacts produce
explicit unavailable states; nothing is substituted or fabricated.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from backend.config import settings

_LABEL_NAMES = ("low", "average", "high")
_VISUAL_PRICE_PROVENANCE = "restored_e0_mobilenet_v2_checkpoint"


class UnknownCityError(ValueError):
    """Raised when a city is outside a checkpoint's train-fitted vocabulary."""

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
_e0: Optional[Any] = None
_e0_error: Optional[str] = None
_multimodal: Optional[Any] = None
_multimodal_error: Optional[str] = None
_price: Optional["PriceInference"] = None
_price_error: Optional[str] = None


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


def get_e0_visual() -> Optional[Any]:
    """Load the strict image-only e0 checkpoint once."""
    global _e0, _e0_error
    if _e0 is not None or _e0_error is not None:
        return _e0
    checkpoint = settings.visual_e0_checkpoint()
    if not checkpoint.is_file():
        _e0_error = "image-only checkpoint not found"
        return None
    try:
        from src.visual_e0 import E0VisualScorer

        _e0 = E0VisualScorer(checkpoint)
    except Exception as exc:  # noqa: BLE001 - untrusted local artifact
        _e0_error = f"image-only checkpoint could not be loaded: {type(exc).__name__}: {exc}"
    return _e0


def get_multimodal_visual() -> Optional[Any]:
    """Load a real multimodal checkpoint when one is supplied."""
    global _multimodal, _multimodal_error
    if _multimodal is not None or _multimodal_error is not None:
        return _multimodal
    checkpoint = settings.multimodal_checkpoint()
    if checkpoint is None or not checkpoint.is_file():
        _multimodal_error = "no multimodal checkpoint supplied"
        return None
    try:
        from src.price_valuation.visual_scores import MultimodalVisualScorer

        _multimodal = MultimodalVisualScorer(checkpoint, device="auto")
    except Exception as exc:  # noqa: BLE001 - untrusted local artifact
        _multimodal_error = f"multimodal checkpoint rejected: {type(exc).__name__}: {exc}"
    return _multimodal


def active_visual_kind() -> Optional[str]:
    if get_multimodal_visual() is not None:
        return "dino_fusion_multimodal"
    if get_e0_visual() is not None:
        return "mobilenet_v2_image_only"
    return None


def score_visual_bytes(content: bytes, bed: float, bath: float, city_id: int) -> Dict[str, Any]:
    """Score one uploaded image with the active real visual checkpoint."""
    from PIL import Image

    with Image.open(io.BytesIO(content)) as opened:
        opened.load()
        image = opened.convert("RGB")

    kind = active_visual_kind()
    if kind == "dino_fusion_multimodal":
        result = get_multimodal_visual().score_pil(
            image, {"bed": bed, "bath": bath, "city_id_raw": city_id}
        )
    elif kind == "mobilenet_v2_image_only":
        result = get_e0_visual().predict_pil(image)
    else:
        raise RuntimeError(f"No usable visual checkpoint: {_e0_error or _multimodal_error}")
    return {**result, "kind": kind}


class PriceInference:
    """Live price estimate from the separate, non-sealed refit artifacts."""

    def __init__(self, root: Path) -> None:
        import joblib

        manifest_path = root / "refit_manifest.json"
        structural_path = root / "structural" / "structural_rf.joblib"
        price_path = root / "price_model" / "price_models.joblib"
        city_path = root / "price_model" / "city_id_to_name.json"
        missing = [str(p.name) for p in (manifest_path, structural_path, price_path, city_path) if not p.is_file()]
        if missing:
            raise RuntimeError(f"missing price artifacts: {', '.join(missing)}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("test_rows_used") is not False:
            raise RuntimeError("price refit manifest does not certify that sealed test rows were unused")
        if manifest.get("checkpoint_sha256") != _e0_expected_sha():
            raise RuntimeError("price refit was not fitted on the verified e0 visual checkpoint")

        structural = joblib.load(structural_path)
        if not {"builder", "forest"} <= set(structural):
            raise RuntimeError("structural RF artifact is incomplete")
        bundle = joblib.load(price_path)
        selected = bundle.get("selected")
        variants = bundle.get("variants") or {}
        models = bundle.get("models") or {}
        if bundle.get("fit_split") != "val":
            raise RuntimeError("unsupported price fit provenance; expected train-only RF with validation LR")
        if selected not in models or selected not in variants:
            raise RuntimeError("selected price model is missing from the artifact")
        columns = list(variants[selected])
        supported = {"rf_log_price", "condition_score", "p_low", "p_high"}
        if not columns or not set(columns) <= supported:
            raise RuntimeError("price model uses unsupported features")
        if manifest.get("selected_price_model") != selected:
            raise RuntimeError("price manifest and artifact disagree on the selected model")

        city_map = {str(k): str(v) for k, v in json.loads(city_path.read_text(encoding="utf-8")).items()}
        if not city_map:
            raise RuntimeError("city ID mapping is empty")

        self.manifest = manifest
        self.builder = structural["builder"]
        self.forest = structural["forest"]
        self.model = models[selected]
        self.selected = selected
        self.columns = columns
        self.city_map = city_map
        self.known_city_ids = tuple(sorted(int(k) for k in city_map if str(k).isdigit()))

    def estimate(
        self,
        bed: float,
        bath: float,
        sqft: float,
        city_id: int,
        e0_visual: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Estimate price; refuse when the fitted visual feature cannot be reproduced."""
        from src.price_valuation.features import FEATURE_COLUMNS

        city = self.city_map.get(str(city_id))
        if city is None:
            raise UnknownCityError(city_id, self.known_city_ids)

        frame = pd.DataFrame([{"bed": bed, "bath": bath, "sqft": sqft, "city": city}])
        features = self.builder.transform(frame)[FEATURE_COLUMNS]
        rf_log_price = float(self.forest.predict(features)[0])

        values: Dict[str, float] = {"rf_log_price": rf_log_price}
        visual_columns = set(self.columns) & {"condition_score", "p_low", "p_high"}
        if visual_columns:
            probabilities = (e0_visual or {}).get("probabilities")
            provenance = (e0_visual or {}).get("provenance")
            if not probabilities or provenance != _VISUAL_PRICE_PROVENANCE:
                raise RuntimeError("selected price model needs an e0-scored image; no estimate was produced")
            values.update({
                "condition_score": 0.5 * float(probabilities["average"]) + float(probabilities["high"]),
                "p_low": float(probabilities["low"]),
                "p_high": float(probabilities["high"]),
            })
        log_prediction = float(self.model.predict(np.array([[values[name] for name in self.columns]], dtype=float))[0])
        estimate = float(np.exp(log_prediction))
        if not np.isfinite(estimate) or estimate <= 0:
            raise RuntimeError("price model produced an invalid estimate")

        return {
            "estimate": estimate,
            "currency": "USD",
            "selected_model": self.selected,
            "fit_split": self.manifest.get("fit_split") or "val",
            "provenance": "live_refit_price_valuation_train_rf_val_e0_lr",
            "visual_feature_source": _VISUAL_PRICE_PROVENANCE if visual_columns else "none",
            "detail": (
                "Live estimate from the refitted structural RF plus validation-fitted "
                "linear regression. This is not the sealed historical evaluation."
            ),
        }


def _e0_expected_sha() -> str:
    from src.visual_e0 import EXPECTED_SHA256

    return EXPECTED_SHA256


def get_price() -> Optional[PriceInference]:
    """Load and validate live price artifacts once."""
    global _price, _price_error
    if _price is not None or _price_error is not None:
        return _price
    try:
        _price = PriceInference(settings.price_model_dir().parent)
    except Exception as exc:  # noqa: BLE001 - incomplete artifacts must fail closed
        _price_error = f"price artifacts unusable: {type(exc).__name__}: {exc}"
    return _price


def price_error() -> Optional[str]:
    get_price()
    return _price_error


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

    e0 = get_e0_visual()
    status["image_only_classifier"] = {
        "available": e0 is not None,
        "kind": "mobilenet_v2_image_only",
        "detail": (
            "Genuine image-only e0 checkpoint; no metadata is used by this scorer."
            if e0 is not None else (_e0_error or "unavailable")
        ),
    }

    multimodal = get_multimodal_visual()
    status["multimodal_classifier"] = {
        "available": multimodal is not None,
        "kind": "dino_fusion_multimodal",
        "detail": (
            "Real DINOv2 + metadata checkpoint supplied by the environment."
            if multimodal is not None else (_multimodal_error or "unavailable")
        ),
    }

    kind = active_visual_kind()
    status["visual_classifier"] = {
        "available": kind is not None,
        "kind": kind or "unavailable",
        "detail": (
            "A real multimodal checkpoint is active."
            if kind == "dino_fusion_multimodal" else
            "Image-only e0 checkpoint is active; it is not multimodal."
            if kind == "mobilenet_v2_image_only" else
            "No usable visual checkpoint is available."
        ),
    }

    price = get_price()
    status["price_valuation"] = {
        "available": price is not None,
        "kind": "rf_structural_plus_e0_visual_regression_refit",
        "detail": (
            "Live refit artifacts: RF fitted on canonical train rows, LR fitted on "
            "honest e0 validation scores; sealed test rows were not used."
            if price is not None else (price_error() or "unavailable")
        ),
    }
    return status


def demo_mode() -> bool:
    """Demo mode is explicit or implied when no usable model is present."""
    return settings.demo_mode() or get_tabular() is None


def model_info() -> Dict[str, Any]:
    """Model metadata and documented metrics (never presented as new evaluations)."""
    return {
        "description": (
            "ProTech is an academic data-mining project for real-estate analysis. "
            "Condition labels are market-derived 3-class proxies (Low/Average/High), "
            "not physical inspections. The tabular classifier uses bed/bath/city; "
            "the restored e0 MobileNetV2 checkpoint scores images only, and a "
            "DINOv2 + metadata checkpoint is used only when a real one is supplied. "
            "Price estimates come from a separate non-sealed refit that combines "
            "structural and visual features; sealed-test metrics are reported, "
            "not recomputed."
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
            "The restored e0 visual checkpoint is image-only and must never be called multimodal.",
            "Multimodal scoring is used only when a real DINOv2 checkpoint is supplied; none is shipped here.",
            "Live price estimates use separate refit artifacts and do not reproduce sealed test metrics.",
            "City IDs not seen during training are rejected; the padding index is never used as a silent fallback.",
            "Class labels are a market-derived proxy, not a physical inspection.",
        ],
    }
