"""Strict image-only inference for the restored e0 MobileNetV2 checkpoint.

This adapter is deliberately separate from the DINOv2 + metadata multimodal
scorer. It loads only the historical image-only checkpoint, reproduces its
saved preprocessing, and returns genuine softmax probabilities.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

EXPECTED_SHA256 = "9ffd1952fca3f18627d5070a3f3d7eeb8781f101a245d9675efa285d98d7cd4b"
LABEL_NAMES = ("low", "average", "high")


class E0VisualScorer:
    """Cached wrapper around the restored MobileNetV2 e0 checkpoint."""

    def __init__(self, checkpoint: Path) -> None:
        import torch
        from torch import nn
        from torchvision import models

        from src.dataset import build_eval_transform

        self.torch = torch
        self.checkpoint = Path(checkpoint)
        self.checkpoint_sha256 = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        if self.checkpoint_sha256 != EXPECTED_SHA256:
            raise ValueError(
                "Visual checkpoint SHA-256 does not match the historical e0 manifest."
            )

        payload = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or "model_state_dict" not in payload:
            raise ValueError(
                "Checkpoint is not an e0 visual checkpoint; tabular checkpoints are rejected."
            )
        if str(payload.get("arch")) != "mobilenet_v2":
            raise ValueError(f"Unsupported visual architecture {payload.get('arch')!r}.")
        if int(payload.get("num_classes", -1)) != 3:
            raise ValueError("The e0 checkpoint must have exactly three output classes.")

        idx_to_label = {
            int(index): str(name).lower()
            for index, name in payload.get("idx_to_label", {}).items()
        }
        if tuple(idx_to_label.get(i, "") for i in range(3)) != LABEL_NAMES:
            raise ValueError("Unexpected e0 class order; expected low, average, high.")

        preprocessing = dict(payload.get("preprocessing", {}))
        if (
            int(preprocessing.get("image_size", -1)) != 224
            or int(preprocessing.get("resize_size", -1)) != 256
        ):
            raise ValueError("Unexpected e0 preprocessing geometry (Resize 256, CenterCrop 224).")

        model = models.mobilenet_v2(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, 3),
        )
        result = model.load_state_dict(payload["model_state_dict"], strict=True)
        missing = list(getattr(result, "missing_keys", []))
        unexpected = list(getattr(result, "unexpected_keys", []))
        if missing or unexpected:
            raise ValueError(
                f"Checkpoint state dict mismatch: missing={missing}, unexpected={unexpected}"
            )
        model.eval()

        self.model = model
        self.transform = build_eval_transform(preprocessing)
        self.architecture = "mobilenet_v2"
        self.preprocessing = preprocessing
        self.label_config_version = str(payload.get("label_config_version", ""))
        self.val_macro_f1 = payload.get("val_macro_f1")

    def predict_pil(self, image: Image.Image) -> dict[str, Any]:
        """Score one decoded RGB image; never returns fabricated values."""
        tensor = self.transform(image.convert("RGB")).unsqueeze(0)
        with self.torch.no_grad():
            logits = self.model(tensor)
            values = self.torch.softmax(logits, dim=1)[0].cpu().numpy()
        return self._format(np.asarray(values, dtype=float))

    def predict_bytes(self, content: bytes) -> dict[str, Any]:
        """Decode and score one uploaded JPEG/PNG/WebP image."""
        try:
            with Image.open(io.BytesIO(content)) as opened:
                opened.load()
                image = opened.convert("RGB")
        except Exception as exc:  # noqa: BLE001 - untrusted upload bytes
            raise ValueError("Uploaded file could not be decoded as an image.") from exc
        return self.predict_pil(image)

    def _format(self, values: np.ndarray) -> dict[str, Any]:
        if values.shape != (3,) or not np.isfinite(values).all() or values.sum() <= 0:
            raise RuntimeError("Visual model produced invalid probabilities.")
        values = np.clip(values, 0.0, 1.0)
        values = values / values.sum()
        probabilities = {name: float(values[i]) for i, name in enumerate(LABEL_NAMES)}
        label = max(probabilities, key=probabilities.get)
        return {
            "label": label,
            "confidence": probabilities[label],
            "probabilities": probabilities,
            "condition_score": 0.5 * probabilities["average"] + probabilities["high"],
            "model": self.architecture,
            "provenance": "restored_e0_mobilenet_v2_checkpoint",
            "checkpoint_sha256": self.checkpoint_sha256,
            "label_config_version": self.label_config_version,
        }
