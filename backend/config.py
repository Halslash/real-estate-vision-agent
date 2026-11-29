"""Configuration for the backend API.

All paths come from :mod:`src.paths`, so the same code works on any machine
without hardcoded teammate directories.
"""
from __future__ import annotations

import os
from pathlib import Path

from src.paths import (
    get_checkpoint_path,
    get_live_price_root,
    get_multimodal_checkpoint_path,
    get_visual_e0_checkpoint_path,
)


class Settings:
    """Runtime settings, resolved once at import time."""

    max_upload_bytes = int(os.environ.get("DMPROJ_MAX_UPLOAD_BYTES", 8 * 1024 * 1024))
    allowed_image_types = frozenset({"image/jpeg", "image/png", "image/webp"})

    @staticmethod
    def tabular_checkpoint() -> Path:
        return get_checkpoint_path()

    @staticmethod
    def visual_e0_checkpoint() -> Path:
        return get_visual_e0_checkpoint_path()

    @staticmethod
    def multimodal_checkpoint() -> Path | None:
        return get_multimodal_checkpoint_path()

    @staticmethod
    def live_price_root() -> Path:
        return get_live_price_root()

    @staticmethod
    def price_model_dir() -> Path:
        return get_live_price_root() / "price_model"

    @staticmethod
    def demo_mode() -> bool:
        """Explicit override; otherwise derived from model availability."""
        value = os.environ.get("DMPROJ_DEMO_MODE", "").lower()
        return value in {"1", "true", "yes"}


settings = Settings()
