"""Environment-driven paths for every experiment script.

No script should depend on one teammate's absolute home directory. Set the
variables below (see docs/SETUP_AND_DEMO.md) before running the ML scripts.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _env(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


def get_data_dir() -> Path:
    return _env("DMPROJ_DATA_DIR", REPO_ROOT / "data")


def get_csv_path() -> Path:
    return _env("DMPROJ_CSV_PATH", get_data_dir() / "archive-2" / "socal2.csv")


def get_images_dir() -> Path:
    return _env("DMPROJ_IMAGES_DIR", get_data_dir() / "archive-2" / "socal2" / "socal_pics")


def get_split_dir() -> Path:
    return _env("DMPROJ_SPLIT_DIR", get_data_dir() / "splits")


def get_split_file() -> Path:
    return _env("DMPROJ_SPLIT_FILE", get_split_dir() / "split_indices.json")


def get_checkpoint_path() -> Path:
    """Selected tabular seed-43 checkpoint shipped with the handoff."""
    return _env(
        "DMPROJ_TABULAR_CHECKPOINT",
        REPO_ROOT / "artifacts" / "tabular_seed43_best_model.pth",
    )


def get_visual_e0_checkpoint_path() -> Path:
    """Restored image-only MobileNetV2 e0 checkpoint."""
    return _env(
        "DMPROJ_VISUAL_E0_CHECKPOINT",
        REPO_ROOT / "checkpoints" / "member_a_cnn_e0_reference_group_split_best.pth",
    )


def get_multimodal_checkpoint_path() -> Path | None:
    """Optional real DINOv2 + metadata multimodal checkpoint."""
    value = os.environ.get("DMPROJ_MULTIMODAL_CHECKPOINT")
    return Path(value).expanduser().resolve() if value else None


def get_runs_dir() -> Path:
    return _env("DMPROJ_RUNS_DIR", REPO_ROOT / "runs")


def get_output_dir(relative: str = "") -> Path:
    return get_runs_dir() / relative if relative else get_runs_dir()


def get_output_root() -> Path:
    return _env("DMPROJ_OUTPUT_ROOT", get_runs_dir() / "price_valuation")


def get_live_price_root() -> Path:
    """Fitted artifacts used by the live API (separate from sealed results)."""
    return _env("DMPROJ_PRICE_OUTPUT_ROOT", get_runs_dir() / "price_refit")
