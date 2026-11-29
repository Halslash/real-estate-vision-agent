"""Real e0 image-only adapter tests: genuine probabilities, strict provenance."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.config import settings  # noqa: E402
from src.visual_e0 import EXPECTED_SHA256, E0VisualScorer  # noqa: E402


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (130, 120, 110)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_e0_scores_genuine_image_only_probabilities():
    scorer = E0VisualScorer(settings.visual_e0_checkpoint())
    assert scorer.checkpoint_sha256 == EXPECTED_SHA256
    assert scorer.architecture == "mobilenet_v2"
    result = scorer.predict_bytes(_png())
    assert result["label"] in ("low", "average", "high")
    assert result["model"] == "mobilenet_v2"
    assert result["provenance"] == "restored_e0_mobilenet_v2_checkpoint"
    assert set(result["probabilities"]) == {"low", "average", "high"}
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
    assert result["condition_score"] == pytest.approx(
        0.5 * result["probabilities"]["average"] + result["probabilities"]["high"]
    )


def test_tabular_checkpoint_is_rejected_as_visual():
    with pytest.raises(ValueError):
        E0VisualScorer(settings.tabular_checkpoint())


def test_corrupted_checkpoint_is_rejected(tmp_path):
    bad = tmp_path / "corrupt.pth"
    bad.write_bytes(settings.visual_e0_checkpoint().read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        E0VisualScorer(bad)
