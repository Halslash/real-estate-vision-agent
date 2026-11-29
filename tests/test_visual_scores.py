"""Tests for the honest visual-score import/adapter contract.

Covers the real multimodal output mapping, CSV validation/leakage guards, and
the hard refusal to treat the tabular checkpoint as a visual model.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.price_valuation.visual_scores import (  # noqa: E402
    VISUAL_COLUMNS,
    condition_score_from_probabilities,
    make_visual_row,
    normalize_probabilities,
    read_score_csv,
)


def _result(p_low=0.2, p_average=0.5, p_high=0.3):
    return {
        "condition_score": condition_score_from_probabilities(p_low, p_average, p_high),
        "probabilities": {"low": p_low, "average": p_average, "high": p_high},
        "label": "average",
        "confidence": p_average,
        "model": "fake_multimodal",
    }


def test_probability_mapping_matches_regression_form():
    # condition_score = 0.5 * p_average + p_high (probabilities sum to one)
    assert condition_score_from_probabilities(0.2, 0.4, 0.4) == pytest.approx(0.6)
    assert condition_score_from_probabilities(0.0, 0.0, 1.0) == pytest.approx(1.0)
    assert condition_score_from_probabilities(1.0, 0.0, 0.0) == pytest.approx(0.0)


def test_make_visual_row_builds_complete_contract():
    row = make_visual_row("7", "val", _result(), "ck.pt", "abc123", "multimodal_checkpoint")
    assert list(row) == VISUAL_COLUMNS
    assert row["image_id"] == "7"
    assert row["split"] == "val"
    assert row["p_low"] == pytest.approx(0.2)
    assert row["p_average"] == pytest.approx(0.5)
    assert row["p_high"] == pytest.approx(0.3)
    assert row["condition_score"] == pytest.approx(0.55)
    assert row["checkpoint_sha256"] == "abc123"


def test_make_visual_row_rejects_bad_sources_and_probabilities():
    with pytest.raises(ValueError, match="visual_source"):
        make_visual_row("7", "val", _result(), "ck.pt", "abc", "fabricated")
    bad = _result()
    bad["probabilities"] = {"low": 0.9, "average": 0.9, "high": 0.9}
    with pytest.raises(ValueError, match="sum to one"):
        make_visual_row("7", "val", bad, "ck.pt", "abc", "multimodal_checkpoint")


def test_normalize_probabilities_accepts_flat_keys():
    values = normalize_probabilities({"p_low": 0.1, "p_average": 0.2, "p_high": 0.7})
    assert values == {"low": 0.1, "average": 0.2, "high": 0.7}


def test_read_score_csv_validates_ids_split_and_source(tmp_path):
    rows = [make_visual_row(str(i), "val", _result(), "ck.pt", "abc", "multimodal_checkpoint")
            for i in range(3)]
    path = tmp_path / "scores.csv"
    pd.DataFrame(rows).to_csv(path, index=False)

    good = read_score_csv(path, expected_ids=["0", "1", "2"], split="val")
    assert len(good) == 3

    with pytest.raises(ValueError, match="exactly the requested ids"):
        read_score_csv(path, expected_ids=["0", "1"])
    with pytest.raises(ValueError, match="held-out ids"):
        read_score_csv(path, heldout_ids=["2"])
    with pytest.raises(ValueError, match="split='train'"):
        read_score_csv(path, split="train")


def test_read_score_csv_rejects_corrupt_rows(tmp_path):
    rows = [make_visual_row(str(i), "val", _result(), "ck.pt", "abc", "multimodal_checkpoint")
            for i in range(2)]
    frame = pd.DataFrame(rows)
    frame.loc[0, "p_low"] = 2.0
    path = tmp_path / "bad.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="probabilities outside"):
        read_score_csv(path)


def test_multimodal_checkpoint_rejects_tabular_checkpoint():
    import torch

    from src.price_valuation.visual_scores import MultimodalVisualScorer

    with pytest.raises(ValueError, match="not a multimodal checkpoint"):
        MultimodalVisualScorer(ROOT / "artifacts" / "tabular_seed43_best_model.pth")
