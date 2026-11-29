"""Backend API tests — use the shipped tabular checkpoint and synthetic uploads.

These tests never touch the sealed test set, a real dataset, or a visual model.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app import app  # noqa: E402

client = TestClient(app)


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert isinstance(body["demo_mode"], bool)


def test_status_reports_models_honestly():
    body = client.get("/api/status").json()
    assert body["models"]["tabular_classifier"]["available"] is True
    assert body["models"]["visual_classifier"]["available"] is False
    assert body["models"]["price_valuation"]["available"] is False


def test_model_info_metrics_are_labelled():
    body = client.get("/api/model-info").json()
    assert body["label_names"] == ["low", "average", "high"]
    assert body["tabular_input_features"] == ["bed", "bath", "city_id"]
    splits = {metric["split"] for metric in body["metrics"]}
    assert "sealed_test" in splits
    assert "validation_only" in splits
    assert all(metric["source"].endswith(".md") for metric in body["metrics"])


def test_analyze_uses_real_checkpoint():
    response = client.post("/api/analyze", data={"bed": 3, "bath": 2, "city_id": 42})
    assert response.status_code == 200
    body = response.json()
    structural = body["structural"]
    assert structural["model_available"] is True
    assert structural["provenance"] == "real_tabular_checkpoint_seed43"
    assert structural["label"] in ("low", "average", "high")
    probabilities = structural["probabilities"]
    assert set(probabilities) == {"low", "average", "high"}
    assert all(0.0 <= value <= 1.0 for value in probabilities.values())
    assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-6)
    assert body["price"]["available"] is False


def test_analyze_accepts_known_city():
    response = client.post("/api/analyze", data={"bed": 3, "bath": 2, "city_id": 42})
    assert response.status_code == 200
    assert response.json()["structural"]["model_available"] is True


def test_analyze_rejects_unknown_city_with_explicit_warning():
    # 41 is inside the API's numeric range but absent from the training vocabulary.
    response = client.post("/api/analyze", data={"bed": 3, "bath": 2, "city_id": 41})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["error"] == "unsupported_city"
    assert detail["city_id"] == 41
    assert detail["supported_count"] == 399
    assert detail["supported_range"] == [0, 414]
    assert "not seen during training" in detail["message"]
    assert "will not guess" in detail["message"]


def test_analyze_rejects_out_of_range_city_without_prediction():
    response = client.post("/api/analyze", data={"bed": 3, "bath": 2, "city_id": 1001})
    assert response.status_code == 422
    assert "structural" not in response.json()


def test_analyze_validates_inputs():
    for payload in (
        {"bed": -1, "bath": 2, "city_id": 42},
        {"bed": 3, "bath": 0, "city_id": 42},
        {"bed": 3, "bath": 2, "city_id": 9999},
        {"bed": 3, "bath": 2},
    ):
        assert client.post("/api/analyze", data=payload).status_code == 422


def test_image_upload_is_validated_but_not_scored():
    buffer = io.BytesIO()
    Image.new("RGB", (24, 24), (120, 130, 140)).save(buffer, format="PNG")
    buffer.seek(0)
    response = client.post(
        "/api/analyze",
        data={"bed": 3, "bath": 2, "city_id": 42},
        files={"image": ("house.png", buffer, "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["image"]["received"] is True
    assert body["image"]["analysed"] is False
    assert "no visual checkpoint" in body["image"]["detail"]


def test_invalid_image_bytes_are_rejected():
    response = client.post(
        "/api/analyze",
        data={"bed": 3, "bath": 2, "city_id": 42},
        files={"image": ("bad.png", io.BytesIO(b"not an image"), "image/png")},
    )
    assert response.status_code == 200
    assert any("decoded" in warning for warning in response.json()["warnings"])
