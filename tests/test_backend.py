"""Backend API tests — use the shipped tabular checkpoint and synthetic uploads.

These tests never touch the sealed test set, a real dataset, or a visual model.
"""
from __future__ import annotations

import io
import json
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
    models = body["models"]
    assert models["tabular_classifier"]["available"] is True
    assert models["image_only_classifier"]["available"] is True
    assert models["image_only_classifier"]["kind"] == "mobilenet_v2_image_only"
    assert models["multimodal_classifier"]["available"] is False
    assert models["visual_classifier"]["kind"] == "mobilenet_v2_image_only"
    assert models["price_valuation"]["available"] is True
    assert "sealed test rows were not used" in models["price_valuation"]["detail"]


def test_model_info_metrics_are_labelled():
    body = client.get("/api/model-info").json()
    assert body["label_names"] == ["low", "average", "high"]
    assert body["tabular_input_features"] == ["bed", "bath", "city_id"]
    splits = {metric["split"] for metric in body["metrics"]}
    assert "sealed_test" in splits
    assert "validation_only" in splits
    assert all(metric["source"].endswith(".md") for metric in body["metrics"])


def test_form_options_only_offer_train_fitted_cities():
    from backend import inference

    price = inference.get_price()
    tabular = inference.get_tabular()
    assert price is not None and tabular is not None

    options = client.get("/api/form-options").json()["cities"]
    ids = [option["id"] for option in options]
    assert ids == sorted(ids)
    assert len(ids) == len(set(ids)) == 399
    assert set(ids) == set(price.known_city_ids) & set(tabular.known_city_ids)
    assert all(option["name"] == price.city_map[str(option["id"])] for option in options)


def test_form_options_fall_back_to_classifier_ids_without_price_artifacts(monkeypatch):
    from backend import inference

    tabular = inference.get_tabular()
    assert tabular is not None
    monkeypatch.setattr(inference, "get_price", lambda: None)

    options = client.get("/api/form-options").json()["cities"]
    assert [option["id"] for option in options] == list(tabular.known_city_ids)
    assert all(option["name"] == f"City {option['id']}" for option in options)


def test_price_pipeline_feature_order_is_exact():
    from backend import inference
    from src.price_valuation.features import FEATURE_COLUMNS

    price = inference.get_price()
    assert price is not None
    assert price.columns == ["rf_log_price", "p_low", "p_high"]
    assert price.builder.to_dict()["feature_columns"] == FEATURE_COLUMNS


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
    assert any("square footage" in warning.lower() for warning in body["warnings"])


def test_analyze_accepts_known_city():
    response = client.post("/api/analyze", data={"bed": 3, "bath": 2, "city_id": 42})
    assert response.status_code == 200
    assert response.json()["structural"]["model_available"] is True

    # Zero-bath listings exist in the fitted data and need no special case.
    zero_bath = client.post("/api/analyze", data={"bed": 3, "bath": 0, "city_id": 42})
    assert zero_bath.status_code == 200
    assert zero_bath.json()["structural"]["model_available"] is True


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
        {"bed": 3, "bath": -1, "city_id": 42},
        {"bed": 3, "bath": 2, "city_id": 9999},
        {"bed": 3, "bath": 2, "city_id": 42, "sqft": 0},
        {"bed": 3, "bath": 2, "city_id": 42, "sqft": 1_000_001},
        {"bed": 3, "bath": 2},
    ):
        assert client.post("/api/analyze", data=payload).status_code == 422


def test_image_upload_is_scored_by_real_e0_checkpoint():
    buffer = io.BytesIO()
    Image.new("RGB", (24, 24), (120, 130, 140)).save(buffer, format="PNG")
    buffer.seek(0)
    response = client.post(
        "/api/analyze",
        data={"bed": 3, "bath": 2, "city_id": 42},
        files={"image": ("house.png", buffer, "image/png")},
    )
    assert response.status_code == 200
    image = response.json()["image"]
    assert image["received"] is True
    assert image["analysed"] is True
    assert image["model"] == "mobilenet_v2"
    assert image["provenance"] == "restored_e0_mobilenet_v2_checkpoint"
    assert image["label"] in ("low", "average", "high")
    assert sum(image["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
    assert 0.0 <= image["condition_score"] <= 1.0


def test_invalid_image_bytes_are_rejected():
    response = client.post(
        "/api/analyze",
        data={"bed": 3, "bath": 2, "city_id": 42},
        files={"image": ("bad.png", io.BytesIO(b"not an image"), "image/png")},
    )
    assert response.status_code == 200
    assert any("decoded" in warning for warning in response.json()["warnings"])


def test_live_price_estimate_uses_e0_visual_provenance():
    from backend import inference

    price = inference.get_price()
    tabular = inference.get_tabular()
    assert price is not None and tabular is not None
    city_id = next(cid for cid in tabular.known_city_ids if str(cid) in price.city_map)
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (140, 120, 100)).save(buffer, format="PNG")
    buffer.seek(0)
    response = client.post(
        "/api/analyze",
        data={"bed": 3, "bath": 2, "city_id": city_id, "sqft": 1500},
        files={"image": ("house.png", buffer, "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["price"]["available"] is True
    assert body["price"]["estimate"] > 0
    assert body["price"]["selected_model"] == price.selected
    assert body["price"]["visual_feature_source"] == "restored_e0_mobilenet_v2_checkpoint"
    assert "sealed" not in body["price"]["provenance"]

    no_image = client.post(
        "/api/analyze",
        data={"bed": 3, "bath": 2, "city_id": city_id, "sqft": 1500},
    )
    assert no_image.json()["price"]["available"] is False
    assert "e0-scored image" in no_image.json()["price"]["detail"]


def test_analyze_maps_form_fields_to_price_pipeline(monkeypatch):
    from backend import inference

    assert inference.get_price() is not None
    seen = {}

    class StubPrice:
        def estimate(self, bed, bath, sqft, city_id, e0_visual):
            seen.update(bed=bed, bath=bath, sqft=sqft, city_id=city_id, e0_visual=e0_visual)
            return {
                "estimate": 123456.0,
                "currency": "USD",
                "selected_model": "stub",
                "fit_split": "val",
                "provenance": "stub",
                "visual_feature_source": "none",
                "detail": "stub estimate",
            }

    monkeypatch.setattr(inference, "get_price", lambda: StubPrice())
    monkeypatch.setattr(inference, "price_error", lambda: None)

    response = client.post(
        "/api/analyze",
        data={"bed": 2.5, "bath": 1.5, "city_id": 42, "sqft": 1234},
    )
    assert response.status_code == 200
    assert seen == {
        "bed": 2.5,
        "bath": 1.5,
        "sqft": 1234.0,
        "city_id": 42,
        "e0_visual": None,
    }
    assert response.json()["price"]["estimate"] == 123456.0


def test_price_loader_refuses_incomplete_or_unsealed_artifacts(tmp_path):
    from backend.inference import PriceInference

    with pytest.raises(RuntimeError, match="missing price artifacts"):
        PriceInference(tmp_path)

    (tmp_path / "refit_manifest.json").write_text(json.dumps({"test_rows_used": True}), encoding="utf-8")
    for relative in ("structural/structural_rf.joblib", "price_model/price_models.joblib",
                     "price_model/city_id_to_name.json"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    with pytest.raises(RuntimeError, match="test rows were unused"):
        PriceInference(tmp_path)
