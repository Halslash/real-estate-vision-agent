"""FastAPI application for the ProTech data-mining demo.

Run with::

    .venv/bin/python -m uvicorn backend.app:app --reload --port 8000

All outputs come from real loaded artifacts. Missing or incompatible artifacts
are reported as unavailable; no inference or provenance is fabricated.
"""
from __future__ import annotations

import io
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend import inference
from backend.config import settings
from backend.schemas import (
    AnalysisResponse,
    CityOption,
    ClassPrediction,
    FormOptionsResponse,
    HealthResponse,
    ImageAnalysis,
    ModelInfoResponse,
    PriceAnalysis,
    StatusResponse,
)

app = FastAPI(
    title="ProTech Data Mining API",
    version="1.0.0",
    description=(
        "Academic real-estate data mining demo: structural classification, "
        "MobileNetV2 visual scoring and price regression with documented "
        "evaluation boundaries."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version="1.0.0",
        demo_mode=inference.demo_mode(),
    )


@app.get("/api/status", response_model=StatusResponse)
def status() -> StatusResponse:
    return StatusResponse(
        demo_mode=inference.demo_mode(),
        models=inference.model_status(),
    )


@app.get("/api/model-info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    return ModelInfoResponse(**inference.model_info())


@app.get("/api/form-options", response_model=FormOptionsResponse)
def form_options() -> FormOptionsResponse:
    """Offer only city IDs accepted by every model that consumes the form field."""
    price = inference.get_price()
    tabular = inference.get_tabular()
    if price is not None:
        allowed = set(tabular.known_city_ids) if tabular is not None else set(price.known_city_ids)
        cities = [
            CityOption(id=cid, name=price.city_map[str(cid)])
            for cid in sorted(allowed)
            if str(cid) in price.city_map and price.city_map[str(cid)].strip()
        ]
    elif tabular is not None:
        # Price names are unavailable; IDs alone keep image/classifier analysis usable.
        cities = [CityOption(id=cid, name=f"City {cid}") for cid in tabular.known_city_ids]
    else:
        cities = []
    return FormOptionsResponse(cities=cities)


@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze(
    bed: float = Form(..., gt=0, le=20),
    bath: float = Form(..., ge=0, le=20),
    city_id: int = Form(..., ge=0, le=1000),
    sqft: Optional[float] = Form(None, gt=0, le=1_000_000),
    image: Optional[UploadFile] = File(None),
) -> AnalysisResponse:
    """Classify structure, score an optional photo and quote a real refit price."""
    warnings: list[str] = []
    image_content: Optional[bytes] = None

    # Validate the upload before any model work; never persist it to disk.
    image_result = ImageAnalysis(received=False, analysed=False,
                                 detail="No image was uploaded.")
    visual_result: Optional[dict[str, Any]] = None
    if image is not None:
        content = await image.read(settings.max_upload_bytes + 1)
        if len(content) > settings.max_upload_bytes:
            warnings.append("Uploaded image exceeds the size limit and was ignored.")
            image_result = ImageAnalysis(received=True, analysed=False,
                                         detail="Image too large (limit exceeded).")
        elif image.content_type not in settings.allowed_image_types:
            warnings.append("Unsupported image type; expected JPEG, PNG or WebP.")
            image_result = ImageAnalysis(received=True, analysed=False,
                                         detail="Unsupported image type.")
        else:
            try:
                from PIL import Image

                with Image.open(io.BytesIO(content)) as pil:
                    pil.verify()
                image_content = content
            except Exception:  # noqa: BLE001 - malformed image bytes
                warnings.append("Uploaded file could not be decoded as an image.")
                image_result = ImageAnalysis(received=True, analysed=False,
                                             detail="Invalid image file.")

            if image_content is not None:
                try:
                    visual_result = inference.score_visual_bytes(
                        image_content, bed, bath, city_id
                    )
                    image_result = ImageAnalysis(
                        received=True,
                        analysed=True,
                        detail=(
                            "Scored by the active multimodal checkpoint."
                            if visual_result["kind"] == "dino_fusion_multimodal" else
                            "Scored by the image-only e0 checkpoint (no metadata used)."
                        ),
                        label=visual_result["label"],
                        confidence=visual_result["confidence"],
                        probabilities=visual_result["probabilities"],
                        condition_score=visual_result["condition_score"],
                        model=visual_result.get("model"),
                        provenance=visual_result.get("provenance"),
                        checkpoint_sha256=visual_result.get("checkpoint_sha256"),
                        label_config_version=visual_result.get("label_config_version"),
                    )
                except Exception as exc:  # noqa: BLE001 - visual failure must not fake a result
                    warnings.append("Visual checkpoint could not score the uploaded image.")
                    image_result = ImageAnalysis(
                        received=True,
                        analysed=False,
                        detail=f"Visual scoring unavailable: {type(exc).__name__}: {exc}",
                    )

    model = inference.get_tabular()
    if model is not None:
        try:
            prediction = model.predict(bed=bed, bath=bath, city_id=city_id)
        except inference.UnknownCityError as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "unsupported_city",
                    "message": str(exc),
                    "city_id": exc.city_id,
                    "supported_count": exc.supported_count,
                    "supported_range": exc.supported_range,
                },
            ) from exc
        structural = ClassPrediction(
            **prediction,
            model_available=True,
            provenance="real_tabular_checkpoint_seed43",
        )
    else:
        warnings.append("Tabular checkpoint unavailable; no structural prediction was produced.")
        structural = ClassPrediction(
            label="unavailable",
            confidence=0.0,
            probabilities={name: 0.0 for name in ("low", "average", "high")},
            model_available=False,
            provenance="no_model",
        )

    # The live price LR was fitted on e0 visual features, so price always reuses
    # e0 scores even when the displayed visual result comes from another model.
    e0_visual: Optional[dict[str, Any]] = None
    if image_content is not None and visual_result is not None:
        if visual_result.get("kind") == "mobilenet_v2_image_only":
            e0_visual = visual_result
        else:
            try:
                e0 = inference.get_e0_visual()
                if e0 is not None:
                    e0_visual = e0.predict_bytes(image_content)
            except Exception:  # noqa: BLE001 - price must fail closed without e0
                e0_visual = None

    price = inference.get_price()
    price_result = PriceAnalysis(
        available=False,
        detail=inference.price_error() or "Price artifacts are unavailable.",
        documented_reference={
            "test_mae": "$119,689",
            "test_r2": "0.726",
            "split": "sealed_test",
        },
    )
    if price is not None:
        if sqft is None:
            warnings.append("Square footage is required for a live price estimate.")
            price_result.detail = "No estimate: square footage (sqft) was not supplied."
        else:
            try:
                price_result = PriceAnalysis(
                    available=True,
                    documented_reference=price_result.documented_reference,
                    **price.estimate(bed, bath, sqft, city_id, e0_visual),
                )
            except inference.UnknownCityError as exc:
                price_result.detail = str(exc)
            except Exception as exc:  # noqa: BLE001 - refuse incomplete/incompatible inputs
                price_result.detail = f"No estimate produced: {exc}"

    if inference.demo_mode() and image is None:
        warnings.append(
            "Demo mode: only documented metrics and real structural inputs are shown; "
            "no sample values are presented as inference."
        )

    return AnalysisResponse(
        demo_mode=inference.demo_mode(),
        structural=structural,
        image=image_result,
        price=price_result,
        warnings=warnings,
    )
