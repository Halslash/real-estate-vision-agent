"""FastAPI application for the property-analysis demo.

Run with::

    .venv/bin/python -m uvicorn backend.app:app --reload --port 8000

The API reuses the repository's real tabular checkpoint for structural
classification. Image and price outputs are explicitly marked unavailable when
their artifacts are absent; no inference is fabricated.
"""
from __future__ import annotations

import io
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend import inference
from backend.config import settings
from backend.schemas import (
    AnalysisResponse,
    ClassPrediction,
    HealthResponse,
    ImageAnalysis,
    ModelInfoResponse,
    PriceAnalysis,
    StatusResponse,
)

app = FastAPI(
    title="Property Analysis API",
    version="1.0.0",
    description="Honest structural classification with documented ML metrics.",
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


@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze(
    bed: float = Form(..., gt=0, le=20),
    bath: float = Form(..., gt=0, le=20),
    city_id: int = Form(..., ge=0, le=1000),
    image: Optional[UploadFile] = File(None),
) -> AnalysisResponse:
    """Classify using the real tabular model; report image/price honestly."""
    warnings: list[str] = []

    # Validate the upload before any model work; never persist it to disk.
    image_result = ImageAnalysis(received=False, analysed=False,
                                 detail="No image was uploaded.")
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
                image_result = ImageAnalysis(
                    received=True,
                    analysed=False,
                    detail=(
                        "Image received and validated, but no visual checkpoint is "
                        "available in this handoff, so it was not scored."
                    ),
                )
            except Exception:  # noqa: BLE001 - malformed image bytes
                warnings.append("Uploaded file could not be decoded as an image.")
                image_result = ImageAnalysis(received=True, analysed=False,
                                             detail="Invalid image file.")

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

    if inference.demo_mode() and image is None:
        warnings.append(
            "Demo mode: only documented metrics and real structural inputs are shown; "
            "no sample values are presented as inference."
        )

    return AnalysisResponse(
        demo_mode=inference.demo_mode(),
        structural=structural,
        image=image_result,
        price=PriceAnalysis(
            available=False,
            detail=(
                "Price valuation requires the fitted RF + visual-score pipeline, "
                "which is not included in this handoff. Documented metrics are "
                "available from /api/model-info."
            ),
            documented_reference={
                "test_mae": "$119,689",
                "test_r2": "0.726",
                "split": "sealed_test",
            },
        ),
        warnings=warnings,
    )
