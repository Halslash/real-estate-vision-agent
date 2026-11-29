"""Pydantic request/response schemas for the analysis API."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    version: str
    demo_mode: bool


class ModelAvailability(BaseModel):
    available: bool
    kind: str
    detail: str


class StatusResponse(BaseModel):
    demo_mode: bool
    models: Dict[str, ModelAvailability]


class MetricSummary(BaseModel):
    name: str
    value: str
    split: str
    source: str


class ModelInfoResponse(BaseModel):
    description: str
    label_names: List[str]
    tabular_input_features: List[str]
    metrics: List[MetricSummary]
    documented_limitations: List[str]


class AnalysisRequest(BaseModel):
    """JSON variant of the analysis inputs (image sent separately in multipart)."""

    bed: float = Field(gt=0, le=20)
    bath: float = Field(gt=0, le=20)
    city_id: int = Field(ge=0, le=1000)


class ClassPrediction(BaseModel):
    label: str
    confidence: float
    probabilities: Dict[str, float]
    model_available: bool
    provenance: str


class ImageAnalysis(BaseModel):
    received: bool
    analysed: bool
    detail: str


class PriceAnalysis(BaseModel):
    available: bool
    detail: str
    documented_reference: Optional[Dict[str, str]] = None


class AnalysisResponse(BaseModel):
    demo_mode: bool
    structural: ClassPrediction
    image: ImageAnalysis
    price: PriceAnalysis
    warnings: List[str] = Field(default_factory=list)
