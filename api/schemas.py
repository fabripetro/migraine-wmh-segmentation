"""Pydantic schemas defining the shared REST API contract."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class LesionItem(BaseModel):
    """Quantitative metrics for a single 3D connected WMH lesion."""

    id: int
    voxels: int
    volume_mm3: float
    centroid_mm: list[float] = Field(..., min_length=3, max_length=3)


class SummaryMetrics(BaseModel):
    """Aggregate WMH volumetric and runtime biomarkers."""

    lesion_count: int
    total_volume_mm3: float
    total_volume_ml: float
    mean_volume_mm3: float
    largest_lesion_mm3: float
    burden_level: Literal["Low", "Moderate", "High"]
    inference_time_sec: float
    voxel_spacing_mm: list[float] = Field(..., min_length=3, max_length=3)


class PredictionResult(BaseModel):
    """Structured inference output returned inside completed job responses."""

    summary: SummaryMetrics
    lesions: list[LesionItem]


class HealthResponse(BaseModel):
    """Engine health status."""

    status: str = "ok"
    device: str
    model_loaded: bool


class AnalyzeQueueResponse(BaseModel):
    """Response returned immediately upon submitting a NIfTI scan."""

    job_id: str
    status: Literal["queued"] = "queued"


class JobStatusResponse(BaseModel):
    """Asynchronous job state and optional prediction payload."""

    job_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    error: str | None = None
    result: PredictionResult | None = None
