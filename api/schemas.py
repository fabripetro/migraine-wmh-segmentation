"""Pydantic schemas defining the shared REST API contract."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class LesionItem(BaseModel):
    """Quantitative and anatomical metrics for a single 3D connected WMH lesion."""

    id: int
    voxels: int
    volume_mm3: float
    centroid_mm: list[float] = Field(..., min_length=3, max_length=3)
    centroid_ras_mm: list[float] | None = Field(default=None, min_length=3, max_length=3)
    centroid_vox: list[float] | None = Field(default=None, min_length=3, max_length=3)
    location: Literal["PWMH", "DWMH"] = "DWMH"
    hemisphere: Literal["Left", "Right", "Midline"] = "Midline"
    ventricle_dist_mm: float = 0.0
    left_volume_mm3: float | None = None
    right_volume_mm3: float | None = None
    approved: bool = True


class SummaryMetrics(BaseModel):
    """Aggregate WMH volumetric, normalized, compartmental, and runtime biomarkers."""

    lesion_count: int
    total_volume_mm3: float
    total_volume_ml: float
    mean_volume_mm3: float
    largest_lesion_mm3: float
    burden_level: Literal["Low", "Moderate", "High"]
    inference_time_sec: float
    voxel_spacing_mm: list[float] = Field(..., min_length=3, max_length=3)
    brain_volume_ml: float = 0.0
    normalized_wmh_pct: float = 0.0
    pwmh_ml: float = 0.0
    dwmh_ml: float = 0.0
    left_wmh_ml: float = 0.0
    right_wmh_ml: float = 0.0
    asymmetry_index: float = 0.0
    skull_strip: bool = False
    skull_strip_method: str = "morphological"


class ProvenanceMetadata(BaseModel):
    """FAIR reproducibility metadata attached to every analysis output."""

    checkpoint_path: str
    checkpoint_sha256: str
    model_architecture: str
    prob_threshold: float
    min_lesion_voxels: int
    voxel_spacing_mm: list[float] = Field(..., min_length=3, max_length=3)
    skull_strip: bool
    skull_strip_method: str
    tta: bool = False
    qc_filtered: bool = False
    approved_lesion_ids: list[int] | None = None
    timestamp_utc: str


class PredictionResult(BaseModel):
    """Structured inference output returned inside completed job responses."""

    summary: SummaryMetrics
    lesions: list[LesionItem]
    provenance: ProvenanceMetadata | None = None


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
    """Asynchronous job state, pipeline progress, and optional prediction payload."""

    job_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    stage: str | None = None
    stage_label: str | None = None
    progress_pct: int | None = None
    original_filename: str | None = None
    error: str | None = None
    result: PredictionResult | None = None


class FilterLesionsRequest(BaseModel):
    """Human-in-the-loop QC filter payload containing approved lesion IDs."""

    approved_lesion_ids: list[int] = Field(default_factory=list)


class BatchItemStatus(BaseModel):
    """Per-subject status entry inside a cohort batch."""

    subject_id: str
    job_id: str
    filename: str
    status: Literal["queued", "processing", "completed", "failed"]
    error: str | None = None
    summary: SummaryMetrics | None = None


class BatchStatusResponse(BaseModel):
    """Cohort batch progress and per-subject summaries."""

    batch_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    total_subjects: int
    completed_subjects: int
    failed_subjects: int
    items: list[BatchItemStatus]
