"""FastAPI backend serving the WebGL frontend, REST inference API, and PDF reports."""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.report import generate_pdf_report  # noqa: E402
from api.schemas import (  # noqa: E402
    AnalyzeQueueResponse,
    HealthResponse,
    JobStatusResponse,
)
from src.inference_engine import WMHInferenceEngine  # noqa: E402

logger = logging.getLogger("wmh.api")

FRONTEND_DIR = ROOT / "frontend"
FRONTEND_DIR.mkdir(parents=True, exist_ok=True)

JOBS_ROOT = Path(os.environ.get("WMH_JOBS_DIR", "/tmp/wmh_jobs"))
JOBS_ROOT.mkdir(parents=True, exist_ok=True)

DEFAULT_CHECKPOINT = os.environ.get("WMH_CHECKPOINT_PATH", "checkpoints/best_model.pth")
DEFAULT_DEVICE = os.environ.get("WMH_DEVICE", "auto")

_ENGINE_LOCK = threading.Lock()
_ENGINE: WMHInferenceEngine | None = None
_ENGINE_ERROR: str | None = None

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def get_engine() -> WMHInferenceEngine | None:
    """Return the singleton WMHInferenceEngine, loading it on first access."""
    global _ENGINE, _ENGINE_ERROR
    if _ENGINE is not None:
        return _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is not None:
            return _ENGINE
        try:
            _ENGINE = WMHInferenceEngine(
                checkpoint_path=DEFAULT_CHECKPOINT,
                device=DEFAULT_DEVICE,
            )
            _ENGINE_ERROR = None
            logger.info(
                "Loaded WMHInferenceEngine on device=%s from %s",
                _ENGINE.device,
                _ENGINE.checkpoint_path,
            )
        except Exception as exc:
            _ENGINE_ERROR = str(exc)
            logger.exception("Failed to initialize WMHInferenceEngine: %s", exc)
            return None
    return _ENGINE


def _save_job_state(job_id: str, state: dict[str, Any]) -> None:
    """Persist job state both in memory and to /tmp/wmh_jobs/{job_id}/job.json."""
    with _JOBS_LOCK:
        _JOBS[job_id] = state
    job_file = JOBS_ROOT / job_id / "job.json"
    job_file.parent.mkdir(parents=True, exist_ok=True)
    job_file.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _load_job_state(job_id: str) -> dict[str, Any] | None:
    """Retrieve job state from memory or disk."""
    with _JOBS_LOCK:
        if job_id in _JOBS:
            return _JOBS[job_id]
    job_file = JOBS_ROOT / job_id / "job.json"
    if job_file.exists():
        state = json.loads(job_file.read_text(encoding="utf-8"))
        with _JOBS_LOCK:
            _JOBS[job_id] = state
        return state
    return None


def _run_analysis_job(
    job_id: str,
    input_path: Path,
    mask_path: Path,
    pdf_path: Path,
    prob_threshold: float,
    min_lesion_voxels: int,
    original_filename: str,
) -> None:
    """Execute 3D inference and generate the PDF clinical-quantitative report."""
    _save_job_state(
        job_id,
        {
            "job_id": job_id,
            "status": "processing",
            "error": None,
            "result": None,
            "input_path": str(input_path),
            "mask_path": str(mask_path),
            "pdf_path": str(pdf_path),
            "original_filename": original_filename,
        },
    )
    try:
        engine = get_engine()
        if engine is None or not engine.model_loaded:
            raise RuntimeError(_ENGINE_ERROR or "Inference engine is not loaded.")

        result = engine.predict(
            input_path=input_path,
            output_mask_path=mask_path,
            prob_threshold=prob_threshold,
            min_lesion_voxels=min_lesion_voxels,
        )
        generate_pdf_report(
            job_id=job_id,
            input_path=input_path,
            mask_path=mask_path,
            result=result,
            output_pdf_path=pdf_path,
            params={
                "filename": original_filename,
                "prob_threshold": prob_threshold,
                "min_lesion_voxels": min_lesion_voxels,
            },
        )
        _save_job_state(
            job_id,
            {
                "job_id": job_id,
                "status": "completed",
                "error": None,
                "result": result,
                "input_path": str(input_path),
                "mask_path": str(mask_path),
                "pdf_path": str(pdf_path),
                "original_filename": original_filename,
            },
        )
    except Exception as exc:
        logger.exception("Job %s failed: %s", job_id, exc)
        _save_job_state(
            job_id,
            {
                "job_id": job_id,
                "status": "failed",
                "error": str(exc),
                "result": None,
                "input_path": str(input_path),
                "mask_path": str(mask_path),
                "pdf_path": str(pdf_path),
                "original_filename": original_filename,
            },
        )


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_engine()
    yield


app = FastAPI(
    title="Migraine WMH Segmentation API",
    description="Production REST API and WebGL neuroimaging platform for 3D T2-FLAIR WMH analysis.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the WebGL SPA entrypoint."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(path=str(index_path), media_type="text/html")


@app.get("/api/v1/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Report backend device and model readiness."""
    engine = get_engine()
    if engine is None:
        return HealthResponse(status="ok", device="unavailable", model_loaded=False)
    return HealthResponse(
        status="ok",
        device=str(engine.device),
        model_loaded=bool(engine.model_loaded),
    )


@app.post("/api/v1/analyze", response_model=AnalyzeQueueResponse)
async def analyze(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    prob_threshold: float = Form(0.5),
    min_lesion_voxels: int = Form(3),
) -> AnalyzeQueueResponse:
    """Upload a 3D T2-FLAIR NIfTI volume and queue asynchronous WMH segmentation."""
    filename = Path(file.filename or "scan.nii.gz").name
    lower_name = filename.lower()
    if not (lower_name.endswith(".nii.gz") or lower_name.endswith(".nii")):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Upload a .nii or .nii.gz NIfTI volume.",
        )

    if not (0.0 < prob_threshold < 1.0):
        raise HTTPException(status_code=400, detail="prob_threshold must be between 0 and 1.")
    if min_lesion_voxels < 1:
        raise HTTPException(status_code=400, detail="min_lesion_voxels must be >= 1.")

    job_id = uuid.uuid4().hex
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    ext = ".nii.gz" if lower_name.endswith(".nii.gz") else ".nii"
    input_path = job_dir / f"input{ext}"
    mask_path = job_dir / "mask.nii.gz"
    pdf_path = job_dir / "report.pdf"

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded NIfTI file is empty.")
    input_path.write_bytes(contents)

    _save_job_state(
        job_id,
        {
            "job_id": job_id,
            "status": "queued",
            "error": None,
            "result": None,
            "input_path": str(input_path),
            "mask_path": str(mask_path),
            "pdf_path": str(pdf_path),
            "original_filename": filename,
        },
    )

    background_tasks.add_task(
        _run_analysis_job,
        job_id,
        input_path,
        mask_path,
        pdf_path,
        float(prob_threshold),
        int(min_lesion_voxels),
        filename,
    )
    return AnalyzeQueueResponse(job_id=job_id, status="queued")


@app.get("/api/v1/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str) -> JobStatusResponse:
    """Return current status and quantitative results for a segmentation job."""
    state = _load_job_state(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return JobStatusResponse(
        job_id=state["job_id"],
        status=state["status"],
        error=state.get("error"),
        result=state.get("result"),
    )


@app.get("/api/v1/jobs/{job_id}/input")
async def get_job_input(job_id: str) -> FileResponse:
    """Download or stream the original uploaded NIfTI volume."""
    state = _load_job_state(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    input_path = Path(state["input_path"])
    if not input_path.exists():
        raise HTTPException(status_code=404, detail="Input volume not found.")
    media = "application/gzip" if input_path.name.endswith(".gz") else "application/octet-stream"
    return FileResponse(
        path=str(input_path),
        media_type=media,
        filename=state.get("original_filename") or input_path.name,
    )


@app.get("/api/v1/jobs/{job_id}/mask")
async def get_job_mask(job_id: str) -> FileResponse:
    """Download or stream the predicted WMH binary mask (.nii.gz)."""
    state = _load_job_state(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    mask_path = Path(state["mask_path"])
    if not mask_path.exists():
        raise HTTPException(status_code=404, detail="Predicted mask is not ready yet.")
    return FileResponse(
        path=str(mask_path),
        media_type="application/gzip",
        filename=f"wmh_mask_{job_id[:8]}.nii.gz",
    )


@app.get("/api/v1/jobs/{job_id}/report.pdf")
async def get_job_report(job_id: str) -> FileResponse:
    """Download the generated clinical-quantitative PDF report."""
    state = _load_job_state(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    pdf_path = Path(state["pdf_path"])
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="PDF report is not ready yet.")
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=f"wmh_report_{job_id[:8]}.pdf",
    )
