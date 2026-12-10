"""FastAPI backend serving the WebGL frontend, REST inference API, QC filter, cohort batch & PDF reports."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.report import generate_pdf_report  # noqa: E402
from api.schemas import (  # noqa: E402
    AnalyzeQueueResponse,
    BatchItemStatus,
    BatchStatusResponse,
    FilterLesionsRequest,
    HealthResponse,
    JobStatusResponse,
)
from src.dicom_utils import (  # noqa: E402
    convert_dicom_blobs_to_nifti,
    extract_flair_nifti_from_zip,
    is_dicom_bytes,
    is_dicom_filename,
)
from src.inference_engine import WMHInferenceEngine, recompute_filtered_result  # noqa: E402

logger = logging.getLogger("wmh.api")

FRONTEND_DIR = ROOT / "frontend"
FRONTEND_DIR.mkdir(parents=True, exist_ok=True)

JOBS_ROOT = Path(os.environ.get("WMH_JOBS_DIR", "/tmp/wmh_jobs"))
JOBS_ROOT.mkdir(parents=True, exist_ok=True)
BATCHES_ROOT = JOBS_ROOT / "batches"
BATCHES_ROOT.mkdir(parents=True, exist_ok=True)

_PREFERRED_DEFAULT_CKPT = (
    str(ROOT / "checkpoints" / "best_model_segresnet.pth")
    if (ROOT / "checkpoints" / "best_model_segresnet.pth").exists()
    else str(ROOT / "checkpoints" / "best_model.pth")
)
DEFAULT_CHECKPOINT = os.environ.get("WMH_CHECKPOINT_PATH") or _PREFERRED_DEFAULT_CKPT
DEFAULT_DEVICE = os.environ.get("WMH_DEVICE") or "auto"

MAX_UPLOAD_BYTES = int(os.environ.get("WMH_MAX_UPLOAD_BYTES", str(512 * 1024 * 1024)))
MAX_ZIP_UNCOMPRESSED_BYTES = int(os.environ.get("WMH_MAX_ZIP_UNCOMPRESSED_BYTES", str(1024 * 1024 * 1024)))
MAX_ZIP_FILES = int(os.environ.get("WMH_MAX_ZIP_FILES", "4000"))
MAX_ZIP_MEMBER_BYTES = int(os.environ.get("WMH_MAX_ZIP_MEMBER_BYTES", str(128 * 1024 * 1024)))

_HEX_ID_RE = re.compile(r"^[0-9a-f]{32}$")

_ENGINE_LOCK = threading.Lock()
_ENGINE: WMHInferenceEngine | None = None
_ENGINE_ERROR: str | None = None

_JOBS_LOCK = threading.Lock()
_JOB_FILE_LOCKS: dict[str, threading.Lock] = {}
_JOBS: dict[str, dict[str, Any]] = {}
_BATCHES: dict[str, dict[str, Any]] = {}


def _is_valid_hex_id(val: str) -> bool:
    return bool(_HEX_ID_RE.fullmatch(val or ""))


def _get_job_lock(job_id: str) -> threading.Lock:
    with _JOBS_LOCK:
        lock = _JOB_FILE_LOCKS.get(job_id)
        if lock is None:
            lock = threading.Lock()
            _JOB_FILE_LOCKS[job_id] = lock
        return lock


def get_engine() -> WMHInferenceEngine | None:
    """Return the singleton WMHInferenceEngine, loading it on first access."""
    global _ENGINE, _ENGINE_ERROR
    if _ENGINE is not None:
        return _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is not None:
            return _ENGINE
        try:
            ckpt = os.environ.get("WMH_CHECKPOINT_PATH") or DEFAULT_CHECKPOINT
            dev = os.environ.get("WMH_DEVICE") or DEFAULT_DEVICE
            _ENGINE = WMHInferenceEngine(
                checkpoint_path=ckpt,
                device=dev,
            )
            _ENGINE_ERROR = None
            logger.info(
                "Loaded WMHInferenceEngine on device=%s from %s (sha256=%s)",
                _ENGINE.device,
                _ENGINE.checkpoint_path,
                _ENGINE.checkpoint_sha256[:12],
            )
        except Exception as exc:
            _ENGINE_ERROR = str(exc)
            logger.exception("Failed to initialize WMHInferenceEngine: %s", exc)
            return None
    return _ENGINE


def _save_job_state(job_id: str, state: dict[str, Any]) -> None:
    """Persist job state both in memory and to /tmp/wmh_jobs/{job_id}/job.json."""
    if not _is_valid_hex_id(job_id):
        raise ValueError(f"Invalid job ID: {job_id!r}")
    job_file = JOBS_ROOT / job_id / "job.json"
    job_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = job_file.with_suffix(".json.tmp")
    payload = json.dumps(state, indent=2)
    with _JOBS_LOCK:
        _JOBS[job_id] = state
        tmp_file.write_text(payload, encoding="utf-8")
        tmp_file.replace(job_file)


def _load_job_state(job_id: str) -> dict[str, Any] | None:
    """Retrieve job state from memory or disk."""
    if not _is_valid_hex_id(job_id):
        return None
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


def _save_batch_state(batch_id: str, state: dict[str, Any]) -> None:
    if not _is_valid_hex_id(batch_id):
        raise ValueError(f"Invalid batch ID: {batch_id!r}")
    batch_file = BATCHES_ROOT / f"{batch_id}.json"
    batch_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = batch_file.with_suffix(".json.tmp")
    payload = json.dumps(state, indent=2)
    with _JOBS_LOCK:
        _BATCHES[batch_id] = state
        tmp_file.write_text(payload, encoding="utf-8")
        tmp_file.replace(batch_file)


def _load_batch_state(batch_id: str) -> dict[str, Any] | None:
    if not _is_valid_hex_id(batch_id):
        return None
    with _JOBS_LOCK:
        if batch_id in _BATCHES:
            return _BATCHES[batch_id]
    batch_file = BATCHES_ROOT / f"{batch_id}.json"
    if batch_file.exists():
        state = json.loads(batch_file.read_text(encoding="utf-8"))
        with _JOBS_LOCK:
            _BATCHES[batch_id] = state
        return state
    return None


def _job_ttl_seconds() -> float:
    """Retention period for finished jobs (``WMH_JOB_TTL_HOURS``, default 24h; <= 0 disables cleanup)."""
    try:
        return float(os.environ.get("WMH_JOB_TTL_HOURS", "24")) * 3600.0
    except ValueError:
        return 24.0 * 3600.0


def _cleanup_interval_seconds() -> float:
    try:
        return max(30.0, float(os.environ.get("WMH_CLEANUP_INTERVAL_MIN", "15")) * 60.0)
    except ValueError:
        return 15.0 * 60.0


def _last_activity(path: Path) -> float:
    """Newest mtime among a directory and its top-level entries (or the file mtime)."""
    try:
        latest = path.stat().st_mtime
        if path.is_dir():
            for child in path.iterdir():
                try:
                    latest = max(latest, child.stat().st_mtime)
                except OSError:
                    continue
        return latest
    except OSError:
        return time.time()


def cleanup_expired_jobs(ttl_seconds: float, now: float | None = None) -> dict[str, int]:
    """Delete job directories / batch files idle for longer than ``ttl_seconds`` (PHI hygiene + disk space).

    Jobs still ``queued``/``processing`` are only reclaimed after twice the TTL (orphans of a crashed worker).
    """
    removed = {"jobs": 0, "batches": 0}
    if ttl_seconds <= 0:
        return removed
    now = time.time() if now is None else now

    for job_dir in list(JOBS_ROOT.iterdir()) if JOBS_ROOT.exists() else []:
        job_id = job_dir.name
        if not job_dir.is_dir() or not _is_valid_hex_id(job_id):
            continue
        age = now - _last_activity(job_dir)
        if age <= ttl_seconds:
            continue
        with _JOBS_LOCK:
            cached = _JOBS.get(job_id)
        if cached and cached.get("status") in ("queued", "processing") and age <= 2 * ttl_seconds:
            continue
        lock = _get_job_lock(job_id)
        if not lock.acquire(blocking=False):
            continue
        try:
            shutil.rmtree(job_dir, ignore_errors=True)
        finally:
            lock.release()
        with _JOBS_LOCK:
            _JOBS.pop(job_id, None)
            _JOB_FILE_LOCKS.pop(job_id, None)
        removed["jobs"] += 1

    for batch_file in list(BATCHES_ROOT.glob("*.json*")) if BATCHES_ROOT.exists() else []:
        stem = batch_file.name.split(".")[0]
        if not batch_file.is_file() or not _is_valid_hex_id(stem):
            continue
        if now - _last_activity(batch_file) <= ttl_seconds:
            continue
        try:
            batch_file.unlink()
        except OSError:
            continue
        with _JOBS_LOCK:
            _BATCHES.pop(stem, None)
        removed["batches"] += 1

    if removed["jobs"] or removed["batches"]:
        logger.info("TTL cleanup removed %d job(s) and %d batch file(s).", removed["jobs"], removed["batches"])
    return removed


async def _cleanup_loop() -> None:
    while True:
        try:
            await asyncio.to_thread(cleanup_expired_jobs, _job_ttl_seconds())
        except Exception:  # pragma: no cover - never let housekeeping kill the server
            logger.exception("TTL cleanup failed")
        await asyncio.sleep(_cleanup_interval_seconds())


_SKIP_DIR_PARTS = {"", ".", "/", "anat", "pre", "orig", "flair", "training", "test", "images", "scans"}
_EXCLUDED_NIFTI_TOKENS = frozenset({
    "label",
    "labels",
    "mask",
    "masks",
    "seg",
    "segmentation",
    "pred",
    "prob",
    "3dt1",
    "t1",
    "t1w",
})


def is_valid_flair_filename(member_path: str) -> bool:
    """Return True if a NIfTI path appears to be an anatomical T2-FLAIR scan rather than T1 or a mask."""
    norm = member_path.replace("\\", "/").strip("/")
    low_path = f"/{norm.lower()}"
    low_name = Path(norm).name.lower()
    if low_name.endswith(".nii.gz"):
        stem = low_name[:-7]
    elif low_name.endswith(".nii"):
        stem = low_name[:-4]
    else:
        return False

    tokens = {tok for tok in re.split(r"[_\-\s.]+", stem) if tok}
    if tokens & _EXCLUDED_NIFTI_TOKENS:
        return False
    if "wmh" in tokens and "flair" not in tokens:
        return False
    if "/t1." in low_path:
        return False
    return True


def extract_subject_id(rel_path: str) -> str:
    """Extract a clean BIDS subject ID (e.g. 'sub-01', 'Utrecht_49') or fallback stem from a path."""
    norm = rel_path.replace("\\", "/").strip("/")
    match = re.search(r"(sub-[A-Za-z0-9]+)", norm)
    if match:
        return match.group(1)

    p = Path(norm)
    meaningful = [part for part in reversed(p.parent.parts) if part.lower() not in _SKIP_DIR_PARTS]
    if meaningful:
        subj = meaningful[0]
        if subj.isdigit() and len(meaningful) > 1:
            return f"{meaningful[1]}_{subj}"
        return subj

    name = p.name
    for suffix in (".nii.gz", ".nii"):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return p.stem


def _run_analysis_job(
    job_id: str,
    input_path: Path,
    mask_path: Path,
    labels_path: Path,
    pdf_path: Path,
    prob_threshold: float,
    min_lesion_voxels: int,
    skull_strip: bool,
    original_filename: str,
    tta: bool = False,
) -> None:
    """Execute 3D inference and generate the PDF clinical-quantitative report."""
    job_dir = input_path.parent
    base_result_path = job_dir / "base_result.json"
    brain_mask_path = job_dir / "brain_mask.nii.gz"

    base_state = {
        "job_id": job_id,
        "status": "processing",
        "stage": "ingestion",
        "stage_label": "Loading & validating T2-FLAIR volume",
        "progress_pct": 10,
        "error": None,
        "result": None,
        "input_path": str(input_path),
        "mask_path": str(mask_path),
        "labels_path": str(labels_path),
        "brain_mask_path": str(brain_mask_path),
        "base_result_path": str(base_result_path),
        "pdf_path": str(pdf_path),
        "original_filename": original_filename,
        "prob_threshold": prob_threshold,
        "min_lesion_voxels": min_lesion_voxels,
        "skull_strip": skull_strip,
        "tta": bool(tta),
    }
    _save_job_state(job_id, base_state)

    def _on_progress(stage: str, label: str, pct: int) -> None:
        base_state["stage"] = stage
        base_state["stage_label"] = label
        base_state["progress_pct"] = int(pct)
        _save_job_state(job_id, {**base_state})

    try:
        engine = get_engine()
        if engine is None or not engine.model_loaded:
            raise RuntimeError(_ENGINE_ERROR or "Inference engine is not loaded.")

        result = engine.predict(
            input_path=input_path,
            output_mask_path=mask_path,
            prob_threshold=prob_threshold,
            min_lesion_voxels=min_lesion_voxels,
            skull_strip=skull_strip,
            output_labels_path=labels_path,
            output_brain_mask_path=brain_mask_path,
            tta=bool(tta),
            progress_callback=_on_progress,
        )
        base_result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

        _on_progress("report", "Generating multiplanar PDF report", 92)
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
                "skull_strip": skull_strip,
                "tta": bool(tta),
            },
        )
        _save_job_state(
            job_id,
            {
                **base_state,
                "status": "completed",
                "stage": "completed",
                "stage_label": "Analysis complete",
                "progress_pct": 100,
                "error": None,
                "result": result,
            },
        )
    except Exception as exc:
        logger.exception("Job %s failed: %s", job_id, exc)
        _save_job_state(
            job_id,
            {
                **base_state,
                "status": "failed",
                "stage": "failed",
                "stage_label": "Analysis failed",
                "error": str(exc),
                "result": None,
            },
        )


def _run_batch_job(batch_id: str, job_specs: list[dict[str, Any]]) -> None:
    """Process every scan in a cohort batch sequentially."""
    for spec in job_specs:
        _run_analysis_job(
            job_id=spec["job_id"],
            input_path=Path(spec["input_path"]),
            mask_path=Path(spec["mask_path"]),
            labels_path=Path(spec["labels_path"]),
            pdf_path=Path(spec["pdf_path"]),
            prob_threshold=spec["prob_threshold"],
            min_lesion_voxels=spec["min_lesion_voxels"],
            skull_strip=spec["skull_strip"],
            original_filename=spec["original_filename"],
            tta=bool(spec.get("tta", False)),
        )


def _build_batch_response(batch_state: dict[str, Any]) -> BatchStatusResponse:
    items: list[BatchItemStatus] = []
    completed = 0
    failed = 0
    processing = 0

    for entry in batch_state["items"]:
        jstate = _load_job_state(entry["job_id"])
        status = jstate["status"] if jstate else "queued"
        error = jstate.get("error") if jstate else None
        result = jstate.get("result") if jstate else None
        summary = result.get("summary") if isinstance(result, dict) else None

        if status == "completed":
            completed += 1
        elif status == "failed":
            failed += 1
        elif status == "processing":
            processing += 1

        items.append(
            BatchItemStatus(
                subject_id=entry["subject_id"],
                job_id=entry["job_id"],
                filename=entry["filename"],
                status=status,
                error=error,
                summary=summary,
            )
        )

    total = len(items)
    if completed + failed == total and total > 0:
        batch_status = "failed" if completed == 0 and failed == total else "completed"
    elif processing > 0 or completed > 0 or failed > 0:
        batch_status = "processing"
    else:
        batch_status = "queued"

    return BatchStatusResponse(
        batch_id=batch_state["batch_id"],
        status=batch_status,
        total_subjects=total,
        completed_subjects=completed,
        failed_subjects=failed,
        items=items,
    )


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_engine()
    cleanup_task = asyncio.create_task(_cleanup_loop()) if _job_ttl_seconds() > 0 else None
    try:
        yield
    finally:
        if cleanup_task is not None:
            cleanup_task.cancel()


app = FastAPI(
    title="NeuroWMH Segmentation API",
    description="Production REST API and WebGL neuroimaging platform for 3D T2-FLAIR WMH analysis.",
    version="2.1.0",
    lifespan=lifespan,
)

_CORS_ORIGINS = [o.strip() for o in os.environ.get("WMH_CORS_ORIGINS", "*").split(",") if o.strip()] or ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=(_CORS_ORIGINS != ["*"]),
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


@app.get("/favicon.ico", include_in_schema=False)
async def serve_favicon() -> FileResponse:
    """Serve the workstation favicon."""
    fav_ico = FRONTEND_DIR / "favicon.ico"
    if fav_ico.exists():
        return FileResponse(path=str(fav_ico), media_type="image/x-icon")
    fav_svg = FRONTEND_DIR / "favicon.svg"
    if fav_svg.exists():
        return FileResponse(path=str(fav_svg), media_type="image/svg+xml")
    raise HTTPException(status_code=404, detail="Favicon not found.")


@app.get("/api/v1/demo-scan")
async def get_demo_scan() -> FileResponse:
    """Serve a lightweight synthetic 3D FLAIR volume with simulated lesions for quick evaluation."""
    demo_file = Path("/tmp/demo_flair.nii.gz")
    if not demo_file.exists():
        cand = ROOT / "data" / "synthetic" / "subject_001" / "flair.nii.gz"
        if cand.exists():
            shutil.copyfile(cand, demo_file)
        else:
            from src.generate_dummy_data import build_affine, save_nifti, synthesize_subject
            rng = np.random.default_rng(42)
            shape = (96, 128, 80)
            spacing = (1.5, 1.2, 1.5)
            affine = build_affine(shape, spacing)
            image, _, _ = synthesize_subject(rng, shape, spacing, (5, 12))
            save_nifti(image, affine, demo_file, np.float32)

    return FileResponse(
        path=str(demo_file),
        media_type="application/gzip",
        filename="demo_flair_subject.nii.gz",
        headers={"Cache-Control": "public, max-age=3600"},
    )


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


def _create_queued_job(
    filename: str,
    raw_bytes: bytes,
    prob_threshold: float,
    min_lesion_voxels: int,
    skull_strip: bool,
    tta: bool = False,
) -> dict[str, Any]:
    lower_name = Path(filename).name.lower()
    ext = ".nii.gz" if lower_name.endswith(".nii.gz") else ".nii"

    job_id = uuid.uuid4().hex
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    input_path = job_dir / f"input{ext}"
    mask_path = job_dir / "mask.nii.gz"
    labels_path = job_dir / "labels.nii.gz"
    pdf_path = job_dir / "report.pdf"
    input_path.write_bytes(raw_bytes)

    state = {
        "job_id": job_id,
        "status": "queued",
        "stage": "queued",
        "stage_label": "Queued for 3D segmentation",
        "progress_pct": 5,
        "error": None,
        "result": None,
        "input_path": str(input_path),
        "mask_path": str(mask_path),
        "labels_path": str(labels_path),
        "pdf_path": str(pdf_path),
        "original_filename": Path(filename).name,
        "prob_threshold": float(prob_threshold),
        "min_lesion_voxels": int(min_lesion_voxels),
        "skull_strip": bool(skull_strip),
        "tta": bool(tta),
    }
    _save_job_state(job_id, state)
    return state


def _upload_limits() -> tuple[int, int, int, int]:
    return (
        int(os.environ.get("WMH_MAX_UPLOAD_BYTES", str(MAX_UPLOAD_BYTES))),
        int(os.environ.get("WMH_MAX_ZIP_UNCOMPRESSED_BYTES", str(MAX_ZIP_UNCOMPRESSED_BYTES))),
        int(os.environ.get("WMH_MAX_ZIP_FILES", str(MAX_ZIP_FILES))),
        int(os.environ.get("WMH_MAX_ZIP_MEMBER_BYTES", str(MAX_ZIP_MEMBER_BYTES))),
    )


async def _read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an UploadFile in chunks without exceeding max_bytes."""
    if max_bytes <= 0:
        raise HTTPException(status_code=413, detail="Uploaded payload exceeds maximum allowed size.")
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file '{upload.filename or 'upload'}' exceeds maximum allowed size ({max_bytes} bytes).",
            )
        chunks.append(chunk)
    return b"".join(chunks)


@app.post("/api/v1/analyze", response_model=AnalyzeQueueResponse)
async def analyze(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    prob_threshold: float = Form(0.45),
    min_lesion_voxels: int = Form(3),
    skull_strip: bool = Form(False),
    tta: bool = Form(False),
) -> AnalyzeQueueResponse:
    """Upload a 3D T2-FLAIR NIfTI volume or single-exam DICOM .zip archive and queue segmentation."""
    filename = Path(file.filename or "scan.nii.gz").name
    lower_name = filename.lower()
    is_nifti = lower_name.endswith(".nii.gz") or lower_name.endswith(".nii")
    is_zip = lower_name.endswith(".zip")
    if is_dicom_filename(filename):
        raise HTTPException(
            status_code=400,
            detail="A single 2D DICOM slice cannot form a 3D MRI volume. Upload a DICOM .zip archive or drop multiple .dcm slices together.",
        )
    if not (is_nifti or is_zip):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Upload a .nii, .nii.gz NIfTI volume, or a clinical DICOM .zip archive.",
        )
    if not (0.0 < prob_threshold < 1.0):
        raise HTTPException(status_code=400, detail="prob_threshold must be between 0 and 1.")
    if min_lesion_voxels < 1:
        raise HTTPException(status_code=400, detail="min_lesion_voxels must be >= 1.")

    max_upload, max_zip_bytes, max_zip_files, max_zip_member = _upload_limits()
    contents = await _read_upload_limited(file, max_upload)
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if is_zip:
        try:
            converted = await asyncio.to_thread(
                extract_flair_nifti_from_zip,
                contents,
                archive_name=filename,
                max_files=max_zip_files,
                max_total_uncompressed_bytes=max_zip_bytes,
                max_member_bytes=max_zip_member,
            )
        except zipfile.BadZipFile as exc:
            raise HTTPException(status_code=400, detail=f"Invalid .zip archive '{filename}': {exc}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if len(converted) > 1:
            raise HTTPException(
                status_code=400,
                detail="Archive contains multiple patient studies; submit it via POST /api/v1/batch.",
            )
        filename = converted[0].filename
        contents = converted[0].nifti_bytes

    job_state = _create_queued_job(
        filename=filename,
        raw_bytes=contents,
        prob_threshold=prob_threshold,
        min_lesion_voxels=min_lesion_voxels,
        skull_strip=skull_strip,
        tta=bool(tta),
    )

    background_tasks.add_task(
        _run_analysis_job,
        job_state["job_id"],
        Path(job_state["input_path"]),
        Path(job_state["mask_path"]),
        Path(job_state["labels_path"]),
        Path(job_state["pdf_path"]),
        float(prob_threshold),
        int(min_lesion_voxels),
        bool(skull_strip),
        filename,
        bool(tta),
    )
    return AnalyzeQueueResponse(job_id=job_state["job_id"], status="queued")


@app.get("/api/v1/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str) -> JobStatusResponse:
    """Return current status, pipeline stage, and quantitative results for a segmentation job."""
    state = _load_job_state(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return JobStatusResponse(
        job_id=state["job_id"],
        status=state["status"],
        stage=state.get("stage"),
        stage_label=state.get("stage_label"),
        progress_pct=state.get("progress_pct"),
        original_filename=state.get("original_filename"),
        error=state.get("error"),
        result=state.get("result"),
    )


@app.post("/api/v1/jobs/{job_id}/filter", response_model=JobStatusResponse)
def filter_job_lesions(job_id: str, payload: FilterLesionsRequest) -> JobStatusResponse:
    """Human-in-the-Loop QC: filter lesions by approved IDs and regenerate mask/JSON/PDF."""
    state = _load_job_state(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    if state.get("status") != "completed" or not state.get("result"):
        raise HTTPException(status_code=400, detail="Job must be completed before QC filtering.")

    base_result_path = Path(state.get("base_result_path") or (JOBS_ROOT / job_id / "base_result.json"))
    if base_result_path.exists():
        base_result = json.loads(base_result_path.read_text(encoding="utf-8"))
    else:
        base_result = state["result"]

    engine = get_engine()
    thresholds = engine.cfg["inference"].get("lesion_load_thresholds_mm3") if engine else None

    labels_path = Path(state.get("labels_path") or (JOBS_ROOT / job_id / "labels.nii.gz"))
    mask_path = Path(state["mask_path"])
    pdf_path = Path(state["pdf_path"])
    input_path = Path(state["input_path"])

    with _get_job_lock(job_id):
        filtered_result = recompute_filtered_result(
            base_result=base_result,
            approved_lesion_ids=payload.approved_lesion_ids,
            labels_nii_path=labels_path,
            output_mask_path=mask_path,
            thresholds=thresholds,
        )
        (mask_path.parent / "viewer_mask.nii.gz").unlink(missing_ok=True)

        generate_pdf_report(
            job_id=job_id,
            input_path=input_path,
            mask_path=mask_path,
            result=filtered_result,
            output_pdf_path=pdf_path,
            params={
                "filename": state.get("original_filename", input_path.name),
                "prob_threshold": state.get("prob_threshold", 0.45),
                "min_lesion_voxels": state.get("min_lesion_voxels", 3),
                "skull_strip": state.get("skull_strip", False),
                "tta": state.get("tta", False),
            },
        )

        updated_state = {**state, "result": filtered_result}
        _save_job_state(job_id, updated_state)

    return JobStatusResponse(
        job_id=job_id,
        status=updated_state["status"],
        stage=updated_state.get("stage"),
        stage_label=updated_state.get("stage_label"),
        progress_pct=updated_state.get("progress_pct"),
        original_filename=updated_state.get("original_filename"),
        error=updated_state.get("error"),
        result=filtered_result,
    )


def _extract_batch_entries_from_zip(
    content: bytes,
    raw_name: str,
    max_files: int,
    max_total_uncompressed_bytes: int,
    max_member_bytes: int,
) -> list[tuple[str, str, bytes]]:
    entries: list[tuple[str, str, bytes]] = []
    nifti_found = 0
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        candidates: list[tuple[zipfile.ZipInfo, str]] = []
        subjects_with_pre: set[str] = set()
        file_count = 0
        total_uncompressed = 0
        for info in sorted(zf.infolist(), key=lambda x: x.filename):
            if info.is_dir():
                continue
            member_name = info.filename.replace("\\", "/")
            if "__MACOSX/" in member_name or Path(member_name).name.startswith("._"):
                continue
            if ".." in Path(member_name).parts:
                continue
            file_count += 1
            if file_count > max_files:
                raise ValueError(f"Archive '{raw_name}' exceeds maximum file limit ({max_files}).")
            if info.file_size > max_member_bytes:
                raise ValueError(f"Archive member '{member_name}' exceeds maximum size ({max_member_bytes} bytes).")
            if total_uncompressed + info.file_size > max_total_uncompressed_bytes:
                raise ValueError(
                    f"Archive '{raw_name}' exceeds maximum uncompressed size ({max_total_uncompressed_bytes} bytes)."
                )
            total_uncompressed += info.file_size
            if not is_valid_flair_filename(member_name):
                continue
            mp = Path(member_name)
            if mp.parent.name.lower() == "pre":
                subjects_with_pre.add(str(mp.parent.parent))
            candidates.append((info, member_name))

        actual_total = 0
        for info, member_name in candidates:
            mp = Path(member_name)
            if mp.parent.name.lower() == "orig" and str(mp.parent.parent) in subjects_with_pre:
                continue
            member_bytes = zf.read(info)
            if len(member_bytes) > max_member_bytes:
                raise ValueError(f"Archive member '{member_name}' exceeds maximum size ({max_member_bytes} bytes).")
            actual_total += len(member_bytes)
            if actual_total > max_total_uncompressed_bytes:
                raise ValueError(
                    f"Archive '{raw_name}' exceeds maximum uncompressed size ({max_total_uncompressed_bytes} bytes)."
                )
            subj_id = extract_subject_id(member_name)
            entries.append((subj_id, mp.name, member_bytes))
            nifti_found += 1

    if nifti_found == 0:
        converted = extract_flair_nifti_from_zip(
            content,
            archive_name=raw_name,
            max_files=max_files,
            max_total_uncompressed_bytes=max_total_uncompressed_bytes,
            max_member_bytes=max_member_bytes,
        )
        for conv in converted:
            entries.append((conv.subject_id, conv.filename, conv.nifti_bytes))
    return entries


@app.post("/api/v1/batch", response_model=BatchStatusResponse)
async def submit_batch(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    prob_threshold: float = Form(0.45),
    min_lesion_voxels: int = Form(3),
    skull_strip: bool = Form(False),
    tta: bool = Form(False),
) -> BatchStatusResponse:
    """Upload multiple NIfTI scans or a BIDS-structured .zip archive for cohort batch processing."""
    if not (0.0 < prob_threshold < 1.0):
        raise HTTPException(status_code=400, detail="prob_threshold must be between 0 and 1.")
    if min_lesion_voxels < 1:
        raise HTTPException(status_code=400, detail="min_lesion_voxels must be >= 1.")

    max_upload, max_zip_bytes, max_zip_files, max_zip_member = _upload_limits()
    total_upload_bytes = 0
    discovered: list[tuple[str, str, bytes]] = []
    loose_dicom_blobs: list[tuple[str, bytes]] = []
    for upload in files:
        raw_name = upload.filename or "scan.nii.gz"
        lower_name = raw_name.lower()
        content = await _read_upload_limited(upload, max_upload - total_upload_bytes)
        total_upload_bytes += len(content)
        if not content:
            continue

        if lower_name.endswith(".zip"):
            try:
                zip_entries = await asyncio.to_thread(
                    _extract_batch_entries_from_zip,
                    content,
                    raw_name,
                    max_zip_files,
                    max_zip_bytes,
                    max_zip_member,
                )
                discovered.extend(zip_entries)
            except zipfile.BadZipFile as exc:
                raise HTTPException(status_code=400, detail=f"Invalid .zip archive '{raw_name}': {exc}") from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        elif lower_name.endswith(".nii.gz") or lower_name.endswith(".nii"):
            if len(files) > 1 and not is_valid_flair_filename(raw_name):
                continue
            subj_id = extract_subject_id(raw_name)
            discovered.append((subj_id, Path(raw_name).name, content))
        elif is_dicom_filename(raw_name) or is_dicom_bytes(content):
            loose_dicom_blobs.append((raw_name, content))
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file '{raw_name}'. Upload .nii, .nii.gz, .dcm/.dicom slices, or .zip archives.",
            )

    if loose_dicom_blobs:
        try:
            converted_loose = await asyncio.to_thread(
                convert_dicom_blobs_to_nifti,
                loose_dicom_blobs,
                archive_label=Path(loose_dicom_blobs[0][0]).name,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        for conv in converted_loose:
            discovered.append((conv.subject_id, conv.filename, conv.nifti_bytes))

    if not discovered:
        raise HTTPException(
            status_code=400,
            detail="No valid NIfTI (.nii/.nii.gz) or 3D T2-FLAIR DICOM volumes found in uploaded files.",
        )

    # Disambiguate colliding subject IDs cleanly
    seen_counts: dict[str, int] = {}
    batch_items: list[dict[str, Any]] = []
    job_specs: list[dict[str, Any]] = []

    for base_subj, fname, raw_bytes in discovered:
        seen_counts[base_subj] = seen_counts.get(base_subj, 0) + 1
        subj_id = base_subj if seen_counts[base_subj] == 1 else f"{base_subj}_{seen_counts[base_subj]}"

        job_state = _create_queued_job(
            filename=fname,
            raw_bytes=raw_bytes,
            prob_threshold=prob_threshold,
            min_lesion_voxels=min_lesion_voxels,
            skull_strip=skull_strip,
            tta=bool(tta),
        )
        batch_items.append(
            {
                "subject_id": subj_id,
                "job_id": job_state["job_id"],
                "filename": fname,
            }
        )
        job_specs.append(job_state)

    batch_id = uuid.uuid4().hex
    batch_state = {"batch_id": batch_id, "items": batch_items}
    _save_batch_state(batch_id, batch_state)

    background_tasks.add_task(_run_batch_job, batch_id, job_specs)
    return _build_batch_response(batch_state)


@app.get("/api/v1/batch/{batch_id}", response_model=BatchStatusResponse)
async def get_batch_status(batch_id: str) -> BatchStatusResponse:
    """Return progress and per-subject biomarker summaries for a cohort batch."""
    batch_state = _load_batch_state(batch_id)
    if batch_state is None:
        raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' not found.")
    return _build_batch_response(batch_state)


def _csv_safe(val: Any) -> Any:
    """Neutralize spreadsheet formula-injection prefixes on untrusted string fields."""
    if isinstance(val, str) and val and val[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + val
    return val


@app.get("/api/v1/batch/{batch_id}/export.csv")
async def export_batch_csv(batch_id: str) -> Response:
    """Export a BIDS-ready cohort statistical CSV with FAIR provenance columns."""
    batch_state = _load_batch_state(batch_id)
    if batch_state is None:
        raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' not found.")

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "subject_id",
            "job_id",
            "filename",
            "status",
            "brain_volume_ml",
            "total_wmh_ml",
            "total_wmh_mm3",
            "normalized_wmh_pct",
            "pwmh_ml",
            "dwmh_ml",
            "left_wmh_ml",
            "right_wmh_ml",
            "asymmetry_index",
            "lesion_count",
            "mean_volume_mm3",
            "largest_lesion_mm3",
            "burden_level",
            "voxel_spacing_mm",
            "prob_threshold",
            "min_lesion_voxels",
            "skull_strip",
            "tta",
            "checkpoint_sha256",
        ]
    )

    for entry in batch_state["items"]:
        jstate = _load_job_state(entry["job_id"]) or {}
        status = jstate.get("status", "queued")
        res = jstate.get("result") or {}
        s = res.get("summary") or {}
        prov = res.get("provenance") or {}
        spacing = "x".join(str(v) for v in s.get("voxel_spacing_mm", [])) if s.get("voxel_spacing_mm") else ""

        writer.writerow(
            [
                _csv_safe(entry["subject_id"]),
                entry["job_id"],
                _csv_safe(entry["filename"]),
                status,
                s.get("brain_volume_ml", ""),
                s.get("total_volume_ml", ""),
                s.get("total_volume_mm3", ""),
                s.get("normalized_wmh_pct", ""),
                s.get("pwmh_ml", ""),
                s.get("dwmh_ml", ""),
                s.get("left_wmh_ml", ""),
                s.get("right_wmh_ml", ""),
                s.get("asymmetry_index", ""),
                s.get("lesion_count", ""),
                s.get("mean_volume_mm3", ""),
                s.get("largest_lesion_mm3", ""),
                s.get("burden_level", ""),
                spacing,
                prov.get("prob_threshold", jstate.get("prob_threshold", "")),
                prov.get("min_lesion_voxels", jstate.get("min_lesion_voxels", "")),
                prov.get("skull_strip", jstate.get("skull_strip", "")),
                prov.get("tta", jstate.get("tta", "")),
                prov.get("checkpoint_sha256", ""),
            ]
        )

    csv_bytes = output.getvalue().encode("utf-8")
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="wmh_cohort_{batch_id[:8]}.csv"',
            "Cache-Control": "no-store",
        },
    )


def _ensure_canonical_ras_nifti(src_path: Path, dst_path: Path, lock: threading.Lock | None = None) -> Path:
    """Return a canonical RAS NIfTI path for WebGL viewing, caching atomically at dst_path when reorientation is needed."""
    def _do() -> Path:
        img = nib.load(str(src_path))
        if nib.aff2axcodes(img.affine) == ("R", "A", "S"):
            return src_path
        if dst_path.exists() and dst_path.stat().st_mtime_ns >= src_path.stat().st_mtime_ns:
            return dst_path
        canon = nib.as_closest_canonical(img)
        canon.set_sform(canon.affine, code=1)
        canon.set_qform(canon.affine, code=1)
        ext = ".nii.gz" if dst_path.name.lower().endswith(".gz") else ".nii"
        tmp_path = dst_path.with_name(f".{dst_path.stem}.{uuid.uuid4().hex}{ext}")
        try:
            nib.save(canon, str(tmp_path))
            os.replace(tmp_path, dst_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return dst_path

    if lock is not None:
        with lock:
            return _do()
    return _do()


@app.get("/api/v1/jobs/{job_id}/input")
async def get_job_input(job_id: str, viewer: bool = False) -> FileResponse:
    """Download or stream the original uploaded NIfTI volume (or canonical RAS for WebGL viewer)."""
    state = _load_job_state(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    input_path = Path(state["input_path"])
    if not input_path.exists():
        raise HTTPException(status_code=404, detail="Input volume not found.")
    if viewer:
        viewer_ext = ".nii.gz" if input_path.name.lower().endswith(".gz") else ".nii"
        serve_path = await asyncio.to_thread(
            _ensure_canonical_ras_nifti,
            input_path,
            input_path.parent / f"viewer_input{viewer_ext}",
            _get_job_lock(job_id),
        )
    else:
        serve_path = input_path
    is_gz = serve_path.name.lower().endswith(".gz")
    media = "application/gzip" if is_gz else "application/octet-stream"
    orig_name = state.get("original_filename") or serve_path.name
    if is_gz and not orig_name.lower().endswith(".gz"):
        orig_name = f"{orig_name}.gz"
    elif not is_gz and orig_name.lower().endswith(".gz"):
        orig_name = orig_name[:-3]
    return FileResponse(
        path=str(serve_path),
        media_type=media,
        filename=orig_name,
    )


@app.get("/api/v1/jobs/{job_id}/mask")
async def get_job_mask(job_id: str, viewer: bool = False) -> FileResponse:
    """Download or stream the predicted WMH binary mask (.nii.gz)."""
    state = _load_job_state(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    mask_path = Path(state["mask_path"])
    if not mask_path.exists():
        raise HTTPException(status_code=404, detail="Predicted mask is not ready yet.")
    if viewer:
        serve_path = await asyncio.to_thread(
            _ensure_canonical_ras_nifti,
            mask_path,
            mask_path.parent / "viewer_mask.nii.gz",
            _get_job_lock(job_id),
        )
    else:
        serve_path = mask_path
    return FileResponse(
        path=str(serve_path),
        media_type="application/gzip",
        filename=f"wmh_mask_{job_id[:8]}.nii.gz",
        headers={"Cache-Control": "no-store"},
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
        headers={"Cache-Control": "no-store"},
    )
