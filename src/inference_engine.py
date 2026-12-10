"""Standalone 3D WMH inference engine, brain extraction, anatomical compartmentalization, and QC helpers.

Decoupled from Streamlit and web frameworks so it can be reused identically by:
- FastAPI backend (`api/main.py`)
- Streamlit dashboard (`app/app.py`, `app/dashboard.py`)
- CLI / Python scripts (`src/inference.py`)
"""

from __future__ import annotations

import copy
import hashlib
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cc3d
import nibabel as nib
import numpy as np
import scipy.ndimage as ndi
import torch
from monai.data import MetaTensor
from monai.inferers import sliding_window_inference
from monai.transforms import Compose, Invertd, InvertibleTransform, NormalizeIntensityd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import get_inference_transforms  # noqa: E402
from src.model import build_model  # noqa: E402
from src.utils import get_device, load_config, resolve_path  # noqa: E402

logger = logging.getLogger("wmh.engine")


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def voxel_volume_from_affine(affine: np.ndarray) -> float:
    """Physical volume (mm^3) of one voxel = |det| of the 3x3 linear block."""
    return float(abs(np.linalg.det(np.asarray(affine, dtype=np.float64)[:3, :3])))


def compute_burden_level(
    total_volume_mm3: float,
    thresholds: dict[str, float] | None = None,
) -> str:
    """Indicative, NON-validated stratification of the WMH lesion burden."""
    t = thresholds or {"low": 1000.0, "moderate": 5000.0}
    low_thresh = float(t.get("low", 1000.0))
    mod_thresh = float(t.get("moderate", 5000.0))
    if total_volume_mm3 < low_thresh:
        return "Low"
    if total_volume_mm3 < mod_thresh:
        return "Moderate"
    return "High"


def filter_wmh_clusters(
    prob: np.ndarray,
    brain_mask: np.ndarray,
    prob_threshold: float,
    min_lesion_voxels: int,
    voxel_vol: float,
    connectivity: int = 26,
) -> np.ndarray:
    """Threshold probability map and remove tiny dust while keeping confident ~3 mm^3 punctate foci."""
    masked_prob = prob * brain_mask.astype(np.float32)
    raw_min_vox = max(1, int(min_lesion_voxels))
    binary = np.ascontiguousarray(masked_prob >= float(prob_threshold)).astype(np.uint8)
    binary[~brain_mask] = 0

    if raw_min_vox <= 1:
        return binary

    cleaned = cc3d.dust(binary, threshold=raw_min_vox, connectivity=connectivity, in_place=False) > 0
    if raw_min_vox <= 3 and voxel_vol >= 2.5:
        # Monotonic thick-slice punctate preservation: retain high-confidence (>=0.55) ~3 mm^3 foci
        # while still dusting weak borderline noise in [prob_threshold, 0.55).
        punctate_thresh = max(float(prob_threshold), 0.55)
        punctate = (masked_prob >= punctate_thresh) & brain_mask
        return np.ascontiguousarray(cleaned | punctate, dtype=np.uint8)
    return np.ascontiguousarray(cleaned, dtype=np.uint8)


def validate_flair_volume(nii: nib.Nifti1Image) -> None:
    """Reject non-3D, non-finite, or discrete/binary label masks passed instead of a T2-FLAIR scan."""
    raw = np.squeeze(np.asarray(nii.dataobj))
    if raw.ndim != 3:
        raise ValueError(
            f"Invalid input: expected a 3D T2-FLAIR volume, got {raw.ndim}D shape {nii.shape}."
        )
    if not np.all(np.isfinite(raw)):
        raise ValueError("Invalid input: volume contains NaN or Inf values.")

    sample = raw[::4, ::4, ::4]
    if len(np.unique(sample)) < 15 and len(np.unique(raw)) < 15:
        raise ValueError(
            "Invalid input: uploaded file appears to be a binary/discrete mask rather than a T2-FLAIR MRI scan."
        )
    if bool(np.all(np.equal(np.mod(sample, 1), 0))):
        if (
            float(np.mean(raw == 0)) > 0.85
            and float(np.max(raw)) <= 500.0
            and bool(np.all(np.equal(np.mod(raw, 1), 0)))
        ):
            raise ValueError(
                "Invalid input: uploaded file appears to be a discrete label mask rather than a T2-FLAIR MRI scan."
            )


def save_mask(
    array: np.ndarray,
    reference: nib.Nifti1Image,
    path: str | Path,
    dtype: type = np.uint8,
) -> None:
    """Save a 3D volume on the reference grid, preserving affine and qform/sform headers."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = reference.header.copy()
    header.set_data_dtype(dtype)
    img = nib.Nifti1Image(np.asarray(array, dtype=dtype), reference.affine, header=header)
    img.header.set_slope_inter(1.0, 0.0)
    qform, qcode = reference.get_qform(coded=True)
    sform, scode = reference.get_sform(coded=True)
    if qform is not None:
        img.set_qform(qform, code=int(qcode))
    if sform is not None:
        img.set_sform(sform, code=int(scode))
    nib.save(img, str(out_path))


def compute_morphological_brain_mask(vol: np.ndarray, affine: np.ndarray | None = None) -> np.ndarray:
    """Estimate 3D intracranial brain parenchyma mask using p85-clipped Otsu and spacing-aware morphology."""
    data = np.asarray(vol, dtype=np.float32)
    if data.ndim > 3:
        data = np.squeeze(data)[..., 0] if np.squeeze(data).ndim > 3 else np.squeeze(data)

    pos_mask = data > 0
    pos = data[pos_mask]
    if pos.size == 0:
        return np.ones(data.shape[:3], dtype=bool)

    # Clip at p85 so bright subcutaneous fat/scalp tails do not pull Otsu above brain parenchyma
    p85 = float(np.percentile(pos, 85))
    clipped = np.clip(pos, 0.0, max(p85, 1e-3))
    hist, bin_edges = np.histogram(clipped, bins=256)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w1 = np.cumsum(hist).astype(np.float64)
    w2 = np.cumsum(hist[::-1])[::-1].astype(np.float64)
    m1 = np.cumsum(hist * bin_centers) / np.maximum(w1, 1.0)
    m2 = (np.cumsum((hist * bin_centers)[::-1]) / np.maximum(w2[::-1], 1.0))[::-1]
    var_between = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    if np.any(var_between > 0):
        otsu = float(bin_centers[int(np.argmax(var_between))])
    else:
        otsu = float(np.median(clipped))

    fg = data > (0.75 * otsu)
    if not np.any(fg):
        fg = pos_mask

    if affine is not None:
        rot = np.asarray(affine, dtype=np.float64)[:3, :3]
        zooms = np.linalg.norm(rot, axis=0)
    else:
        rot = None
        zooms = np.ones(3, dtype=np.float64)

    radii = [0 if z >= 2.0 else max(1, int(round(2.2 / max(z, 0.5)))) for z in zooms]
    if all(r == 0 for r in radii):
        radii = [1, 1, 0]
    rx, ry, rz = radii
    gx, gy, gz = np.ogrid[-rx : rx + 1, -ry : ry + 1, -rz : rz + 1]
    selem = (
        (0.0 if rx == 0 else (gx / rx) ** 2)
        + (0.0 if ry == 0 else (gy / ry) ** 2)
        + (0.0 if rz == 0 else (gz / rz) ** 2)
    ) <= 1.0

    eroded = ndi.binary_erosion(fg, structure=selem, iterations=2)
    if not np.any(eroded):
        eroded = fg

    comp, n_comp = cc3d.connected_components(
        np.ascontiguousarray(eroded, dtype=np.uint8),
        connectivity=6,
        return_N=True,
    )
    if n_comp > 0:
        counts = np.bincount(comp.ravel(), minlength=n_comp + 1)[1:]
        largest = comp == (int(np.argmax(counts)) + 1)
    else:
        largest = eroded

    dilated = ndi.binary_dilation(largest, structure=selem, iterations=2)
    closed = ndi.binary_closing(dilated, structure=selem, iterations=3)
    filled = ndi.binary_fill_holes(closed)
    thick_axis = int(np.argmax(zooms))
    for idx in range(filled.shape[thick_axis]):
        slc = [slice(None)] * 3
        slc[thick_axis] = idx
        filled[tuple(slc)] = ndi.binary_fill_holes(filled[tuple(slc)])
    filled = ndi.binary_fill_holes(filled)

    if not np.any(filled):
        return pos_mask

    if rot is not None:
        com_raw = ndi.center_of_mass(filled)
        if any(np.isnan(c) for c in com_raw):
            com_vox = np.array(filled.shape[:3], dtype=np.float64) / 2.0
        else:
            com_vox = np.asarray(com_raw, dtype=np.float64)
        sx, sy, sz = filled.shape[:3]
        ii, jj, kk = np.ogrid[:sx, :sy, :sz]
        di, dj, dk = ii - com_vox[0], jj - com_vox[1], kk - com_vox[2]
        dx = rot[0, 0] * di + rot[0, 1] * dj + rot[0, 2] * dk
        dy = rot[1, 0] * di + rot[1, 1] * dj + rot[1, 2] * dk
        dz = rot[2, 0] * di + rot[2, 1] * dj + rot[2, 2] * dk
        cranial_vault = ((dx / 72.0) ** 2 + (dy / 88.0) ** 2 + ((dz - 4.0) / 66.0) ** 2) <= 1.0
        brain_mask = filled & cranial_vault
        if np.any(brain_mask):
            return np.asarray(brain_mask, dtype=bool)

    return np.asarray(filled, dtype=bool)


def _run_hdbet_cli(input_nii_gz: Path, output_prefix: Path, device_str: str) -> Path | None:
    """Invoke hd-bet CLI in fast non-TTA mode if installed and weights are available."""
    hd_bet_bin = shutil.which("hd-bet") or shutil.which("hd-bet", path=str(Path(sys.executable).parent))
    if hd_bet_bin is None:
        return None

    env = os.environ.copy()
    params_dir = env.get("HD_BET_PARAMS_DIR") or (
        "/root/.hd-bet" if os.access("/root", os.W_OK) else str(Path.home() / ".hd-bet")
    )
    Path(params_dir).mkdir(parents=True, exist_ok=True)
    env["HD_BET_PARAMS_DIR"] = params_dir

    dev = "cpu" if device_str == "cpu" else "0"
    help_proc = subprocess.run([hd_bet_bin, "-h"], capture_output=True, text=True, timeout=15)
    help_text = (help_proc.stdout or "") + (help_proc.stderr or "")

    out_file = output_prefix.with_name(f"{output_prefix.name}.nii.gz")
    if "--disable_tta" in help_text:
        # HD-BET v2 (nnunetv2 backend)
        cmd = [
            hd_bet_bin,
            "-i",
            str(input_nii_gz),
            "-o",
            str(out_file),
            "-device",
            dev,
            "--disable_tta",
            "--save_bet_mask",
        ]
        mask_candidates = [
            output_prefix.with_name(f"{output_prefix.name}_bet.nii.gz"),
            output_prefix.with_name(f"{output_prefix.name}_mask.nii.gz"),
        ]
    else:
        # HD-BET v1
        cmd = [
            hd_bet_bin,
            "-i",
            str(input_nii_gz),
            "-o",
            str(out_file),
            "-mode",
            "fast",
            "-tta",
            "0",
            "-device",
            dev,
            "-s",
            "1",
        ]
        mask_candidates = [
            output_prefix.with_name(f"{output_prefix.name}_mask.nii.gz"),
        ]

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        logger.warning("HD-BET failed (rc=%s): %s", proc.returncode, (proc.stderr or proc.stdout).strip())
        return None

    for cand in mask_candidates:
        if cand.exists():
            return cand
    if out_file.exists():
        # Derive mask from skull-stripped output if separate mask wasn't written
        stripped = np.asarray(nib.load(str(out_file)).dataobj) > 0
        save_mask(stripped.astype(np.uint8), nib.load(str(input_nii_gz)), mask_candidates[0], dtype=np.uint8)
        return mask_candidates[0]
    return None


def extract_brain_mask(
    nii: nib.Nifti1Image,
    input_path: Path,
    use_hdbet: bool = False,
    device: str = "cpu",
    output_brain_mask_path: Path | None = None,
) -> tuple[np.ndarray, str]:
    """Compute a 3D brain mask via HD-BET (when enabled and available) or morphological estimation."""
    vol = np.asarray(nii.get_fdata(dtype=np.float32))
    if vol.ndim > 3:
        vol = np.squeeze(vol)[..., 0] if np.squeeze(vol).ndim > 3 else np.squeeze(vol)

    method = "morphological"
    brain_mask: np.ndarray | None = None

    if use_hdbet:
        try:
            with tempfile.TemporaryDirectory(prefix="hdbet_") as tmpdir:
                tmp_in = Path(tmpdir) / "scan.nii.gz"
                if str(input_path).lower().endswith(".nii.gz"):
                    shutil.copy2(input_path, tmp_in)
                else:
                    nib.save(nii, str(tmp_in))
                out_prefix = Path(tmpdir) / "brain"
                mask_file = _run_hdbet_cli(tmp_in, out_prefix, device_str=device)
                if mask_file is not None:
                    loaded = np.asarray(nib.load(str(mask_file)).dataobj) > 0
                    if loaded.shape[:3] == vol.shape[:3] and np.any(loaded):
                        brain_mask = np.asarray(loaded, dtype=bool)
                        method = "hd-bet"
        except Exception as exc:
            logger.warning("HD-BET execution failed (%s); falling back to morphological estimation.", exc)

    if brain_mask is None:
        brain_mask = compute_morphological_brain_mask(vol, nii.affine)
        if use_hdbet:
            method = "morphological_fallback"

    if output_brain_mask_path is not None:
        save_mask(brain_mask.astype(np.uint8), nii, output_brain_mask_path, dtype=np.uint8)

    return brain_mask, method


def segment_ventricles(
    vol: np.ndarray,
    brain_mask: np.ndarray,
    affine: np.ndarray,
    com_vox: np.ndarray,
) -> np.ndarray:
    """Identify central hypointense lateral ventricles inside the brain parenchyma."""
    data = np.asarray(vol, dtype=np.float32)
    if data.ndim > 3:
        data = np.squeeze(data)[..., 0] if np.squeeze(data).ndim > 3 else np.squeeze(data)

    sx, sy, sz = data.shape[:3]
    ii, jj, kk = np.ogrid[:sx, :sy, :sz]
    di = ii - float(com_vox[0])
    dj = jj - float(com_vox[1])
    dk = kk - float(com_vox[2])

    rot = np.asarray(affine, dtype=np.float64)[:3, :3]
    zooms = np.linalg.norm(rot, axis=0)
    vv = voxel_volume_from_affine(affine)
    dx = rot[0, 0] * di + rot[0, 1] * dj + rot[0, 2] * dk
    dy = rot[1, 0] * di + rot[1, 1] * dj + rot[1, 2] * dk
    dz = rot[2, 0] * di + rot[2, 1] * dj + rot[2, 2] * dk

    dist_to_surface_mm = ndi.distance_transform_edt(brain_mask, sampling=zooms)
    deep_interior = dist_to_surface_mm >= 12.0
    central_roi = (
        (np.abs(dx) <= 28.0)
        & (dy >= -40.0)
        & (dy <= 35.0)
        & (dz >= -12.0)
        & (dz <= 28.0)
        & deep_interior
    )

    pos_brain = data[brain_mask & (data > 0)]
    vent = np.zeros_like(brain_mask, dtype=bool)
    if pos_brain.size > 0 and np.any(central_roi):
        p30 = float(np.percentile(pos_brain, 30))
        parenchyma_vals = pos_brain[pos_brain >= p30]
        med = float(np.median(parenchyma_vals)) if parenchyma_vals.size > 0 else float(np.median(pos_brain))
        csf_thresh = 0.55 * med
        vent = central_roi & (data <= csf_thresh)
        vcomp, nv = cc3d.connected_components(
            np.ascontiguousarray(vent, dtype=np.uint8),
            connectivity=26,
            return_N=True,
        )
        if nv > 0:
            vcounts = np.bincount(vcomp.ravel(), minlength=nv + 1)[1:]
            keep = np.where(vcounts >= max(5, int(0.05 * vcounts.max())))[0] + 1
            vent = np.isin(vcomp, keep)

    if np.sum(vent) * vv < 1000.0:
        # Fallback to bilateral ventricular cores if CSF contrast is weak or synthetic.
        vent = (
            (((np.abs(dx) - 9.0) / 8.0) ** 2 + (dy / 22.0) ** 2 + (dz / 10.0) ** 2) <= 1.0
        ) & brain_mask
        if not np.any(vent):
            vent = (((np.abs(dx) - 9.0) / 8.0) ** 2 + (dy / 22.0) ** 2 + (dz / 10.0) ** 2) <= 1.0

    return np.asarray(vent, dtype=bool)


def _summarize_lesions(
    lesions: list[dict[str, Any]],
    brain_volume_ml: float,
    voxel_spacing_mm: list[float],
    inference_time_sec: float,
    skull_strip: bool,
    skull_strip_method: str,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute aggregate volumetric, normalized, compartmental, and laterality biomarkers."""
    active = [item for item in lesions if item.get("approved", True)]
    n_lesions = len(active)
    volumes = np.array([float(item["volume_mm3"]) for item in active], dtype=np.float64)
    total_mm3 = float(volumes.sum()) if n_lesions else 0.0
    total_ml = total_mm3 / 1000.0

    pwmh_mm3 = sum(float(item["volume_mm3"]) for item in active if item.get("location") == "PWMH")
    dwmh_mm3 = sum(float(item["volume_mm3"]) for item in active if item.get("location") == "DWMH")
    left_mm3 = sum(
        float(item["left_volume_mm3"])
        if item.get("left_volume_mm3") is not None
        else (float(item["volume_mm3"]) if item.get("hemisphere") == "Left" else 0.0)
        for item in active
    )
    right_mm3 = sum(
        float(item["right_volume_mm3"])
        if item.get("right_volume_mm3") is not None
        else (float(item["volume_mm3"]) if item.get("hemisphere") == "Right" else 0.0)
        for item in active
    )

    left_ml = left_mm3 / 1000.0
    right_ml = right_mm3 / 1000.0
    lat_denom = left_ml + right_ml
    asymmetry_index = (left_ml - right_ml) / lat_denom if lat_denom > 0 else 0.0
    normalized_pct = (total_ml / brain_volume_ml) * 100.0 if brain_volume_ml > 0 else 0.0

    return {
        "lesion_count": int(n_lesions),
        "total_volume_mm3": round(total_mm3, 3),
        "total_volume_ml": round(total_ml, 4),
        "mean_volume_mm3": round(float(volumes.mean()), 3) if n_lesions else 0.0,
        "largest_lesion_mm3": round(float(volumes.max()), 3) if n_lesions else 0.0,
        "burden_level": compute_burden_level(total_mm3, thresholds),
        "inference_time_sec": round(float(inference_time_sec), 3),
        "voxel_spacing_mm": voxel_spacing_mm,
        "brain_volume_ml": round(float(brain_volume_ml), 3),
        "normalized_wmh_pct": round(float(normalized_pct), 4),
        "pwmh_ml": round(float(pwmh_mm3 / 1000.0), 4),
        "dwmh_ml": round(float(dwmh_mm3 / 1000.0), 4),
        "left_wmh_ml": round(float(left_ml), 4),
        "right_wmh_ml": round(float(right_ml), 4),
        "asymmetry_index": round(float(asymmetry_index), 4),
        "skull_strip": bool(skull_strip),
        "skull_strip_method": str(skull_strip_method),
    }


def recompute_filtered_result(
    base_result: dict[str, Any],
    approved_lesion_ids: list[int],
    labels_nii_path: str | Path | None = None,
    output_mask_path: str | Path | None = None,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Recalculate biomarkers, provenance, and binary mask for researcher-approved lesion IDs."""
    updated = copy.deepcopy(base_result)
    approved_set = {int(x) for x in approved_lesion_ids}

    lesions = updated.get("lesions", [])
    valid_ids = {int(item["id"]) for item in lesions}
    kept_ids = sorted(approved_set & valid_ids)

    for item in lesions:
        item["approved"] = int(item["id"]) in approved_set

    prev_summary = updated["summary"]
    updated["summary"] = _summarize_lesions(
        lesions=lesions,
        brain_volume_ml=float(prev_summary.get("brain_volume_ml", 0.0)),
        voxel_spacing_mm=list(prev_summary["voxel_spacing_mm"]),
        inference_time_sec=float(prev_summary["inference_time_sec"]),
        skull_strip=bool(prev_summary.get("skull_strip", False)),
        skull_strip_method=str(prev_summary.get("skull_strip_method", "morphological")),
        thresholds=thresholds,
    )

    if updated.get("provenance") is not None:
        updated["provenance"]["qc_filtered"] = True
        updated["provenance"]["approved_lesion_ids"] = kept_ids
        updated["provenance"]["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if labels_nii_path is not None and output_mask_path is not None:
        lbl_path = Path(labels_nii_path)
        if lbl_path.exists():
            lbl_nii = nib.load(str(lbl_path))
            lbl_arr = np.asarray(lbl_nii.dataobj, dtype=np.int32)
            filtered_mask = np.isin(lbl_arr, kept_ids).astype(np.uint8) if kept_ids else np.zeros_like(lbl_arr, dtype=np.uint8)
            save_mask(filtered_mask, lbl_nii, output_mask_path, dtype=np.uint8)

    return updated


def _spatial_invert_transforms(pre_transforms: Compose) -> Compose:
    """Return a Compose containing only spatial invertible transforms for Invertd.

    Newer MONAI releases make ``NormalizeIntensityd`` an ``InvertibleTransform``;
    passing intensity transforms to ``Invertd`` attempts to un-normalize 2-channel
    softmax probabilities using 1-channel FLAIR z-score statistics (raising
    ``IndexError`` or corrupting probability values).
    """
    spatial = [
        t
        for t in pre_transforms.flatten().transforms
        if isinstance(t, InvertibleTransform)
        and not isinstance(t, NormalizeIntensityd)
        and ".intensity." not in type(t).__module__
    ]
    return Compose(spatial)


class WMHInferenceEngine:
    """Loads a trained WMH checkpoint and runs 3D FLAIR segmentation + biomarker extraction."""

    def __init__(
        self,
        checkpoint_path: str | Path | list[str | Path] | tuple[str | Path, ...] = "checkpoints/best_model.pth",
        device: str = "auto",
        config_path: str | Path | None = None,
        mode: str | None = None,
    ) -> None:
        self.model_loaded: bool = False
        self._lock = threading.Lock()
        self.device = get_device(device)

        if isinstance(checkpoint_path, (list, tuple)):
            raw_paths = [str(p) for p in checkpoint_path]
        else:
            raw_paths = [p.strip() for p in str(checkpoint_path).split(",") if p.strip()]
        if not raw_paths:
            raw_paths = ["checkpoints/best_model.pth"]

        self.members: list[dict[str, Any]] = []
        for raw_p in raw_paths:
            resolved_ckpt = resolve_path(raw_p)
            if not resolved_ckpt.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found: {resolved_ckpt}. Train a model first (src/train.py)."
                )
            ckpt = torch.load(resolved_ckpt, map_location=self.device, weights_only=False)
            if config_path is not None or "config" not in ckpt:
                m_cfg = load_config(config_path, mode=mode or "debug")
            else:
                m_cfg = copy.deepcopy(ckpt["config"])
                if mode is not None or "run" not in m_cfg:
                    m_cfg["run"] = {**load_config(config_path, mode=mode or "debug")["run"]}
            if self.device.type == "cpu":
                m_cfg["run"]["sw_batch_size"] = 1

            m_model = build_model(m_cfg["model"]).to(self.device)
            m_model.load_state_dict(ckpt["model_state_dict"])
            m_model.eval()
            m_pre = get_inference_transforms(m_cfg)
            m_spatial_pre = _spatial_invert_transforms(m_pre)
            self.members.append({
                "path": resolved_ckpt,
                "sha256": file_sha256(resolved_ckpt),
                "epoch": ckpt.get("epoch"),
                "val_dice": ckpt.get("best_dice", ckpt.get("val_dice")),
                "cfg": m_cfg,
                "model": m_model,
                "pre": m_pre,
                "post": Invertd(keys="pred", transform=m_spatial_pre, orig_keys="image", nearest_interp=False, to_tensor=True),
                "post_nearest": Invertd(keys="pred", transform=m_spatial_pre, orig_keys="image", nearest_interp=True, to_tensor=True),
                "use_amp": bool(m_cfg["training"].get("amp", True)) and self.device.type == "cuda" and torch.cuda.is_bf16_supported(),
            })

        primary = self.members[0]
        self.checkpoint_path = primary["path"]
        self.checkpoint_sha256 = primary["sha256"]
        self.cfg = primary["cfg"]
        self.model = primary["model"]
        self.pre = primary["pre"]
        self.post = primary["post"]
        self.post_nearest = primary["post_nearest"]
        self.use_amp = primary["use_amp"]
        self.model_loaded = True

        arch_names = [str(m["cfg"]["model"]["name"]) for m in self.members]
        model_label = arch_names[0] if len(arch_names) == 1 else f"ensemble({'+'.join(arch_names)})"
        self.checkpoint_info = {
            "path": ", ".join(str(m["path"]) for m in self.members),
            "sha256": primary["sha256"],
            "epoch": primary["epoch"],
            "val_dice": primary["val_dice"],
            "model": model_label,
        }

    def _predict_member_probability(
        self,
        member: dict[str, Any],
        nii_raw: nib.Nifti1Image,
        input_path: Path,
        tta: bool | None = None,
        brain_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute voxel-wise WMH probability map for one ensemble member on the original grid."""
        m_cfg = member["cfg"]
        pre_path = input_path
        tmp_clip_dir: tempfile.TemporaryDirectory[str] | None = None
        if not m_cfg.get("data", {}).get("clip_percentiles"):
            raw_arr = np.asarray(nii_raw.get_fdata(dtype=np.float32))
            if raw_arr.ndim > 3:
                raw_arr = np.squeeze(raw_arr)[..., 0] if np.squeeze(raw_arr).ndim > 3 else np.squeeze(raw_arr)
            nz = raw_arr[raw_arr > 0]
            if nz.size > 1000:
                bm = brain_mask if brain_mask is not None else compute_morphological_brain_mask(raw_arr, nii_raw.affine)
                bv = raw_arr[bm]
                if bv.size > 100:
                    med = float(np.median(bv))
                    p99_bm = float(np.percentile(bv, 99))
                    outside_bm = raw_arr[~bm]
                    bright_out = float(np.mean(outside_bm > med)) if outside_bm.size > 0 else 0.0
                    if med > 0 and (p99_bm / med) > 2.2 and bright_out > 0.04:
                        hi = float(np.percentile(nz, 92.0))
                        clipped = np.minimum(raw_arr, hi).astype(np.float32)
                        tmp_clip_dir = tempfile.TemporaryDirectory(prefix="wmh_clip_")
                        pre_path = Path(tmp_clip_dir.name) / "clipped.nii.gz"
                        nib.save(nib.Nifti1Image(clipped, nii_raw.affine, nii_raw.header), str(pre_path))

        try:
            data = member["pre"]({"image": str(pre_path)})
            x = data["image"].unsqueeze(0).to(self.device)
            icfg = m_cfg["inference"]
            use_tta = bool(icfg.get("tta", False)) if tta is None else bool(tta)
            roi_size = tuple(m_cfg["run"]["patch_size"])
            sw_batch_size = int(m_cfg["run"]["sw_batch_size"])
            sw_overlap = float(icfg["sw_overlap"])
            sw_mode = icfg["sw_mode"]
            amp_dtype = torch.bfloat16 if member["use_amp"] else torch.float32

            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=amp_dtype,
                enabled=member["use_amp"],
            ):
                logits = sliding_window_inference(
                    x,
                    roi_size=roi_size,
                    sw_batch_size=sw_batch_size,
                    predictor=member["model"],
                    overlap=sw_overlap,
                    mode=sw_mode,
                )
                probs = torch.softmax(logits.float(), dim=1)[0].cpu().as_subclass(torch.Tensor)

                if use_tta:
                    x_flip = torch.flip(x, dims=[2])
                    logits_flip = sliding_window_inference(
                        x_flip,
                        roi_size=roi_size,
                        sw_batch_size=sw_batch_size,
                        predictor=member["model"],
                        overlap=sw_overlap,
                        mode=sw_mode,
                    )
                    probs_flip = (
                        torch.flip(torch.softmax(logits_flip.float(), dim=1), dims=[2])[0]
                        .cpu()
                        .as_subclass(torch.Tensor)
                    )
                    probs = 0.5 * (probs + probs_flip)

            data["image"] = data["image"].cpu()
            if isinstance(data["image"], MetaTensor) and data["image"].applied_operations:
                data["image"].applied_operations = [
                    op
                    for op in data["image"].applied_operations
                    if not (isinstance(op, dict) and op.get("class") == "NormalizeIntensity")
                ]
            data_lin = dict(data)
            data_lin["pred"] = MetaTensor(probs.clone())
            inv_linear = np.asarray(member["post"](data_lin)["pred"].detach().cpu().numpy()[1], dtype=np.float32)

            data_near = dict(data)
            data_near["pred"] = MetaTensor(probs.clone())
            inv_nearest = np.asarray(member["post_nearest"](data_near)["pred"].detach().cpu().numpy()[1], dtype=np.float32)
            return np.asarray(0.5 * inv_linear + 0.5 * inv_nearest, dtype=np.float32)
        finally:
            if tmp_clip_dir is not None:
                tmp_clip_dir.cleanup()

    @torch.no_grad()
    def predict_probability(
        self,
        input_path: str | Path,
        _validate: bool = True,
        tta: bool | None = None,
        brain_mask: np.ndarray | None = None,
        apply_brain_mask: bool = False,
    ) -> np.ndarray:
        """Return the voxel-wise WMH probability map on the ORIGINAL image grid (averaged across ensemble)."""
        input_path = Path(input_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Input NIfTI file not found: {input_path}")
        nii_raw = nib.load(str(input_path))
        if _validate:
            validate_flair_volume(nii_raw)

        tmp_strip_dir: tempfile.TemporaryDirectory[str] | None = None
        nii_infer = nii_raw
        path_infer = input_path
        if apply_brain_mask and brain_mask is not None:
            raw_vol = np.asarray(nii_raw.get_fdata(dtype=np.float32))
            if raw_vol.ndim > 3:
                raw_vol = np.squeeze(raw_vol)[..., 0] if np.squeeze(raw_vol).ndim > 3 else np.squeeze(raw_vol)
            stripped = raw_vol * brain_mask.astype(np.float32)
            tmp_strip_dir = tempfile.TemporaryDirectory(prefix="wmh_strip_")
            path_infer = Path(tmp_strip_dir.name) / "stripped.nii.gz"
            save_mask(stripped, nii_raw, path_infer, dtype=np.float32)
            nii_infer = nib.load(str(path_infer))

        try:
            with self._lock:
                acc: np.ndarray | None = None
                for member in self.members:
                    p = self._predict_member_probability(
                        member, nii_infer, path_infer, tta=tta, brain_mask=brain_mask
                    )
                    acc = p.copy() if acc is None else (acc + p)
                assert acc is not None
                if len(self.members) > 1:
                    acc /= float(len(self.members))
                return np.asarray(acc, dtype=np.float32)
        finally:
            if tmp_strip_dir is not None:
                tmp_strip_dir.cleanup()

    def predict(
        self,
        input_path: str | Path,
        output_mask_path: str | Path | None = None,
        prob_threshold: float = 0.45,
        min_lesion_voxels: int = 3,
        skull_strip: bool = False,
        output_labels_path: str | Path | None = None,
        output_brain_mask_path: str | Path | None = None,
        tta: bool | None = None,
        output_prob_path: str | Path | None = None,
        progress_callback: Callable[[str, str, int], None] | None = None,
    ) -> dict[str, Any]:
        """Run 3D WMH segmentation, save masks, and return quantitative & anatomical biomarkers."""
        def _notify(stage: str, label: str, pct: int) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(stage, label, pct)
                except Exception:
                    logger.debug("Progress callback error ignored", exc_info=True)

        t0 = time.perf_counter()
        in_path = Path(input_path)
        if not in_path.exists():
            raise FileNotFoundError(f"Input NIfTI file not found: {in_path}")

        _notify("ingestion", "Validating T2-FLAIR volume & affine geometry", 12)
        nii = nib.load(str(in_path))
        validate_flair_volume(nii)
        affine = np.asarray(nii.affine, dtype=np.float64)
        voxel_spacing_mm = [round(float(z), 4) for z in nii.header.get_zooms()[:3]]
        raw_vol = np.asarray(nii.get_fdata(dtype=np.float32))
        if raw_vol.ndim > 3:
            raw_vol = np.squeeze(raw_vol)[..., 0] if np.squeeze(raw_vol).ndim > 3 else np.squeeze(raw_vol)

        # 1. Brain Extraction & Brain Parenchymal Volume
        _notify(
            "brain_mask",
            "Skull-stripping (HD-BET)" if skull_strip else "Computing intracranial brain mask",
            25,
        )
        brain_mask, strip_method = extract_brain_mask(
            nii=nii,
            input_path=in_path,
            use_hdbet=bool(skull_strip),
            device=str(self.device),
            output_brain_mask_path=Path(output_brain_mask_path) if output_brain_mask_path else None,
        )
        voxel_vol = voxel_volume_from_affine(affine)
        brain_volume_mm3 = max(float(np.sum(brain_mask)) * voxel_vol, voxel_vol)
        brain_volume_ml = brain_volume_mm3 / 1000.0

        # 2. Sliding-window inference on native volume (matching training intensity normalization)
        icfg = self.cfg["inference"]
        use_tta = bool(icfg.get("tta", False)) if tta is None else bool(tta)
        _notify(
            "inference",
            "RAS+ 1 mm resampling & 3D sliding-window inference" + (" (TTA)" if use_tta else ""),
            52,
        )
        prob = self.predict_probability(
            in_path,
            _validate=False,
            tta=use_tta,
            brain_mask=brain_mask,
            apply_brain_mask=bool(skull_strip),
        )

        if prob.shape != nii.shape[:3]:
            raise RuntimeError(
                f"Inverted prediction shape {prob.shape} != original image shape {nii.shape[:3]}"
            )

        # 3. Thresholding & Physical-Volume-Aware 3D Connected Components
        _notify("morphometry", "Connected-component morphometry & PWMH/DWMH 10 mm classification", 80)
        connectivity = int(icfg.get("connectivity", 26))
        cleaned = filter_wmh_clusters(
            prob=prob,
            brain_mask=brain_mask,
            prob_threshold=float(prob_threshold),
            min_lesion_voxels=int(min_lesion_voxels),
            voxel_vol=voxel_vol,
            connectivity=connectivity,
        )
        ref_img = nii

        labels, n_lesions = cc3d.connected_components(
            cleaned,
            connectivity=connectivity,
            return_N=True,
        )

        # 4. Anatomical Compartmentalization (Mid-sagittal plane + 3D Ventricle Distance Map)
        com_raw = ndi.center_of_mass(brain_mask)
        if any(np.isnan(c) for c in com_raw):
            com_vox = np.array(brain_mask.shape[:3], dtype=np.float64) / 2.0
        else:
            com_vox = np.asarray(com_raw, dtype=np.float64)
        brain_com_mm = nib.affines.apply_affine(ref_img.affine, com_vox)
        x_mid = float(brain_com_mm[0])

        ventricle_mask = segment_ventricles(raw_vol, brain_mask, ref_img.affine, com_vox)
        dist_mm = ndi.distance_transform_edt(~ventricle_mask, sampling=voxel_spacing_mm)

        # 5. Per-lesion Extraction & Deterministic ID Relabeling on Native ref_img Grid
        lesions: list[dict[str, Any]] = []
        relabeled = np.zeros_like(labels, dtype=np.int32)
        if n_lesions:
            voxel_counts = np.bincount(labels.ravel(), minlength=n_lesions + 1)[1:]
            volumes = voxel_counts.astype(np.float64) * voxel_vol
            stats = cc3d.statistics(labels)
            spacing_arr = np.asarray(voxel_spacing_mm, dtype=np.float64)

            raw_items: list[dict[str, Any]] = []
            bboxes = stats.get("bounding_boxes")
            for idx in range(1, n_lesions + 1):
                com = np.asarray(stats["centroids"][idx], dtype=np.float64)
                if bboxes is not None:
                    bbox = bboxes[idx]
                    sub_mask = labels[bbox] == idx
                    local_coords = np.argwhere(sub_mask)
                    offset = np.array([bbox[0].start, bbox[1].start, bbox[2].start], dtype=np.int64)
                    comp_coords = local_coords + offset
                    min_vent_dist = float(dist_mm[bbox][sub_mask].min()) if local_coords.size > 0 else 0.0
                else:
                    comp_mask = labels == idx
                    comp_coords = np.argwhere(comp_mask)
                    min_vent_dist = float(dist_mm[comp_mask].min()) if comp_coords.size > 0 else 0.0
                if comp_coords.size > 0:
                    scaled_diff = (comp_coords - com) * spacing_arr
                    nearest_idx = int(np.argmin(np.sum(scaled_diff ** 2, axis=1)))
                    centroid_vox = comp_coords[nearest_idx].astype(np.float64)
                    comp_x_mm = (
                        ref_img.affine[0, 0] * comp_coords[:, 0]
                        + ref_img.affine[0, 1] * comp_coords[:, 1]
                        + ref_img.affine[0, 2] * comp_coords[:, 2]
                        + ref_img.affine[0, 3]
                    )
                    left_vox = int(np.sum(comp_x_mm < x_mid))
                    right_vox = int(len(comp_coords) - left_vox)
                else:
                    centroid_vox = com
                    left_vox = 0
                    right_vox = 0

                com_ras_mm = nib.affines.apply_affine(ref_img.affine, com)
                dx = float(com_ras_mm[0]) - x_mid
                if abs(dx) <= 2.0:
                    hemisphere = "Midline"
                elif dx < -2.0:
                    hemisphere = "Left"
                else:
                    hemisphere = "Right"

                centroid_ras_mm = nib.affines.apply_affine(ref_img.affine, centroid_vox)
                location = "PWMH" if min_vent_dist <= 10.0 else "DWMH"
                ras_rounded = [round(float(c), 2) for c in centroid_ras_mm]
                vox_rounded = [round(float(c), 2) for c in centroid_vox]

                raw_items.append(
                    {
                        "orig_id": int(idx),
                        "voxels": int(voxel_counts[idx - 1]),
                        "volume_mm3": round(float(volumes[idx - 1]), 3),
                        "centroid_mm": ras_rounded,
                        "centroid_ras_mm": ras_rounded,
                        "centroid_vox": vox_rounded,
                        "location": location,
                        "hemisphere": hemisphere,
                        "ventricle_dist_mm": round(min_vent_dist, 2),
                        "left_volume_mm3": round(float(left_vox * voxel_vol), 3),
                        "right_volume_mm3": round(float(right_vox * voxel_vol), 3),
                        "approved": True,
                    }
                )

            raw_items.sort(key=lambda d: (d["volume_mm3"], d["voxels"]), reverse=True)
            remap = np.zeros(n_lesions + 1, dtype=np.int32)
            for rank, item in enumerate(raw_items, start=1):
                remap[item["orig_id"]] = rank
                lesions.append(
                    {
                        "id": int(rank),
                        "voxels": item["voxels"],
                        "volume_mm3": item["volume_mm3"],
                        "centroid_mm": item["centroid_mm"],
                        "centroid_ras_mm": item["centroid_ras_mm"],
                        "centroid_vox": item["centroid_vox"],
                        "location": item["location"],
                        "hemisphere": item["hemisphere"],
                        "ventricle_dist_mm": item["ventricle_dist_mm"],
                        "left_volume_mm3": item["left_volume_mm3"],
                        "right_volume_mm3": item["right_volume_mm3"],
                        "approved": True,
                    }
                )
            relabeled = remap[labels]

        if output_mask_path is not None:
            save_mask(cleaned, ref_img, output_mask_path, dtype=np.uint8)
        if output_labels_path is not None:
            save_mask(relabeled, ref_img, output_labels_path, dtype=np.int32)
        if output_prob_path is not None:
            save_mask(prob, ref_img, output_prob_path, dtype=np.float32)

        elapsed = time.perf_counter() - t0
        thresholds = icfg.get("lesion_load_thresholds_mm3")

        summary = _summarize_lesions(
            lesions=lesions,
            brain_volume_ml=brain_volume_ml,
            voxel_spacing_mm=voxel_spacing_mm,
            inference_time_sec=elapsed,
            skull_strip=bool(skull_strip),
            skull_strip_method=strip_method,
            thresholds=thresholds,
        )

        provenance = {
            "checkpoint_path": ", ".join(m["path"].name for m in self.members),
            "checkpoint_sha256": self.checkpoint_sha256,
            "model_architecture": str(self.checkpoint_info["model"]),
            "prob_threshold": float(prob_threshold),
            "min_lesion_voxels": max(1, int(min_lesion_voxels)),
            "voxel_spacing_mm": voxel_spacing_mm,
            "skull_strip": bool(skull_strip),
            "skull_strip_method": strip_method,
            "tta": bool(use_tta),
            "qc_filtered": False,
            "approved_lesion_ids": [item["id"] for item in lesions],
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

        return {
            "summary": summary,
            "lesions": lesions,
            "provenance": provenance,
        }
