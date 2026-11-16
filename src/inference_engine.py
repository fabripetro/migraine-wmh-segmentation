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
from monai.transforms import Invertd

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


def validate_flair_volume(nii: nib.Nifti1Image) -> None:
    """Reject binary/discrete label masks passed instead of a continuous T2-FLAIR MRI scan."""
    raw = np.asarray(nii.dataobj)
    if len(np.unique(raw[::4, ::4, ::4])) < 10 and len(np.unique(raw)) < 10:
        raise ValueError(
            "Invalid input: uploaded file appears to be a binary mask rather than a T2-FLAIR MRI scan."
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


def compute_morphological_brain_mask(vol: np.ndarray) -> np.ndarray:
    """Estimate 3D intracranial brain parenchyma mask using scipy.ndimage morphology."""
    data = np.asarray(vol, dtype=np.float32)
    if data.ndim > 3:
        data = np.squeeze(data)[..., 0] if np.squeeze(data).ndim > 3 else np.squeeze(data)

    pos = data > 0
    if not np.any(pos):
        return np.ones(data.shape[:3], dtype=bool)

    p10 = float(np.percentile(data[pos], 10))
    fg = data > p10
    if not np.any(fg):
        fg = pos

    opened = ndi.binary_opening(fg, iterations=1)
    if not np.any(opened):
        opened = fg

    comp, n_comp = cc3d.connected_components(
        np.ascontiguousarray(opened, dtype=np.uint8),
        connectivity=6,
        return_N=True,
    )
    if n_comp > 0:
        counts = np.bincount(comp.ravel(), minlength=n_comp + 1)[1:]
        largest_id = int(np.argmax(counts)) + 1
        largest = comp == largest_id
    else:
        largest = opened

    closed = ndi.binary_closing(largest, iterations=2)
    filled = ndi.binary_fill_holes(closed)
    if not np.any(filled):
        return pos
    return np.asarray(filled, dtype=bool)


def _run_hdbet_cli(input_nii_gz: Path, output_prefix: Path, device_str: str) -> Path | None:
    """Invoke hd-bet CLI in fast non-TTA mode if installed and weights are available."""
    hd_bet_bin = shutil.which("hd-bet")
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
        brain_mask = compute_morphological_brain_mask(vol)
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
    dx = rot[0, 0] * di + rot[0, 1] * dj + rot[0, 2] * dk
    dy = rot[1, 0] * di + rot[1, 1] * dj + rot[1, 2] * dk
    dz = rot[2, 0] * di + rot[2, 1] * dj + rot[2, 2] * dk

    eroded = ndi.binary_erosion(brain_mask, iterations=4)
    if not np.any(eroded):
        eroded = brain_mask

    central_roi = (np.abs(dx) <= 35.0) & (np.abs(dy) <= 45.0) & (np.abs(dz) <= 30.0) & eroded

    brain_vals = data[brain_mask & (data > 0)]
    if brain_vals.size == 0:
        brain_vals = data[brain_mask]

    vent = np.zeros_like(brain_mask, dtype=bool)
    if brain_vals.size > 0 and np.any(central_roi):
        p20 = float(np.percentile(brain_vals, 20))
        cand = central_roi & (data <= p20)
        opened = ndi.binary_opening(cand, iterations=1)
        vent = opened if np.sum(opened) >= 20 else cand

    if np.sum(vent) < 20:
        # Synthetic scans without prominent dark ventricular CSF fall back to a central ventricular core.
        vent = ((dx / 8.0) ** 2 + (dy / 18.0) ** 2 + (dz / 8.0) ** 2) <= 1.0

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
    left_mm3 = sum(float(item["volume_mm3"]) for item in active if item.get("hemisphere") == "Left")
    right_mm3 = sum(float(item["volume_mm3"]) for item in active if item.get("hemisphere") == "Right")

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


class WMHInferenceEngine:
    """Loads a trained WMH checkpoint and runs 3D FLAIR segmentation + biomarker extraction."""

    def __init__(
        self,
        checkpoint_path: str | Path = "checkpoints/best_model.pth",
        device: str = "auto",
        config_path: str | Path | None = None,
        mode: str | None = None,
    ) -> None:
        self.model_loaded: bool = False
        self._lock = threading.Lock()

        resolved_ckpt = resolve_path(checkpoint_path)
        if not resolved_ckpt.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {resolved_ckpt}. Train a model first (src/train.py)."
            )

        self.checkpoint_path = resolved_ckpt
        self.checkpoint_sha256 = file_sha256(resolved_ckpt)
        self.device = get_device(device)
        ckpt = torch.load(resolved_ckpt, map_location=self.device, weights_only=False)

        if config_path is not None or "config" not in ckpt:
            self.cfg = load_config(config_path, mode=mode or "debug")
        else:
            self.cfg = copy.deepcopy(ckpt["config"])
            if mode is not None or "run" not in self.cfg:
                self.cfg["run"] = {**load_config(config_path, mode=mode or "debug")["run"]}

        self.model = build_model(self.cfg["model"]).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.model_loaded = True

        self.checkpoint_info = {
            "path": str(resolved_ckpt),
            "sha256": self.checkpoint_sha256,
            "epoch": ckpt.get("epoch"),
            "val_dice": ckpt.get("best_dice", ckpt.get("val_dice")),
            "model": self.cfg["model"]["name"],
        }
        self.pre = get_inference_transforms(self.cfg)
        self.post = Invertd(
            keys="pred",
            transform=self.pre,
            orig_keys="image",
            nearest_interp=False,
            to_tensor=True,
        )
        self.use_amp = bool(self.cfg["training"].get("amp", True)) and self.device.type == "cuda"

    @torch.no_grad()
    def predict_probability(self, input_path: str | Path, _validate: bool = True) -> np.ndarray:
        """Return the voxel-wise WMH probability map on the ORIGINAL image grid."""
        input_path = Path(input_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Input NIfTI file not found: {input_path}")
        if _validate:
            validate_flair_volume(nib.load(str(input_path)))

        with self._lock:
            data = self.pre({"image": str(input_path)})
            x = data["image"].unsqueeze(0).to(self.device)
            icfg = self.cfg["inference"]
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.use_amp,
            ):
                logits = sliding_window_inference(
                    x,
                    roi_size=tuple(self.cfg["run"]["patch_size"]),
                    sw_batch_size=int(self.cfg["run"]["sw_batch_size"]),
                    predictor=self.model,
                    overlap=float(icfg["sw_overlap"]),
                    mode=icfg["sw_mode"],
                )
            probs = torch.softmax(logits.float(), dim=1)[0].cpu().as_subclass(torch.Tensor)
            data["image"] = data["image"].cpu()
            data["pred"] = MetaTensor(probs)
            inverted = self.post(data)["pred"]
            return np.asarray(inverted.detach().cpu().numpy()[1], dtype=np.float32)

    def predict(
        self,
        input_path: str | Path,
        output_mask_path: str | Path | None = None,
        prob_threshold: float = 0.5,
        min_lesion_voxels: int = 3,
        skull_strip: bool = False,
        output_labels_path: str | Path | None = None,
        output_brain_mask_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run 3D WMH segmentation, save masks, and return quantitative & anatomical biomarkers."""
        t0 = time.perf_counter()
        in_path = Path(input_path)
        if not in_path.exists():
            raise FileNotFoundError(f"Input NIfTI file not found: {in_path}")

        nii = nib.load(str(in_path))
        validate_flair_volume(nii)
        affine = np.asarray(nii.affine, dtype=np.float64)
        voxel_spacing_mm = [round(float(z), 4) for z in nii.header.get_zooms()[:3]]
        raw_vol = np.asarray(nii.get_fdata(dtype=np.float32))
        if raw_vol.ndim > 3:
            raw_vol = np.squeeze(raw_vol)[..., 0] if np.squeeze(raw_vol).ndim > 3 else np.squeeze(raw_vol)

        # 1. Brain Extraction & Brain Parenchymal Volume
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

        # 2. Sliding-window inference (skull-stripped volume if skull_strip=True)
        if skull_strip:
            with tempfile.TemporaryDirectory(prefix="wmh_strip_") as tmpdir:
                stripped_path = Path(tmpdir) / "stripped.nii.gz"
                stripped_arr = raw_vol * brain_mask.astype(raw_vol.dtype)
                save_mask(stripped_arr, nii, stripped_path, dtype=np.float32)
                prob = self.predict_probability(stripped_path, _validate=False)
        else:
            prob = self.predict_probability(in_path, _validate=False)

        if prob.shape != nii.shape[:3]:
            raise RuntimeError(
                f"Inverted prediction shape {prob.shape} != original image shape {nii.shape[:3]}"
            )

        # 3. Thresholding & 3D Connected Components
        icfg = self.cfg["inference"]
        connectivity = int(icfg.get("connectivity", 26))
        min_vox = max(1, int(min_lesion_voxels))

        binary = np.ascontiguousarray(prob >= float(prob_threshold)).astype(np.uint8)
        if skull_strip:
            binary[~brain_mask] = 0

        if min_vox > 1:
            cleaned = cc3d.dust(
                binary,
                threshold=min_vox,
                connectivity=connectivity,
                in_place=False,
            )
        else:
            cleaned = binary
        cleaned = np.ascontiguousarray(cleaned > 0, dtype=np.uint8)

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
        brain_com_mm = affine[:3, :3] @ com_vox + affine[:3, 3]
        x_mid = float(brain_com_mm[0])

        ventricle_mask = segment_ventricles(raw_vol, brain_mask, affine, com_vox)
        dist_mm = ndi.distance_transform_edt(~ventricle_mask, sampling=voxel_spacing_mm)

        # 5. Per-lesion Extraction & Deterministic ID Relabeling
        lesions: list[dict[str, Any]] = []
        relabeled = np.zeros_like(labels, dtype=np.int32)
        if n_lesions:
            voxel_counts = np.bincount(labels.ravel(), minlength=n_lesions + 1)[1:]
            volumes = voxel_counts.astype(np.float64) * voxel_vol
            stats = cc3d.statistics(labels)

            raw_items: list[dict[str, Any]] = []
            for idx in range(1, n_lesions + 1):
                comp_mask = labels == idx
                centroid_vox = np.asarray(stats["centroids"][idx], dtype=np.float64)
                centroid_mm = affine[:3, :3] @ centroid_vox + affine[:3, 3]
                x_mm = float(centroid_mm[0])
                dx = x_mm - x_mid
                if abs(dx) <= 2.0:
                    hemisphere = "Midline"
                elif dx < -2.0:
                    hemisphere = "Left"
                else:
                    hemisphere = "Right"

                min_vent_dist = float(dist_mm[comp_mask].min())
                location = "PWMH" if min_vent_dist <= 10.0 else "DWMH"

                raw_items.append(
                    {
                        "orig_id": int(idx),
                        "voxels": int(voxel_counts[idx - 1]),
                        "volume_mm3": round(float(volumes[idx - 1]), 3),
                        "centroid_mm": [round(float(c), 2) for c in centroid_mm],
                        "location": location,
                        "hemisphere": hemisphere,
                        "ventricle_dist_mm": round(min_vent_dist, 2),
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
                        "location": item["location"],
                        "hemisphere": item["hemisphere"],
                        "ventricle_dist_mm": item["ventricle_dist_mm"],
                        "approved": True,
                    }
                )
            relabeled = remap[labels]

        if output_mask_path is not None:
            save_mask(cleaned, nii, output_mask_path, dtype=np.uint8)
        if output_labels_path is not None:
            save_mask(relabeled, nii, output_labels_path, dtype=np.int32)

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
            "checkpoint_path": str(self.checkpoint_path.name),
            "checkpoint_sha256": self.checkpoint_sha256,
            "model_architecture": str(self.cfg["model"]["name"]),
            "prob_threshold": float(prob_threshold),
            "min_lesion_voxels": int(min_vox),
            "voxel_spacing_mm": voxel_spacing_mm,
            "skull_strip": bool(skull_strip),
            "skull_strip_method": strip_method,
            "qc_filtered": False,
            "approved_lesion_ids": [item["id"] for item in lesions],
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

        return {
            "summary": summary,
            "lesions": lesions,
            "provenance": provenance,
        }
