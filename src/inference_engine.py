"""Standalone 3D WMH inference engine, post-processing, and biomarker calculator.

Decoupled from Streamlit and web frameworks so it can be reused identically by:
- FastAPI backend (`api/main.py`)
- Streamlit dashboard (`app/app.py`, `app/dashboard.py`)
- CLI / Python scripts (`src/inference.py`)
"""

from __future__ import annotations

import copy
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cc3d
import nibabel as nib
import numpy as np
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
    """Save a 3D mask on the reference grid, preserving affine and qform/sform headers."""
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
    ) -> dict[str, Any]:
        """Run 3D WMH segmentation, save the binary mask, and return quantitative biomarkers.

        Returns
        -------
        dict with keys ``"summary"`` and ``"lesions"`` matching the shared module contract.
        """
        t0 = time.perf_counter()
        in_path = Path(input_path)
        if not in_path.exists():
            raise FileNotFoundError(f"Input NIfTI file not found: {in_path}")

        nii = nib.load(str(in_path))
        validate_flair_volume(nii)
        affine = np.asarray(nii.affine, dtype=np.float64)
        voxel_spacing_mm = [round(float(z), 4) for z in nii.header.get_zooms()[:3]]

        prob = self.predict_probability(in_path, _validate=False)
        if prob.shape != nii.shape[:3]:
            raise RuntimeError(
                f"Inverted prediction shape {prob.shape} != original image shape {nii.shape[:3]}"
            )

        icfg = self.cfg["inference"]
        connectivity = int(icfg.get("connectivity", 26))
        min_vox = max(1, int(min_lesion_voxels))

        binary = np.ascontiguousarray(prob >= float(prob_threshold)).astype(np.uint8)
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

        if output_mask_path is not None:
            save_mask(cleaned, nii, output_mask_path, dtype=np.uint8)

        voxel_vol = voxel_volume_from_affine(affine)
        voxel_counts = (
            np.bincount(labels.ravel(), minlength=n_lesions + 1)[1:]
            if n_lesions
            else np.array([], dtype=np.int64)
        )
        volumes = voxel_counts.astype(np.float64) * voxel_vol
        total_vol = float(volumes.sum()) if n_lesions else 0.0

        lesions: list[dict[str, Any]] = []
        if n_lesions:
            stats = cc3d.statistics(labels)
            raw_items: list[dict[str, Any]] = []
            for idx in range(1, n_lesions + 1):
                centroid_vox = np.asarray(stats["centroids"][idx], dtype=np.float64)
                centroid_mm = affine[:3, :3] @ centroid_vox + affine[:3, 3]
                raw_items.append(
                    {
                        "voxels": int(voxel_counts[idx - 1]),
                        "volume_mm3": round(float(volumes[idx - 1]), 3),
                        "centroid_mm": [round(float(c), 2) for c in centroid_mm],
                    }
                )
            raw_items.sort(key=lambda d: (d["volume_mm3"], d["voxels"]), reverse=True)
            for rank, item in enumerate(raw_items, start=1):
                lesions.append(
                    {
                        "id": int(rank),
                        "voxels": item["voxels"],
                        "volume_mm3": item["volume_mm3"],
                        "centroid_mm": item["centroid_mm"],
                    }
                )

        elapsed = time.perf_counter() - t0
        thresholds = icfg.get("lesion_load_thresholds_mm3")

        return {
            "summary": {
                "lesion_count": int(n_lesions),
                "total_volume_mm3": round(total_vol, 3),
                "total_volume_ml": round(total_vol / 1000.0, 4),
                "mean_volume_mm3": round(float(volumes.mean()), 3) if n_lesions else 0.0,
                "largest_lesion_mm3": round(float(volumes.max()), 3) if n_lesions else 0.0,
                "burden_level": compute_burden_level(total_vol, thresholds),
                "inference_time_sec": round(float(elapsed), 3),
                "voxel_spacing_mm": voxel_spacing_mm,
            },
            "lesions": lesions,
        }
