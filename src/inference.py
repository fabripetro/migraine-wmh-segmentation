"""WMH inference on a single T2-FLAIR scan + quantitative clinical biomarkers.

Pipeline
--------
1. Preprocess exactly as in validation (RAS orientation, 1 mm resampling, z-score).
2. Patch-based ``sliding_window_inference`` with Gaussian blending (+ AMP on GPU).
3. Invert the spatial transforms (MONAI ``Invertd``) so the prediction lies on the
   ORIGINAL voxel grid; the mask is then saved with the ORIGINAL affine/header.
4. ``cc3d`` connected-component analysis: clusters smaller than ``min_lesion_voxels``
   are removed as noise, the remaining clusters are counted as distinct lesions.
5. Volumes are computed with the true voxel volume |det(A[:3, :3])| of the affine.

Usage:
    python src/inference.py --input data/synthetic/subject_001/flair.nii.gz \
        --checkpoint checkpoints/best_model.pth --output_dir outputs/
"""

from __future__ import annotations

import argparse
import json
import sys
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
from src.inference_engine import (  # noqa: E402
    compute_burden_level,
    voxel_volume_from_affine,
)
from src.model import build_model  # noqa: E402
from src.utils import get_device, load_config, resolve_path  # noqa: E402


# -----------------------------------------------------------------------------
# Biomarkers
# -----------------------------------------------------------------------------
def lesion_load_category(total_volume_mm3: float, thresholds: dict[str, float]) -> str:
    """Indicative, NON-validated stratification of the WMH lesion load."""
    return compute_burden_level(total_volume_mm3, thresholds)


def compute_biomarkers(
    mask: np.ndarray,
    affine: np.ndarray,
    min_lesion_voxels: int = 3,
    connectivity: int = 26,
    thresholds: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Filter small clusters with cc3d and compute lesion count / volumes.

    Returns the cleaned binary mask (uint8) and a JSON-serialisable dictionary.
    """
    thresholds = thresholds or {"low": 1000.0, "moderate": 5000.0}
    affine_arr = np.asarray(affine, dtype=np.float64)
    binary = np.ascontiguousarray(mask > 0).astype(np.uint8)

    raw_labels, n_raw = cc3d.connected_components(binary, connectivity=connectivity, return_N=True)
    # cc3d.dust removes every connected component strictly smaller than `threshold` voxels.
    cleaned = cc3d.dust(binary, threshold=int(min_lesion_voxels), connectivity=connectivity, in_place=False)
    labels, n_lesions = cc3d.connected_components(cleaned, connectivity=connectivity, return_N=True)

    voxel_vol = voxel_volume_from_affine(affine_arr)
    voxel_counts = np.bincount(labels.ravel(), minlength=n_lesions + 1)[1:] if n_lesions else np.array([], int)
    volumes = voxel_counts.astype(np.float64) * voxel_vol
    total = float(volumes.sum())

    # Snapped physical centroids of each lesion, relabeled 1..N in descending order of volume.
    lesions = []
    if n_lesions:
        stats = cc3d.statistics(labels)
        spacing_arr = np.linalg.norm(affine_arr[:3, :3], axis=0)
        raw_items = []
        for idx in range(1, n_lesions + 1):
            comp_coords = np.argwhere(labels == idx)
            com = np.asarray(stats["centroids"][idx], dtype=np.float64)
            if comp_coords.size > 0:
                scaled_diff = (comp_coords - com) * spacing_arr
                nearest_idx = int(np.argmin(np.sum(scaled_diff ** 2, axis=1)))
                centroid_vox = comp_coords[nearest_idx].astype(np.float64)
            else:
                centroid_vox = com
            centroid_ras_mm = nib.affines.apply_affine(affine_arr, centroid_vox)
            raw_items.append(
                {
                    "voxels": int(voxel_counts[idx - 1]),
                    "volume_mm3": round(float(volumes[idx - 1]), 3),
                    "centroid_voxel": [round(float(c), 2) for c in centroid_vox],
                    "centroid_mm": [round(float(v), 2) for v in centroid_ras_mm],
                }
            )
        raw_items.sort(key=lambda d: (d["volume_mm3"], d["voxels"]), reverse=True)
        for rank, item in enumerate(raw_items, start=1):
            lesions.append({"id": int(rank), **item})

    biomarkers = {
        "n_lesions": int(n_lesions),
        "total_lesion_volume_mm3": round(total, 3),
        "total_lesion_volume_ml": round(total / 1000.0, 4),
        "mean_lesion_volume_mm3": round(float(volumes.mean()), 3) if n_lesions else 0.0,
        "max_lesion_volume_mm3": round(float(volumes.max()), 3) if n_lesions else 0.0,
        "min_lesion_volume_mm3": round(float(volumes.min()), 3) if n_lesions else 0.0,
        "lesion_load_category": lesion_load_category(total, thresholds),
        "voxel_volume_mm3": round(voxel_vol, 6),
        "lesion_voxels": int(cleaned.sum()),
        "removed_small_clusters": int(n_raw - n_lesions),
        "min_lesion_voxels": int(min_lesion_voxels),
        "connectivity": int(connectivity),
        "lesions": lesions,
    }
    return cleaned.astype(np.uint8), biomarkers


# -----------------------------------------------------------------------------
# Segmenter
# -----------------------------------------------------------------------------
class WMHSegmenter:
    """Loads a trained checkpoint and segments WMH in FLAIR NIfTI volumes."""

    def __init__(self, checkpoint_path: str | Path, config_path: str | Path | None = None,
                 device: str | None = "auto", mode: str | None = None) -> None:
        checkpoint_path = resolve_path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. Train a model first (src/train.py).")
        self.device = get_device(device)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        # The training config stored in the checkpoint guarantees identical preprocessing
        # and architecture; an explicit config file / mode takes precedence when provided.
        if config_path is not None or "config" not in ckpt:
            self.cfg = load_config(config_path, mode=mode or "debug")
        else:
            self.cfg = ckpt["config"]
            if mode is not None or "run" not in self.cfg:
                self.cfg["run"] = {**load_config(config_path, mode=mode or "debug")["run"]}

        if self.device.type == "cpu":
            self.cfg["run"]["sw_batch_size"] = 1

        self.model = build_model(self.cfg["model"]).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.checkpoint_info = {
            "path": str(checkpoint_path),
            "epoch": ckpt.get("epoch"),
            "val_dice": ckpt.get("best_dice", ckpt.get("val_dice")),
            "model": self.cfg["model"]["name"],
        }
        self.pre = get_inference_transforms(self.cfg)
        self.post = Invertd(keys="pred", transform=self.pre, orig_keys="image", nearest_interp=False, to_tensor=True)
        self.use_amp = bool(self.cfg["training"].get("amp", True)) and self.device.type == "cuda"

    @torch.no_grad()
    def predict_probability(self, image_path: str | Path) -> np.ndarray:
        """Return the voxel-wise WMH probability on the ORIGINAL image grid."""
        data = self.pre({"image": str(image_path)})
        x = data["image"].unsqueeze(0).to(self.device)
        icfg = self.cfg["inference"]
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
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
        # Wrapping in a MetaTensor lets Invertd copy the image's transform trace onto the prediction.
        data["pred"] = MetaTensor(probs)
        # Invert Spacingd + Orientationd: probabilities are resampled back (bilinear).
        inverted = self.post(data)["pred"]
        return np.asarray(inverted.detach().cpu().numpy()[1], dtype=np.float32)

    def predict(
        self,
        image_path: str | Path,
        output_dir: str | Path | None = None,
        min_lesion_voxels: int | None = None,
        threshold: float = 0.5,
        save_probability: bool = False,
    ) -> dict[str, Any]:
        """Segment one scan, compute biomarkers and optionally save mask/JSON."""
        t0 = time.time()
        image_path = Path(image_path)
        nii = nib.load(str(image_path))
        affine = nii.affine
        prob = self.predict_probability(image_path)
        if prob.shape != nii.shape[:3]:
            raise RuntimeError(f"Inverted prediction shape {prob.shape} != original image shape {nii.shape[:3]}")

        icfg = self.cfg["inference"]
        min_vox = int(icfg["min_lesion_voxels"] if min_lesion_voxels is None else min_lesion_voxels)
        mask, biomarkers = compute_biomarkers(
            prob >= threshold,
            affine,
            min_lesion_voxels=min_vox,
            connectivity=int(icfg["connectivity"]),
            thresholds=icfg["lesion_load_thresholds_mm3"],
        )
        biomarkers.update(
            {
                "input_file": str(image_path),
                "image_shape": list(map(int, nii.shape[:3])),
                "voxel_size_mm": [round(float(z), 4) for z in nii.header.get_zooms()[:3]],
                "orientation": "".join(nib.aff2axcodes(affine)),
                "probability_threshold": threshold,
                "inference_time_s": round(time.time() - t0, 2),
                "checkpoint": self.checkpoint_info,
            }
        )

        result: dict[str, Any] = {"biomarkers": biomarkers, "mask": mask, "probability": prob, "affine": affine}
        if output_dir is not None:
            out = resolve_path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            stem = image_path.name.replace(".nii.gz", "").replace(".nii", "")
            prefix = f"{image_path.parent.name}_{stem}"
            mask_path = out / f"{prefix}_wmh_mask.nii.gz"
            save_mask(mask, nii, mask_path)
            result["mask_path"] = str(mask_path)
            biomarkers["mask_file"] = str(mask_path)
            if save_probability:
                prob_path = out / f"{prefix}_wmh_prob.nii.gz"
                save_mask(prob, nii, prob_path, dtype=np.float32)
                biomarkers["probability_file"] = str(prob_path)
            json_path = out / f"{prefix}_biomarkers.json"
            with open(json_path, "w", encoding="utf-8") as fh:
                json.dump(biomarkers, fh, indent=2)
            result["json_path"] = str(json_path)
        return result


def save_mask(array: np.ndarray, reference: nib.Nifti1Image, path: str | Path, dtype: type = np.uint8) -> None:
    """Save an array on the reference grid, preserving its affine and spatial header."""
    header = reference.header.copy()
    header.set_data_dtype(dtype)
    img = nib.Nifti1Image(array.astype(dtype), reference.affine, header=header)
    img.header.set_slope_inter(1.0, 0.0)
    qform, qcode = reference.get_qform(coded=True)
    sform, scode = reference.get_sform(coded=True)
    if qform is not None:
        img.set_qform(qform, code=int(qcode))
    if sform is not None:
        img.set_sform(sform, code=int(scode))
    nib.save(img, str(path))


def format_report(b: dict[str, Any]) -> str:
    """Human-readable summary of the biomarkers."""
    return "\n".join(
        [
            "=" * 60,
            " WMH quantitative report",
            "=" * 60,
            f" Input                 : {b['input_file']}",
            f" Voxel size (mm)       : {b['voxel_size_mm']}  ->  {b['voxel_volume_mm3']} mm^3/voxel",
            f" Lesions (n)           : {b['n_lesions']}",
            f" Total lesion load     : {b['total_lesion_volume_mm3']:.1f} mm^3 ({b['total_lesion_volume_ml']:.3f} mL)",
            f" Mean lesion volume    : {b['mean_lesion_volume_mm3']:.1f} mm^3",
            f" Max lesion volume     : {b['max_lesion_volume_mm3']:.1f} mm^3",
            f" Load category (ind.)  : {b['lesion_load_category']}",
            f" Removed small clusters: {b['removed_small_clusters']} (< {b['min_lesion_voxels']} voxels)",
            f" Inference time        : {b['inference_time_s']} s",
            "=" * 60,
        ]
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Segment WMH in a FLAIR NIfTI scan and extract biomarkers.")
    p.add_argument("--input", "-i", type=str, required=True, help="Path to a FLAIR .nii/.nii.gz file")
    p.add_argument("--checkpoint", "-c", type=str, default="checkpoints/best_model.pth")
    p.add_argument("--output_dir", "-o", type=str, default="outputs")
    p.add_argument("--config", type=str, default=None, help="Optional config (default: the one in the checkpoint)")
    p.add_argument("--mode", type=str, choices=["debug", "full"], default=None,
                   help="Override patch size / sw batch size profile")
    p.add_argument("--min_voxels", type=int, default=None, help="Minimum lesion size in voxels (default from config)")
    p.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for the WMH class")
    p.add_argument("--save_prob", action="store_true", help="Also save the probability map")
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    segmenter = WMHSegmenter(args.checkpoint, config_path=args.config, device=args.device, mode=args.mode)
    result = segmenter.predict(args.input, output_dir=args.output_dir, min_lesion_voxels=args.min_voxels,
                               threshold=args.threshold, save_probability=args.save_prob)
    print(format_report(result["biomarkers"]))
    print(f" Mask : {result['mask_path']}\n JSON : {result['json_path']}")


if __name__ == "__main__":
    main()
