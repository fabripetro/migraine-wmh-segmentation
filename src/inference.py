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
import tempfile
from pathlib import Path
from typing import Any

import cc3d
import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference_engine import (  # noqa: E402
    WMHInferenceEngine,
    compute_burden_level,
    save_mask,
    voxel_volume_from_affine,
)
from src.utils import resolve_path  # noqa: E402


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
    """Backward-compatible wrapper around ``WMHInferenceEngine`` for FLAIR NIfTI CLI & scripts."""

    def __init__(
        self,
        checkpoint_path: str | Path | list[str | Path] | tuple[str | Path, ...],
        config_path: str | Path | None = None,
        device: str | None = "auto",
        mode: str | None = None,
    ) -> None:
        self.engine = WMHInferenceEngine(
            checkpoint_path=checkpoint_path,
            device=device or "auto",
            config_path=config_path,
            mode=mode,
        )
        self.device = self.engine.device
        self.cfg = self.engine.cfg
        self.model = self.engine.model
        self.checkpoint_info = dict(self.engine.checkpoint_info)
        self.pre = self.engine.pre
        self.post = self.engine.post
        self.use_amp = self.engine.use_amp

    def predict_probability(
        self,
        image_path: str | Path,
        tta: bool | None = None,
        brain_mask: np.ndarray | None = None,
        apply_brain_mask: bool = False,
    ) -> np.ndarray:
        """Return the voxel-wise WMH probability on the ORIGINAL image grid."""
        return self.engine.predict_probability(
            image_path,
            tta=tta,
            brain_mask=brain_mask,
            apply_brain_mask=apply_brain_mask,
        )

    def predict(
        self,
        image_path: str | Path,
        output_dir: str | Path | None = None,
        min_lesion_voxels: int | None = None,
        threshold: float = 0.45,
        save_probability: bool = False,
        skull_strip: bool = False,
        tta: bool | None = None,
    ) -> dict[str, Any]:
        """Segment one scan via ``WMHInferenceEngine``, compute biomarkers and optionally save mask/JSON."""
        image_path = Path(image_path)
        nii = nib.load(str(image_path))
        affine = nii.affine
        icfg = self.cfg["inference"]
        min_vox = int(icfg["min_lesion_voxels"] if min_lesion_voxels is None else min_lesion_voxels)

        if output_dir is not None:
            out = resolve_path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            stem = image_path.name.replace(".nii.gz", "").replace(".nii", "")
            prefix = f"{image_path.parent.name}_{stem}"
            mask_path: Path | None = out / f"{prefix}_wmh_mask.nii.gz"
            prob_path: Path | None = (out / f"{prefix}_wmh_prob.nii.gz") if save_probability else None
            engine_res = self.engine.predict(
                input_path=image_path,
                output_mask_path=mask_path,
                prob_threshold=float(threshold),
                min_lesion_voxels=min_vox,
                skull_strip=bool(skull_strip),
                tta=tta,
                output_prob_path=prob_path,
            )
            mask = np.asarray(nib.load(str(mask_path)).dataobj, dtype=np.uint8)
            prob = (
                np.asarray(nib.load(str(prob_path)).get_fdata(dtype=np.float32), dtype=np.float32)
                if prob_path is not None
                else None
            )
        else:
            mask_path = None
            prob_path = None
            with tempfile.TemporaryDirectory(prefix="wmh_seg_") as td:
                tmp_mask = Path(td) / "mask.nii.gz"
                tmp_prob = (Path(td) / "prob.nii.gz") if save_probability else None
                engine_res = self.engine.predict(
                    input_path=image_path,
                    output_mask_path=tmp_mask,
                    prob_threshold=float(threshold),
                    min_lesion_voxels=min_vox,
                    skull_strip=bool(skull_strip),
                    tta=tta,
                    output_prob_path=tmp_prob,
                )
                mask = np.asarray(nib.load(str(tmp_mask)).dataobj, dtype=np.uint8)
                prob = (
                    np.asarray(nib.load(str(tmp_prob)).get_fdata(dtype=np.float32), dtype=np.float32)
                    if tmp_prob is not None
                    else None
                )

        summary = engine_res["summary"]
        lesions = engine_res["lesions"]
        provenance = engine_res["provenance"]
        voxel_vol = voxel_volume_from_affine(affine)
        lesion_volumes = [float(item["volume_mm3"]) for item in lesions]

        biomarkers: dict[str, Any] = {
            "n_lesions": int(summary["lesion_count"]),
            "total_lesion_volume_mm3": float(summary["total_volume_mm3"]),
            "total_lesion_volume_ml": float(summary["total_volume_ml"]),
            "mean_lesion_volume_mm3": float(summary["mean_volume_mm3"]),
            "max_lesion_volume_mm3": float(summary["largest_lesion_mm3"]),
            "min_lesion_volume_mm3": round(min(lesion_volumes), 3) if lesion_volumes else 0.0,
            "lesion_load_category": str(summary["burden_level"]),
            "voxel_volume_mm3": round(voxel_vol, 6),
            "lesion_voxels": int(mask.sum()),
            "removed_small_clusters": 0,
            "min_lesion_voxels": min_vox,
            "connectivity": int(icfg.get("connectivity", 26)),
            "lesions": lesions,
            "summary": summary,
            "provenance": provenance,
            "input_file": str(image_path),
            "image_shape": list(map(int, nii.shape[:3])),
            "voxel_size_mm": list(summary["voxel_spacing_mm"]),
            "orientation": "".join(nib.aff2axcodes(affine)),
            "probability_threshold": float(threshold),
            "inference_time_s": float(summary["inference_time_sec"]),
            "checkpoint": self.checkpoint_info,
        }

        result: dict[str, Any] = {
            "biomarkers": biomarkers,
            "mask": mask,
            "probability": prob,
            "affine": affine,
        }
        if output_dir is not None:
            assert mask_path is not None
            result["mask_path"] = str(mask_path)
            biomarkers["mask_file"] = str(mask_path)
            if prob_path is not None:
                result["prob_path"] = str(prob_path)
                biomarkers["probability_file"] = str(prob_path)
            json_path = out / f"{prefix}_biomarkers.json"
            with open(json_path, "w", encoding="utf-8") as fh:
                json.dump(biomarkers, fh, indent=2)
            result["json_path"] = str(json_path)
        return result


def format_report(b: dict[str, Any]) -> str:
    """Human-readable summary of the biomarkers."""
    lines = [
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
    ]
    summary = b.get("summary") or {}
    provenance = b.get("provenance") or {}
    if summary:
        lines.append(
            f" PWMH / DWMH (mL)      : {summary.get('pwmh_ml', 0.0):.3f} / {summary.get('dwmh_ml', 0.0):.3f}"
            f" (Brain {summary.get('brain_volume_ml', 0.0):.1f} mL, Norm {summary.get('normalized_wmh_pct', 0.0):.3f}%)"
        )
    if provenance:
        lines.append(
            f" TTA / Skull-strip     : {bool(provenance.get('tta', False))} / "
            f"{bool(provenance.get('skull_strip', False))} ({provenance.get('skull_strip_method', 'morphological')})"
        )
    lines.append("=" * 60)
    return "\n".join(lines)


def main() -> None:
    default_ckpt = (
        "checkpoints/best_model_segresnet.pth"
        if (ROOT / "checkpoints" / "best_model_segresnet.pth").exists()
        else "checkpoints/best_model.pth"
    )
    p = argparse.ArgumentParser(description="Segment WMH in a FLAIR NIfTI scan and extract biomarkers.")
    p.add_argument("--input", "-i", type=str, required=True, help="Path to a FLAIR .nii/.nii.gz file")
    p.add_argument("--checkpoint", "-c", type=str, nargs="+", default=[default_ckpt])
    p.add_argument("--output_dir", "-o", type=str, default="outputs")
    p.add_argument("--config", type=str, default=None, help="Optional config (default: the one in the checkpoint)")
    p.add_argument("--mode", type=str, choices=["debug", "full"], default=None,
                   help="Override patch size / sw batch size profile")
    p.add_argument("--min_voxels", type=int, default=None, help="Minimum lesion size in voxels (default from config)")
    p.add_argument("--threshold", type=float, default=0.45, help="Probability threshold for the WMH class")
    p.add_argument("--save_prob", action="store_true", help="Also save the probability map")
    p.add_argument("--tta", action="store_true", help="Enable sagittal-flip Test-Time Augmentation")
    p.add_argument("--skull_strip", action="store_true", help="Apply brain mask before inference (HD-BET or fallback)")
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    ckpt_arg = args.checkpoint[0] if len(args.checkpoint) == 1 else args.checkpoint
    segmenter = WMHSegmenter(ckpt_arg, config_path=args.config, device=args.device, mode=args.mode)
    result = segmenter.predict(
        args.input,
        output_dir=args.output_dir,
        min_lesion_voxels=args.min_voxels,
        threshold=args.threshold,
        save_probability=args.save_prob,
        skull_strip=args.skull_strip,
        tta=args.tta,
    )
    print(format_report(result["biomarkers"]))
    print(f" Mask : {result['mask_path']}\n JSON : {result['json_path']}")


if __name__ == "__main__":
    main()
