"""Generate synthetic 3D T2-FLAIR brain volumes with WMH-like lesions.

Each subject is written to ``<output_dir>/subject_XXX/`` as:

* ``flair.nii.gz`` - simulated FLAIR (float32): ellipsoidal brain with a bright
  cortical rim, darker white matter, CSF-suppressed (dark) ventricles, a smooth
  bias field, Rician-like noise and hyperintense spherical lesions.
* ``label.nii.gz`` - binary lesion mask (uint8) sharing the same affine.

The affine is deliberately anisotropic (1.2 x 1.0 x 1.2 mm) and left-right
flipped (LAS orientation) so that the preprocessing pipeline (``Orientationd``
and ``Spacingd``) and the affine-based voxel-volume computation are genuinely
exercised end-to-end.

Usage:
    python src/generate_dummy_data.py --output_dir data/synthetic --n_subjects 6
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import resolve_path  # noqa: E402


def _ellipsoid(grid: tuple[np.ndarray, ...], center: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Boolean mask of an axis-aligned ellipsoid on a physical-coordinate grid (mm)."""
    x, y, z = grid
    return (
        ((x - center[0]) / radii[0]) ** 2
        + ((y - center[1]) / radii[1]) ** 2
        + ((z - center[2]) / radii[2]) ** 2
    ) <= 1.0


def build_affine(shape: tuple[int, int, int], spacing: tuple[float, float, float]) -> np.ndarray:
    """Build an LAS affine (x flipped) centred on the volume, in millimetres."""
    affine = np.diag([-spacing[0], spacing[1], spacing[2], 1.0])
    # Put the world origin (0,0,0) at the centre of the field of view.
    centre_vox = (np.array(shape) - 1) / 2.0
    affine[:3, 3] = -affine[:3, :3] @ centre_vox
    return affine


def synthesize_subject(
    rng: np.random.Generator,
    shape: tuple[int, int, int],
    spacing: tuple[float, float, float],
    n_lesions_range: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Create one synthetic FLAIR volume and its binary lesion mask."""
    # Physical coordinates (mm) of each voxel centre, relative to the FOV centre.
    axes = [(np.arange(n) - (n - 1) / 2.0) * s for n, s in zip(shape, spacing)]
    grid = np.meshgrid(*axes, indexing="ij")

    # --- Brain anatomy -------------------------------------------------------
    jitter = rng.uniform(0.92, 1.05, size=3)
    brain_radii = np.array([62.0, 72.0, 52.0]) * jitter
    centre = rng.uniform(-3, 3, size=3)
    brain = _ellipsoid(grid, centre, brain_radii)
    white_matter = _ellipsoid(grid, centre, brain_radii * 0.80)

    # Two lateral ventricles (dark in FLAIR because CSF signal is nulled).
    vent_radii = np.array([7.0, 22.0, 9.0]) * rng.uniform(0.85, 1.2, size=3)
    vent_offset = 11.0
    ventricles = _ellipsoid(grid, centre + np.array([vent_offset, 0, 4]), vent_radii) | _ellipsoid(
        grid, centre + np.array([-vent_offset, 0, 4]), vent_radii
    )

    image = np.zeros(shape, dtype=np.float32)
    image[brain] = 0.55                    # grey matter (cortical rim)
    image[white_matter] = 0.42             # white matter
    image[ventricles] = 0.08               # suppressed CSF

    # --- Lesions (WMH): small hyperintense spheres inside the white matter ---
    label = np.zeros(shape, dtype=np.uint8)
    valid = white_matter & ~ventricles
    # Erode the admissible region so that spheres stay inside the white matter.
    candidates = np.argwhere(valid)
    n_lesions = int(rng.integers(n_lesions_range[0], n_lesions_range[1] + 1))
    lesion_info = []
    placed, attempts = 0, 0
    while placed < n_lesions and attempts < n_lesions * 50:
        attempts += 1
        vox = candidates[rng.integers(len(candidates))]
        # Migraine-related WMH are mostly small and punctate (a few mm in diameter).
        radius_mm = float(rng.uniform(1.5, 4.0))
        c_mm = np.array([axes[i][vox[i]] for i in range(3)])
        sphere = _ellipsoid(grid, c_mm, np.full(3, radius_mm))
        # Keep the lesion fully inside the WM and separated from other lesions.
        if not np.all(valid[sphere]):
            continue
        dilated = _ellipsoid(grid, c_mm, np.full(3, radius_mm + 2.5))
        if np.any(label[dilated]):
            continue
        label[sphere] = 1
        placed += 1
        lesion_info.append({"center_voxel": vox.tolist(), "radius_mm": round(radius_mm, 2)})

    image[label.astype(bool)] = rng.uniform(0.85, 1.0)

    # --- Acquisition realism: blur, bias field, Rician-like noise -------------
    image = gaussian_filter(image, sigma=0.8)
    bias = 1.0 + 0.15 * np.sin(grid[0] / 40.0 + rng.uniform(0, np.pi)) * np.cos(
        grid[1] / 55.0 + rng.uniform(0, np.pi)
    )
    image = image * bias
    sigma_noise = 0.025
    real = image + rng.normal(0, sigma_noise, shape)
    imag = rng.normal(0, sigma_noise, shape)
    image = np.sqrt(real**2 + imag**2)
    head_mask = gaussian_filter(brain.astype(np.float32), 1.0) > 0.05
    image[~head_mask] = 0.0  # skull-stripped look: zero background outside the brain

    image = (image * 1000.0).astype(np.float32)  # arbitrary scanner-like units
    meta = {"n_lesions": placed, "lesions": lesion_info}
    return image, label, meta


def save_nifti(array: np.ndarray, affine: np.ndarray, path: Path, dtype: type) -> None:
    """Save an array as NIfTI with a consistent qform/sform and mm units."""
    img = nib.Nifti1Image(array.astype(dtype), affine)
    img.header.set_xyzt_units(xyz="mm")
    img.set_qform(affine, code=1)  # 1 = scanner coordinates
    img.set_sform(affine, code=1)
    img.header.set_data_dtype(dtype)
    nib.save(img, str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic FLAIR volumes with WMH lesions.")
    parser.add_argument("--output_dir", type=str, default="data/synthetic")
    parser.add_argument("--n_subjects", type=int, default=6)
    parser.add_argument("--shape", type=int, nargs=3, default=[112, 144, 96], help="Voxel grid size")
    parser.add_argument("--spacing", type=float, nargs=3, default=[1.2, 1.0, 1.2], help="Voxel size (mm)")
    parser.add_argument("--min_lesions", type=int, default=6)
    parser.add_argument("--max_lesions", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = resolve_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    shape = tuple(args.shape)
    spacing = tuple(args.spacing)
    affine = build_affine(shape, spacing)
    voxel_volume = float(abs(np.linalg.det(affine[:3, :3])))

    summary = []
    for i in range(1, args.n_subjects + 1):
        subj_dir = out_dir / f"subject_{i:03d}"
        subj_dir.mkdir(parents=True, exist_ok=True)
        image, label, meta = synthesize_subject(rng, shape, spacing, (args.min_lesions, args.max_lesions))
        save_nifti(image, affine, subj_dir / "flair.nii.gz", np.float32)
        save_nifti(label, affine, subj_dir / "label.nii.gz", np.uint8)
        record = {
            "subject": subj_dir.name,
            "n_lesions": meta["n_lesions"],
            "lesion_volume_mm3": round(float(label.sum()) * voxel_volume, 2),
            "lesions": meta["lesions"],
        }
        summary.append(record)
        print(
            f"[{i}/{args.n_subjects}] {subj_dir.name}: {meta['n_lesions']} lesions, "
            f"{record['lesion_volume_mm3']:.1f} mm^3 -> {subj_dir}"
        )

    with open(out_dir / "ground_truth_summary.json", "w", encoding="utf-8") as fh:
        json.dump(
            {"shape": list(shape), "spacing_mm": list(spacing), "voxel_volume_mm3": voxel_volume, "subjects": summary},
            fh,
            indent=2,
        )
    print(f"Done. Ground-truth summary saved to {out_dir / 'ground_truth_summary.json'}")


if __name__ == "__main__":
    main()
