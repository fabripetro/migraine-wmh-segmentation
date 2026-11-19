"""Self-contained synthetic volume and tiny checkpoint factories for fast CPU tests."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from src.model import build_model
from src.utils import load_config


def make_affine(
    shape: tuple[int, int, int],
    spacing: tuple[float, float, float],
    *,
    lps: bool = True,
    oblique: bool = False,
) -> np.ndarray:
    """Build an RAS or LPS affine, optionally with an ~18 deg Y-Z gantry pitch."""
    sx, sy, sz = spacing
    diag = np.array([-sx if lps else sx, -sy if lps else sy, sz], dtype=np.float64)
    linear = np.diag(diag)
    if oblique:
        theta = math.radians(18.0)
        rot_x = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.cos(theta), -math.sin(theta)],
                [0.0, math.sin(theta), math.cos(theta)],
            ],
            dtype=np.float64,
        )
        linear = rot_x @ linear
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = linear
    center = (np.asarray(shape, dtype=np.float64) - 1.0) / 2.0
    affine[:3, 3] = -linear @ center
    return affine


def make_synthetic_flair_nifti(
    path: str | Path,
    *,
    shape: tuple[int, int, int] = (32, 32, 24),
    spacing: tuple[float, float, float] = (1.5, 1.5, 2.0),
    lps: bool = True,
    oblique: bool = False,
    seed: int = 42,
) -> Path:
    """Create a realistic continuous synthetic T2-FLAIR NIfTI volume."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    axes = [(np.arange(n) - (n - 1) / 2.0) * s for n, s in zip(shape, spacing)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    brain = ((gx / 18.0) ** 2 + (gy / 20.0) ** 2 + (gz / 15.0) ** 2) <= 1.0
    wm = ((gx / 14.0) ** 2 + (gy / 16.0) ** 2 + (gz / 11.0) ** 2) <= 1.0
    vent = (((np.abs(gx) - 3.5) / 2.5) ** 2 + (gy / 6.0) ** 2 + (gz / 3.0) ** 2) <= 1.0

    vol = np.zeros(shape, dtype=np.float32)
    vol[brain] = 450.0
    vol[wm] = 350.0
    vol[vent] = 60.0
    # Add two hyperintense spots + smooth continuous noise so validate_flair_volume passes
    lesion1 = ((gx - 6.0) ** 2 + (gy - 4.0) ** 2 + (gz - 2.0) ** 2) <= 3.0**2
    lesion2 = ((gx + 7.0) ** 2 + (gy + 3.0) ** 2 + (gz + 1.0) ** 2) <= 2.5**2
    vol[lesion1 | lesion2] = 920.0
    noise = rng.normal(0.0, 12.0, size=shape).astype(np.float32)
    vol = np.where(brain, np.clip(vol + noise, 1.0, None), 0.0).astype(np.float32)

    affine = make_affine(shape, spacing, lps=lps, oblique=oblique)
    img = nib.Nifti1Image(vol, affine)
    img.header.set_xyzt_units(xyz="mm")
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    nib.save(img, str(out))
    return out


def make_tiny_checkpoint(path: str | Path, *, seed: int = 0) -> Path:
    """Create a tiny valid 3D UNet checkpoint for fast CPU inference tests."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)

    cfg = copy.deepcopy(load_config(mode="debug"))
    cfg["model"] = {
        "name": "unet",
        "in_channels": 1,
        "out_channels": 2,
        "channels": [8, 16],
        "strides": [2],
        "num_res_units": 1,
        "norm": "instance",
        "dropout": 0.0,
    }
    cfg["data"]["target_spacing"] = [2.0, 2.0, 2.0]
    cfg["data"]["clip_percentiles"] = [1.0, 99.5]
    cfg["training"]["amp"] = False
    cfg["run"]["patch_size"] = [16, 16, 16]
    cfg["run"]["sw_batch_size"] = 1
    cfg["inference"]["sw_overlap"] = 0.25

    model = build_model(cfg["model"])
    ckpt = {
        "epoch": 1,
        "best_dice": 0.85,
        "val_dice": 0.85,
        "model_state_dict": model.state_dict(),
        "config": cfg,
    }
    torch.save(ckpt, str(out))
    return out
