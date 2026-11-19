"""MONAI data pipeline: subject discovery, preprocessing, augmentation and loaders."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import cc3d
import numpy as np
import scipy.ndimage as ndi
import torch
from monai.data import CacheDataset, DataLoader, Dataset, list_data_collate
from monai.transforms import (
    Compose,
    CopyItemsd,
    CropForegroundd,
    EnsureChannelFirstd,
    EnsureTyped,
    Lambdad,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    RandRotated,
    RandScaleIntensityd,
    RandShiftIntensityd,
    Spacingd,
    SpatialPadd,
)

logger = logging.getLogger("wmh")

KEYS = ("image", "label")


# -----------------------------------------------------------------------------
# Subject discovery
# -----------------------------------------------------------------------------
def find_subjects(
    data_dir: str | Path,
    image_glob: str | None = None,
    label_name: str | None = None,
) -> list[dict[str, str]]:
    """Recursively find (image, label) pairs under ``data_dir``.

    Supports:
    1. Synthetic structure: directory containing ``flair.nii.gz`` and ``label.nii.gz``.
    2. WMH Challenge structure: directory containing ``wmh.nii.gz`` and ``pre/FLAIR.nii.gz``
       (or ``flair.nii.gz``), supporting arbitrary subdirectory depths
       (e.g. ``training/Utrecht/49/`` or ``training/Amsterdam/GE3T/100/``).
    3. Explicit ``image_glob`` and ``label_name`` matching when specific patterns are provided.
    """
    import os

    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    # When pointing at a WMH Challenge root containing training/ and test/, restrict discovery to training/.
    search_root = (data_dir / "training") if (data_dir / "training").is_dir() else data_dir

    pairs: list[dict[str, str]] = []
    seen_images: set[str] = set()

    def _match_by_glob() -> None:
        if not (image_glob and label_name):
            return
        iterator = search_root.glob(image_glob)
        for image_path in sorted(iterator):
            for candidate_dir in (image_path.parent, image_path.parent.parent):
                label_path = candidate_dir / label_name
                if label_path.exists() and str(image_path) not in seen_images:
                    pairs.append({"image": str(image_path), "label": str(label_path)})
                    seen_images.add(str(image_path))
                    break

    custom_glob = bool(
        image_glob and label_name and (image_glob != "**/flair.nii.gz" or label_name != "label.nii.gz")
    )
    if custom_glob:
        _match_by_glob()

    # Automatic recursive walk supporting both synthetic and WMH challenge structures
    if not pairs:
        for root, dirs, files in os.walk(search_root):
            dirs[:] = [d for d in dirs if d != "additional_annotations"]
            root_p = Path(root)
            files_lower = {f.lower(): f for f in files}
            dirs_lower = {d.lower(): d for d in dirs}

            # Case 1: Synthetic layout (flair.nii.gz + label.nii.gz in same folder)
            if "label.nii.gz" in files_lower:
                lbl_p = root_p / files_lower["label.nii.gz"]
                img_p = None
                if "flair.nii.gz" in files_lower:
                    img_p = root_p / files_lower["flair.nii.gz"]
                elif "flair.nii" in files_lower:
                    img_p = root_p / files_lower["flair.nii"]
                elif "pre" in dirs_lower:
                    pre_dir = root_p / dirs_lower["pre"]
                    if pre_dir.is_dir():
                        for f in os.listdir(pre_dir):
                            if f.lower() in ("flair.nii.gz", "flair.nii"):
                                img_p = pre_dir / f
                                break

                if img_p and img_p.is_file() and str(img_p) not in seen_images:
                    pairs.append({"image": str(img_p), "label": str(lbl_p)})
                    seen_images.add(str(img_p))

            # Case 2: WMH Challenge layout (wmh.nii.gz + pre/FLAIR.nii.gz or flair.nii.gz)
            if "wmh.nii.gz" in files_lower:
                lbl_p = root_p / files_lower["wmh.nii.gz"]
                img_p = None
                if "pre" in dirs_lower:
                    pre_dir = root_p / dirs_lower["pre"]
                    if pre_dir.is_dir():
                        for f in os.listdir(pre_dir):
                            if f.lower() in ("flair.nii.gz", "flair.nii"):
                                img_p = pre_dir / f
                                break
                if img_p is None:
                    if "flair.nii.gz" in files_lower:
                        img_p = root_p / files_lower["flair.nii.gz"]
                    elif "flair.nii" in files_lower:
                        img_p = root_p / files_lower["flair.nii"]

                if img_p and img_p.is_file() and str(img_p) not in seen_images:
                    pairs.append({"image": str(img_p), "label": str(lbl_p)})
                    seen_images.add(str(img_p))

    if not pairs and not custom_glob:
        _match_by_glob()

    pairs.sort(key=lambda x: x["image"])

    if not pairs:
        raise RuntimeError(
            f"No image/label pairs found in {data_dir} (image_glob='{image_glob}', label_name='{label_name}')."
        )
    return pairs


def split_subjects(
    pairs: list[dict[str, str]], val_fraction: float, seed: int
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Deterministic random subject-level train/validation split."""
    if len(pairs) < 2:
        raise ValueError("At least 2 subjects are required for a train/validation split.")
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    n_val = min(max(1, int(round(len(shuffled) * val_fraction))), len(shuffled) - 1)
    return shuffled[n_val:], shuffled[:n_val]


# -----------------------------------------------------------------------------
# Transforms
# -----------------------------------------------------------------------------
class BinarizeLabel:
    """Keep only the WMH class in the label map (WMH == 1, excluding other pathologies e.g. 2).

    Picklable and safe for DataLoader worker processes.
    """

    def __init__(self, wmh_value: int = 1) -> None:
        self.wmh_value = int(wmh_value)

    def __call__(self, x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            return (x == self.wmh_value).to(torch.float32)
        return (np.asarray(x) == self.wmh_value).astype(np.float32)


def _binarize_label(wmh_value: int) -> BinarizeLabel:
    return BinarizeLabel(wmh_value)


def _quick_brain_core(vol3d: np.ndarray) -> np.ndarray:
    """Fast spacing-free core parenchyma mask used to detect unstripped scalp-fat outliers."""
    pos_mask = vol3d > 0
    pos = vol3d[pos_mask]
    if pos.size < 256:
        return pos_mask
    p85 = float(np.percentile(pos, 85))
    clipped = np.clip(pos, 0.0, max(p85, 1e-3))
    hist, bin_edges = np.histogram(clipped, bins=128)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w1 = np.cumsum(hist).astype(np.float64)
    w2 = np.cumsum(hist[::-1])[::-1].astype(np.float64)
    m1 = np.cumsum(hist * centers) / np.maximum(w1, 1.0)
    m2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(w2[::-1], 1.0))[::-1]
    var_between = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    thresh = float(centers[int(np.argmax(var_between))]) if np.any(var_between > 0) else float(np.median(clipped))
    fg = vol3d > (0.75 * thresh)
    if not np.any(fg):
        return pos_mask
    eroded = ndi.binary_erosion(fg, iterations=2)
    if not np.any(eroded):
        eroded = fg
    comp, n_comp = cc3d.connected_components(np.ascontiguousarray(eroded, dtype=np.uint8), connectivity=6, return_N=True)
    if n_comp > 0:
        counts = np.bincount(comp.ravel(), minlength=n_comp + 1)[1:]
        core = ndi.binary_dilation(comp == (int(np.argmax(counts)) + 1), iterations=2)
        return np.asarray(core, dtype=bool)
    return pos_mask


class ClipNonZeroPercentiles:
    """Adaptively winsorize non-zero MRI intensities when extreme outliers are present.

    Leaves clean skull-stripped WMH peaks untouched (preserving lesion contrast),
    while taming unstripped scalp-fat tails (``p99/p50 > 2.0`` with bright extra-cranial
    tissue) or severe intensity spikes prior to z-score normalization. Picklable.
    """

    def __init__(self, lower: float = 1.0, upper: float = 99.5) -> None:
        self.lower = float(lower)
        self.upper = float(upper)

    def __call__(self, x: Any) -> Any:
        is_tensor = isinstance(x, torch.Tensor)
        arr = x.detach().cpu().numpy() if is_tensor else np.asarray(x, dtype=np.float32)
        vol3d = arr[0] if arr.ndim == 4 else arr
        nz_mask = vol3d > 0
        nz = vol3d[nz_mask]
        out = arr
        if nz.size > 1000:
            bm = _quick_brain_core(vol3d)
            bv = vol3d[bm]
            if bv.size > 100:
                med = float(np.median(bv))
                p99_bm = float(np.percentile(bv, 99))
                outside_bm = vol3d[~bm]
                bright_out = float(np.mean(outside_bm > med)) if outside_bm.size > 0 else 0.0
                p_lo, p_hi = np.percentile(nz, [self.lower, self.upper])
                if med > 0 and (p99_bm / med) > 2.0 and bright_out > 0.04:
                    cap = float(np.percentile(nz, 92.0))
                    out = np.array(arr, dtype=np.float32, copy=True)
                    out[out > cap] = cap
                elif float(nz.max()) / max(float(p_hi), 1e-3) > 3.0:
                    out = np.array(arr, dtype=np.float32, copy=True)
                    mask_full = out > 0
                    out[mask_full] = np.clip(out[mask_full], float(p_lo), float(p_hi))
        if is_tensor:
            if out is arr:
                return x
            # Preserve MONAI MetaTensor metadata & applied_operations for Invertd.
            res = x.clone()
            res.copy_(torch.as_tensor(out, dtype=x.dtype, device=x.device))
            return res
        return np.asarray(out, dtype=np.float32)


def _maybe_clip_transforms(cfg: dict) -> list:
    """Return optional percentile clipping transform (preserves legacy checkpoints without it)."""
    bounds = cfg.get("data", {}).get("clip_percentiles")
    if bounds and len(bounds) == 2:
        return [Lambdad(keys="image", func=ClipNonZeroPercentiles(float(bounds[0]), float(bounds[1])))]
    return []


def _active_keys(cfg: dict, with_label: bool) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(all_keys, interpolation_modes)`` respecting optional ``ignore_label_value``."""
    if not with_label:
        return ("image",), ("bilinear",)
    if cfg.get("data", {}).get("ignore_label_value") is not None:
        return ("image", "label", "ignore_mask"), ("bilinear", "nearest", "nearest")
    return KEYS, ("bilinear", "nearest")


def _deterministic_transforms(cfg: dict, with_label: bool) -> tuple[list, tuple[str, ...], tuple[str, ...]]:
    """Load -> channel-first -> optional ignore mask -> RAS -> 1 mm isotropic resampling."""
    data_cfg = cfg["data"]
    load_keys = KEYS if with_label else ("image",)
    all_keys, modes = _active_keys(cfg, with_label)
    ignore_val = data_cfg.get("ignore_label_value")

    transforms: list = [
        LoadImaged(keys=load_keys, image_only=True),
        EnsureChannelFirstd(keys=load_keys),
    ]
    if with_label:
        if ignore_val is not None:
            transforms.append(CopyItemsd(keys="label", times=1, names="ignore_mask"))
            transforms.append(Lambdad(keys="ignore_mask", func=_binarize_label(int(ignore_val))))
        transforms.append(Lambdad(keys="label", func=_binarize_label(int(data_cfg["wmh_label_value"]))))

    transforms += [
        Orientationd(keys=all_keys, axcodes=data_cfg["orientation"], labels=(("L", "R"), ("P", "A"), ("I", "S"))),
        Spacingd(keys=all_keys, pixdim=data_cfg["target_spacing"], mode=modes),
    ]
    return transforms, all_keys, modes


def get_train_transforms(cfg: dict) -> Compose:
    """Training pipeline: preprocessing + balanced patch sampling + 3D augmentation."""
    aug = cfg["augmentation"]
    run = cfg["run"]
    patch = run["patch_size"]
    pos, neg = aug["pos_neg_ratio"]
    angle = float(np.deg2rad(aug["rotate_range_deg"]))

    transforms, all_keys, modes = _deterministic_transforms(cfg, with_label=True)
    transforms += [
        # Winsorize extreme scalp-fat tails on the full FOV before cropping so train/val/infer agree.
        *_maybe_clip_transforms(cfg),
        # Crop the empty field of view around the head (computed on raw intensities > 0).
        CropForegroundd(keys=all_keys, source_key="image", margin=4, allow_smaller=True),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        # Guarantee every volume is at least one patch large.
        SpatialPadd(keys=all_keys, spatial_size=patch),
        # Class-balanced sampling: 2 patches centred on lesions for every background patch.
        RandCropByPosNegLabeld(
            keys=all_keys,
            label_key="label",
            spatial_size=patch,
            pos=pos,
            neg=neg,
            num_samples=run["num_samples"],
            allow_smaller=False,
        ),
        RandFlipd(keys=all_keys, prob=aug["flip_prob"], spatial_axis=0),
        RandFlipd(keys=all_keys, prob=aug["flip_prob"], spatial_axis=1),
        RandFlipd(keys=all_keys, prob=aug["flip_prob"], spatial_axis=2),
        RandRotate90d(keys=all_keys, prob=aug["rotate90_prob"], max_k=3, spatial_axes=(0, 1)),
        RandRotated(
            keys=all_keys,
            range_x=angle,
            range_y=angle,
            range_z=angle,
            prob=aug["rotate_prob"],
            mode=modes,
            padding_mode="zeros",
            keep_size=True,
        ),
        RandScaleIntensityd(keys="image", factors=aug["intensity_factor"], prob=aug["intensity_scale_prob"]),
        RandShiftIntensityd(keys="image", offsets=aug["intensity_factor"], prob=aug["intensity_shift_prob"]),
        EnsureTyped(keys=all_keys, track_meta=False),
    ]
    return Compose(transforms)


def get_val_transforms(cfg: dict) -> Compose:
    """Validation pipeline: deterministic preprocessing on the whole volume."""
    transforms, all_keys, _ = _deterministic_transforms(cfg, with_label=True)
    transforms += [
        *_maybe_clip_transforms(cfg),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        EnsureTyped(keys=all_keys, track_meta=False),
    ]
    return Compose(transforms)


def get_inference_transforms(cfg: dict) -> Compose:
    """Inference pipeline (image only). Keeps metadata so it can be inverted."""
    transforms, _, _ = _deterministic_transforms(cfg, with_label=False)
    transforms += [
        *_maybe_clip_transforms(cfg),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        EnsureTyped(keys="image"),
    ]
    return Compose(transforms)


# -----------------------------------------------------------------------------
# Loaders
# -----------------------------------------------------------------------------
def _make_dataset(items: list[dict], transform: Compose, cache_rate: float, num_workers: int) -> Dataset:
    if cache_rate > 0:
        return CacheDataset(data=items, transform=transform, cache_rate=cache_rate, num_workers=num_workers)
    return Dataset(data=items, transform=transform)


def get_dataloaders(cfg: dict) -> tuple[DataLoader, DataLoader, list[dict], list[dict]]:
    """Build the training and validation DataLoaders from the configuration."""
    data_cfg = cfg["data"]
    pairs = find_subjects(data_cfg["data_dir"], data_cfg["image_glob"], data_cfg["label_name"])
    train_items, val_items = split_subjects(pairs, data_cfg["val_fraction"], cfg["seed"])
    logger.info("Subjects found: %d (train=%d, val=%d)", len(pairs), len(train_items), len(val_items))

    num_workers = int(data_cfg["num_workers"])
    pin = torch.cuda.is_available()
    train_ds = _make_dataset(train_items, get_train_transforms(cfg), data_cfg["cache_rate"], num_workers)
    val_ds = _make_dataset(val_items, get_val_transforms(cfg), data_cfg["cache_rate"], num_workers)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["run"]["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        collate_fn=list_data_collate,  # flattens the num_samples patches into the batch
        pin_memory=pin,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=pin)
    return train_loader, val_loader, train_items, val_items
