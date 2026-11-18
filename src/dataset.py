"""MONAI data pipeline: subject discovery, preprocessing, augmentation and loaders."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from monai.data import CacheDataset, DataLoader, Dataset, list_data_collate
from monai.transforms import (
    Compose,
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
        pattern = image_glob.lstrip("**/") if "**/" in image_glob else image_glob
        iterator = search_root.rglob(pattern) if "**/" in image_glob else search_root.glob(pattern)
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


def _deterministic_transforms(cfg: dict, keys: tuple[str, ...], with_label: bool) -> list:
    """Load -> channel-first -> RAS -> 1 mm isotropic resampling."""
    data_cfg = cfg["data"]
    transforms: list = [
        LoadImaged(keys=keys, image_only=True),
        EnsureChannelFirstd(keys=keys),
    ]
    if with_label:
        transforms.append(Lambdad(keys="label", func=_binarize_label(int(data_cfg["wmh_label_value"]))))
    modes = ("bilinear", "nearest") if with_label else ("bilinear",)
    transforms += [
        Orientationd(keys=keys, axcodes=data_cfg["orientation"], labels=(("L", "R"), ("P", "A"), ("I", "S"))),
        Spacingd(keys=keys, pixdim=data_cfg["target_spacing"], mode=modes),
    ]
    return transforms


def get_train_transforms(cfg: dict) -> Compose:
    """Training pipeline: preprocessing + balanced patch sampling + 3D augmentation."""
    aug = cfg["augmentation"]
    run = cfg["run"]
    patch = run["patch_size"]
    pos, neg = aug["pos_neg_ratio"]
    angle = float(np.deg2rad(aug["rotate_range_deg"]))

    transforms = _deterministic_transforms(cfg, KEYS, with_label=True)
    transforms += [
        # Crop the empty field of view around the head (computed on raw intensities > 0).
        CropForegroundd(keys=KEYS, source_key="image", margin=4, allow_smaller=True),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        # Guarantee every volume is at least one patch large.
        SpatialPadd(keys=KEYS, spatial_size=patch),
        # Class-balanced sampling: 2 patches centred on lesions for every background patch.
        RandCropByPosNegLabeld(
            keys=KEYS,
            label_key="label",
            spatial_size=patch,
            pos=pos,
            neg=neg,
            num_samples=run["num_samples"],
            allow_smaller=False,
        ),
        RandFlipd(keys=KEYS, prob=aug["flip_prob"], spatial_axis=0),
        RandFlipd(keys=KEYS, prob=aug["flip_prob"], spatial_axis=1),
        RandFlipd(keys=KEYS, prob=aug["flip_prob"], spatial_axis=2),
        RandRotate90d(keys=KEYS, prob=aug["rotate90_prob"], max_k=3, spatial_axes=(0, 1)),
        RandRotated(
            keys=KEYS,
            range_x=angle,
            range_y=angle,
            range_z=angle,
            prob=aug["rotate_prob"],
            mode=("bilinear", "nearest"),
            padding_mode="zeros",
            keep_size=True,
        ),
        RandScaleIntensityd(keys="image", factors=aug["intensity_factor"], prob=aug["intensity_scale_prob"]),
        RandShiftIntensityd(keys="image", offsets=aug["intensity_factor"], prob=aug["intensity_shift_prob"]),
        EnsureTyped(keys=KEYS, track_meta=False),
    ]
    return Compose(transforms)


def get_val_transforms(cfg: dict) -> Compose:
    """Validation pipeline: deterministic preprocessing on the whole volume."""
    transforms = _deterministic_transforms(cfg, KEYS, with_label=True)
    transforms += [
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        EnsureTyped(keys=KEYS, track_meta=False),
    ]
    return Compose(transforms)


def get_inference_transforms(cfg: dict) -> Compose:
    """Inference pipeline (image only). Keeps metadata so it can be inverted."""
    transforms = _deterministic_transforms(cfg, ("image",), with_label=False)
    transforms += [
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
