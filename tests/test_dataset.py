"""Unit tests for dataset discovery, splitting, clipping transforms, and LR scheduling."""

from __future__ import annotations

import copy
import math
import tempfile
import unittest
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from src.dataset import (
    BinarizeLabel,
    ClipNonZeroPercentiles,
    find_subjects,
    get_train_transforms,
    split_subjects,
)
from src.utils import load_config


def _write_dummy_nii(path: Path, shape: tuple[int, int, int] = (8, 8, 8), fill: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full(shape, fill, dtype=np.float32)
    nib.save(nib.Nifti1Image(arr, np.eye(4)), str(path))


class DatasetAndTrainTests(unittest.TestCase):
    def test_find_subjects_custom_glob_wmh_layout_and_split(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Synthetic-like layout
            _write_dummy_nii(root / "subj_a" / "flair_01.nii.gz")
            _write_dummy_nii(root / "subj_a" / "label.nii.gz")
            _write_dummy_nii(root / "subj_b" / "flair_02.nii.gz")
            _write_dummy_nii(root / "subj_b" / "label.nii.gz")

            pairs = find_subjects(root, image_glob="**/flair*.nii.gz", label_name="label.nii.gz")
            self.assertEqual(len(pairs), 2)

            # WMH Challenge layout with training/ and ignored additional_annotations/
            for site in ("Utrecht/0", "Singapore/50", "GE3T/100"):
                _write_dummy_nii(root / "wmh" / "training" / site / "pre" / "FLAIR.nii.gz")
                _write_dummy_nii(root / "wmh" / "training" / site / "wmh.nii.gz")
            _write_dummy_nii(root / "wmh" / "training" / "additional_annotations" / "Utrecht" / "0" / "pre" / "FLAIR.nii.gz")
            _write_dummy_nii(root / "wmh" / "training" / "additional_annotations" / "Utrecht" / "0" / "wmh.nii.gz")

            wmh_pairs = find_subjects(root / "wmh")
            self.assertEqual(len(wmh_pairs), 3)

            tr1, va1 = split_subjects(wmh_pairs, val_fraction=0.34, seed=42)
            tr2, va2 = split_subjects(wmh_pairs, val_fraction=0.34, seed=42)
            self.assertEqual((tr1, va1), (tr2, va2))
            self.assertEqual(len(tr1) + len(va1), 3)

            with self.assertRaises(ValueError):
                split_subjects(wmh_pairs[:1], val_fraction=0.34, seed=42)

    def test_binarize_label_excludes_other_pathology(self) -> None:
        lbl = np.array([0, 1, 2, 3], dtype=np.uint8)
        out = BinarizeLabel(wmh_value=1)(lbl)
        np.testing.assert_array_equal(out, np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))

        t_out = BinarizeLabel(wmh_value=1)(torch.tensor([0, 1, 2]))
        self.assertEqual(t_out.dtype, torch.float32)
        np.testing.assert_array_equal(t_out.numpy(), np.array([0.0, 1.0, 0.0], dtype=np.float32))

    def test_clip_nonzero_percentiles_and_transform_order(self) -> None:
        # Empty ~bm case should emit zero RuntimeWarnings and produce no NaN
        vol = np.full((16, 16, 16), 100.0, dtype=np.float32)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = ClipNonZeroPercentiles(1.0, 99.5)(vol)
            self.assertFalse(np.isnan(out).any())
            runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
            self.assertEqual(runtime_warns, [])

        # Extreme spike should be winsorized while preserving non-zero positivity
        spike_vol = np.full((16, 16, 16), 200.0, dtype=np.float32)
        spike_vol[0, 0, 0] = 50000.0
        clipped = ClipNonZeroPercentiles(1.0, 99.5)(spike_vol)
        self.assertLess(float(clipped.max()), 50000.0)

        cfg = load_config(mode="debug")
        train_tf = get_train_transforms(cfg)
        tf_names = [type(t).__name__ for t in train_tf.transforms]
        self.assertLess(tf_names.index("Lambdad"), tf_names.index("CropForegroundd"))

    def test_cosine_resume_lr_rescaling_monotonic(self) -> None:
        param = torch.nn.Parameter(torch.ones(2, 2))
        opt = torch.optim.AdamW([param], lr=1e-3)
        sched_old = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100, eta_min=1e-6)
        for _ in range(100):
            opt.step()
            sched_old.step()
        saved_state = copy.deepcopy(sched_old.state_dict())

        opt2 = torch.optim.AdamW([param], lr=1e-3)
        n_epochs = 150
        sched_new = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=n_epochs, eta_min=1e-6)
        sched_new.load_state_dict(saved_state)
        if sched_new.T_max != n_epochs:
            sched_new.T_max = n_epochs
            t = min(max(sched_new.last_epoch, 0), n_epochs)
            for pg, base_lr in zip(opt2.param_groups, sched_new.base_lrs):
                pg["lr"] = sched_new.eta_min + (base_lr - sched_new.eta_min) * (
                    1.0 + math.cos(math.pi * t / max(n_epochs, 1))
                ) / 2.0
            sched_new._last_lr = [pg["lr"] for pg in opt2.param_groups]

        lrs = [opt2.param_groups[0]["lr"]]
        for _ in range(101, 151):
            opt2.step()
            sched_new.step()
            lrs.append(opt2.param_groups[0]["lr"])
        for a, b in zip(lrs, lrs[1:]):
            self.assertGreaterEqual(a + 1e-12, b)


if __name__ == "__main__":
    unittest.main()
