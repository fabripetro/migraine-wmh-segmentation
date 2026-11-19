"""Unit & CPU integration tests for inference engine, unified WMHSegmenter, and evaluation metrics."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import nibabel as nib
import numpy as np
import torch
from monai.data import MetaTensor
from monai.transforms import Compose, InvertibleTransform, NormalizeIntensityd, Orientationd, Spacingd

import src.evaluate as src_evaluate
from src.evaluate import compute_challenge_metrics
from src.inference import WMHSegmenter, format_report
from src.inference_engine import (
    WMHInferenceEngine,
    _spatial_invert_transforms,
    compute_morphological_brain_mask,
    filter_wmh_clusters,
    recompute_filtered_result,
    validate_flair_volume,
)
from tests._helpers import make_synthetic_flair_nifti, make_tiny_checkpoint


class InferenceAndEvalTests(unittest.TestCase):
    def test_filter_wmh_clusters_monotonic_and_punctate(self) -> None:
        prob = np.zeros((16, 16, 16), dtype=np.float32)
        prob[2, 2, 2] = 0.48
        prob[5, 5, 5] = 0.70
        prob[8:10, 8, 8] = 0.47
        prob[12:15, 12, 12] = 0.47
        bm = np.ones_like(prob, dtype=bool)

        masks = {
            k: filter_wmh_clusters(prob, bm, prob_threshold=0.45, min_lesion_voxels=k, voxel_vol=3.0)
            for k in (1, 2, 3, 4)
        }
        for k in (1, 2, 3):
            self.assertTrue(np.all(masks[k] >= masks[k + 1]))
        self.assertEqual(int(masks[3][2, 2, 2]), 0)
        self.assertEqual(int(masks[3][5, 5, 5]), 1)

    def test_morphological_brain_mask_orientation_agnostic(self) -> None:
        shape = (40, 40, 40)
        xx, yy, zz = np.ogrid[:40, :40, :40]
        vol = ((((xx - 20) / 11.0) ** 2 + ((yy - 20) / 13.0) ** 2 + ((zz - 20) / 11.0) ** 2) <= 1.0).astype(np.float32) * 500.0
        for zooms in ((1.0, 1.0, 3.0), (3.0, 1.0, 1.0), (1.0, 3.0, 1.0)):
            mask = compute_morphological_brain_mask(vol, np.diag([*zooms, 1.0]))
            self.assertEqual(mask.shape, shape)
            self.assertTrue(np.any(mask))

    def test_validate_flair_volume_and_challenge_metrics(self) -> None:
        bin_mask = np.zeros((16, 16, 16), dtype=np.uint8)
        bin_mask[4:8, 4:8, 4:8] = 1
        with self.assertRaises(ValueError):
            validate_flair_volume(nib.Nifti1Image(bin_mask, np.eye(4)))
        with self.assertRaises(ValueError):
            validate_flair_volume(nib.Nifti1Image(np.ones((16, 16), dtype=np.float32), np.eye(4)))
        nan_vol = np.linspace(1.0, 100.0, 16 * 16 * 16, dtype=np.float32).reshape(16, 16, 16)
        nan_vol[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_flair_volume(nib.Nifti1Image(nan_vol, np.eye(4)))

        gt_raw = np.zeros((12, 12, 12), dtype=np.uint8)
        gt_raw[1:4, 1:4, 1:4] = 1
        gt_raw[7:10, 7:10, 7:10] = 2  # other pathology
        pred = np.zeros((12, 12, 12), dtype=np.uint8)
        pred[1:4, 1:4, 1:4] = 1
        pred[7:10, 7:10, 7:10] = 1
        m = compute_challenge_metrics(gt_raw, pred, zooms=(1.0, 1.0, 1.0))
        self.assertAlmostEqual(m["dsc"], 1.0, places=4)
        self.assertEqual(m["lesion_f1"], 1.0)

    def test_engine_ensemble_skull_strip_and_unified_segmenter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt1 = make_tiny_checkpoint(root / "ckpt1.pth", seed=1)
            ckpt2 = make_tiny_checkpoint(root / "ckpt2.pth", seed=2)
            scan = make_synthetic_flair_nifti(root / "subj" / "flair.nii.gz", oblique=True, lps=True)

            engine = WMHInferenceEngine(checkpoint_path=[ckpt1, ckpt2], device="cpu")
            mask_path = root / "out" / "mask.nii.gz"
            labels_path = root / "out" / "labels.nii.gz"
            prob_path = root / "out" / "prob.nii.gz"
            res = engine.predict(
                scan,
                output_mask_path=mask_path,
                output_labels_path=labels_path,
                output_prob_path=prob_path,
                prob_threshold=0.35,
                min_lesion_voxels=1,
                skull_strip=True,
                tta=True,
            )
            self.assertTrue(mask_path.exists() and labels_path.exists() and prob_path.exists())
            prob_nii = nib.load(str(prob_path))
            prob_arr = np.asarray(prob_nii.get_fdata(dtype=np.float32))
            self.assertEqual(prob_arr.shape, nib.load(str(scan)).shape[:3])
            self.assertTrue(np.all(np.isfinite(prob_arr)))
            self.assertGreaterEqual(float(prob_arr.min()), -1e-4)
            self.assertLessEqual(float(prob_arr.max()), 1.0 + 1e-4)
            prov = res["provenance"]
            self.assertTrue(prov["tta"])
            self.assertTrue(prov["skull_strip"])
            self.assertIn("ckpt1.pth", prov["checkpoint_path"])
            self.assertIn("ckpt2.pth", prov["checkpoint_path"])
            self.assertEqual(prov["model_architecture"], "ensemble(unet+unet)")

            # Verify apply_brain_mask=True actually changes probabilities when outside noise exists
            nii_orig = nib.load(str(scan))
            noisy_arr = np.asarray(nii_orig.get_fdata(dtype=np.float32)).copy()
            noisy_arr[:10, :10, :10] = 8000.0
            noisy_scan = root / "noisy.nii.gz"
            nib.save(nib.Nifti1Image(noisy_arr, nii_orig.affine), str(noisy_scan))
            bm = np.ones(noisy_arr.shape, dtype=bool)
            bm[:10, :10, :10] = False
            p_unmasked = engine.predict_probability(noisy_scan, _validate=False, brain_mask=bm, apply_brain_mask=False)
            p_masked = engine.predict_probability(noisy_scan, _validate=False, brain_mask=bm, apply_brain_mask=True)
            self.assertGreater(float(np.max(np.abs(p_unmasked - p_masked))), 1e-4)

            # Verify recompute_filtered_result updates summary & filtered mask
            recomp_mask = root / "out" / "filtered_mask.nii.gz"
            kept_ids = [res["lesions"][0]["id"]] if res["lesions"] else []
            filtered = recompute_filtered_result(
                res, approved_lesion_ids=kept_ids, labels_nii_path=labels_path, output_mask_path=recomp_mask
            )
            self.assertEqual(filtered["summary"]["lesion_count"], len(kept_ids))
            self.assertTrue(filtered["provenance"]["qc_filtered"])

            # Verify unified WMHSegmenter produces compatible output and saves artifacts
            seg = WMHSegmenter(ckpt1, device="cpu")
            seg_out = seg.predict(scan, output_dir=root / "cli_out", threshold=0.35, save_probability=True, tta=True)
            self.assertIn("summary", seg_out["biomarkers"])
            self.assertIn("provenance", seg_out["biomarkers"])
            self.assertTrue(Path(seg_out["mask_path"]).exists())
            self.assertTrue(Path(seg_out["prob_path"]).exists())
            self.assertTrue(Path(seg_out["json_path"]).exists())
            report_text = format_report(seg_out["biomarkers"])
            self.assertIn("PWMH / DWMH", report_text)
            self.assertIn("TTA / Skull-strip", report_text)

    def test_spatial_invert_transforms_excludes_invertible_intensity(self) -> None:
        class _FakeInvertibleNormalize(NormalizeIntensityd, InvertibleTransform):
            def inverse(self, data):
                raise AssertionError("Intensity inverse must never be called!")

        comp = Compose(
            [
                Orientationd(keys="image", axcodes="RAS"),
                Spacingd(keys="image", pixdim=(1.0, 1.0, 1.0)),
                _FakeInvertibleNormalize(keys="image", nonzero=True, channel_wise=True),
            ]
        )
        spatial_only = _spatial_invert_transforms(comp)
        inner = list(spatial_only.flatten().transforms)
        self.assertEqual(len(inner), 2)
        self.assertIsInstance(inner[0], Orientationd)
        self.assertIsInstance(inner[1], Spacingd)
        self.assertFalse(any(isinstance(t, _FakeInvertibleNormalize) for t in inner))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = make_tiny_checkpoint(root / "ckpt_inv.pth", seed=11)
            scan = make_synthetic_flair_nifti(root / "oblique_lps.nii.gz", shape=(28, 28, 20), oblique=True, lps=True)
            orig_shape = nib.load(str(scan)).shape[:3]
            engine = WMHInferenceEngine(checkpoint_path=ckpt, device="cpu")
            member = engine.members[0]
            data = member["pre"]({"image": str(scan)})
            data["image"].applied_operations.append(
                {"class": "NormalizeIntensity", "id": 999999, "extra_info": {"subs": [10.0], "divs": [2.0]}}
            )
            spatial_shape = tuple(data["image"].shape[1:])
            probs = torch.full((2, *spatial_shape), 0.25, dtype=torch.float32)
            probs[1] = 0.75
            data_post = {"image": data["image"], "pred": MetaTensor(probs)}
            inverted = member["post"](data_post)["pred"].detach().cpu().numpy()[1]
            self.assertEqual(inverted.shape, orig_shape)
            self.assertTrue(np.all(np.isfinite(inverted)))
            self.assertGreaterEqual(float(inverted.min()), -1e-4)
            self.assertLessEqual(float(inverted.max()), 1.0 + 1e-4)

    def test_evaluate_cli_with_threshold_sweep(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = make_tiny_checkpoint(root / "tiny.pth", seed=5)
            data_dir = root / "test_data"
            for site, subj, oblique in (("SiteA", "1", False), ("SiteB", "2", True)):
                flair_p = make_synthetic_flair_nifti(
                    data_dir / site / subj / "pre" / "FLAIR.nii.gz",
                    shape=(28, 28, 20),
                    oblique=oblique,
                    lps=True,
                )
                nii = nib.load(str(flair_p))
                lbl = np.zeros(nii.shape[:3], dtype=np.uint8)
                lbl[11:15, 11:15, 8:11] = 1
                lbl[2:5, 2:5, 2:5] = 2  # other pathology excluded by challenge protocol
                nib.save(nib.Nifti1Image(lbl, nii.affine), str(data_dir / site / subj / "wmh.nii.gz"))

            out_json = root / "out" / "metrics.json"
            out_csv = root / "out" / "subjects.csv"
            argv = [
                "evaluate.py",
                "--data_dir",
                str(data_dir),
                "--checkpoint",
                str(ckpt),
                "--device",
                "cpu",
                "--threshold",
                "0.45",
                "--sweep_thresholds",
                "0.35",
                "0.45",
                "0.55",
                "--output_json",
                str(out_json),
                "--output_csv",
                str(out_csv),
            ]
            buf = io.StringIO()
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(buf):
                src_evaluate.main()

            self.assertTrue(out_json.exists() and out_csv.exists())
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["overall"]["n_subjects"], 2)
            self.assertEqual(sorted(payload["by_scanner"].keys()), ["SiteA", "SiteB"])
            self.assertEqual(list(payload["threshold_sweep"].keys()), ["0.35", "0.45", "0.55"])
            self.assertEqual(payload["threshold_sweep"]["0.45"]["overall"], payload["overall"])
            self.assertEqual(len(out_csv.read_text(encoding="utf-8").splitlines()), 3)

    def test_colab_bundles_match_workspace(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        for rel_nb in ("notebooks/colab_training.ipynb", "notebooks/colab_evaluation.ipynb"):
            nb_path = repo_root / rel_nb
            self.assertTrue(nb_path.exists(), f"Missing notebook: {rel_nb}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            b64 = "".join(nb["cells"][6]["source"]).split('CODE_BUNDLE_B64 = """')[1].split('"""')[0]
            with zipfile.ZipFile(io.BytesIO(base64.b64decode(b64))) as zf:
                names = zf.namelist()
                self.assertEqual(len(names), 11, f"{rel_nb}: expected 11 bundled files, got {len(names)}")
                for name in names:
                    self.assertEqual(
                        (repo_root / name).read_bytes(),
                        zf.read(name),
                        f"{rel_nb} bundle out of sync: {name}",
                    )


if __name__ == "__main__":
    unittest.main()
