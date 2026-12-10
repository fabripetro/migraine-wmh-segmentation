"""FastAPI integration tests, PDF concurrency/XML safety, oblique NiiVue alignment, and frontend checks."""

from __future__ import annotations

import concurrent.futures
import copy
import os
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
from fastapi.testclient import TestClient

import api.main as api_main
from api.report import generate_pdf_report
from src.evaluate import compute_challenge_metrics
from tests._helpers import make_synthetic_flair_nifti, make_tiny_checkpoint

ROOT = Path(__file__).resolve().parents[1]


class ApiAndFrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="wmh_api_tests_")
        cls._tmp_path = Path(cls._tmpdir.name)
        cls._ckpt_path = make_tiny_checkpoint(cls._tmp_path / "tiny_ckpt.pth", seed=7)

        cls._orig_state = {
            "JOBS_ROOT": api_main.JOBS_ROOT,
            "BATCHES_ROOT": api_main.BATCHES_ROOT,
            "DEFAULT_CHECKPOINT": api_main.DEFAULT_CHECKPOINT,
            "_ENGINE": api_main._ENGINE,
            "_ENGINE_ERROR": api_main._ENGINE_ERROR,
            "_JOBS": api_main._JOBS,
            "_BATCHES": api_main._BATCHES,
            "env_ckpt": os.environ.get("WMH_CHECKPOINT_PATH"),
            "env_dev": os.environ.get("WMH_DEVICE"),
        }

        jobs_dir = cls._tmp_path / "jobs"
        batches_dir = jobs_dir / "batches"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        batches_dir.mkdir(parents=True, exist_ok=True)

        os.environ["WMH_CHECKPOINT_PATH"] = str(cls._ckpt_path)
        os.environ["WMH_DEVICE"] = "cpu"
        api_main.JOBS_ROOT = jobs_dir
        api_main.BATCHES_ROOT = batches_dir
        api_main.DEFAULT_CHECKPOINT = str(cls._ckpt_path)
        api_main._ENGINE = None
        api_main._ENGINE_ERROR = None
        api_main._JOBS = {}
        api_main._BATCHES = {}

    @classmethod
    def tearDownClass(cls) -> None:
        api_main.JOBS_ROOT = cls._orig_state["JOBS_ROOT"]
        api_main.BATCHES_ROOT = cls._orig_state["BATCHES_ROOT"]
        api_main.DEFAULT_CHECKPOINT = cls._orig_state["DEFAULT_CHECKPOINT"]
        api_main._ENGINE = cls._orig_state["_ENGINE"]
        api_main._ENGINE_ERROR = cls._orig_state["_ENGINE_ERROR"]
        api_main._JOBS = cls._orig_state["_JOBS"]
        api_main._BATCHES = cls._orig_state["_BATCHES"]
        for key, env_name in (("env_ckpt", "WMH_CHECKPOINT_PATH"), ("env_dev", "WMH_DEVICE")):
            if cls._orig_state[key] is None:
                os.environ.pop(env_name, None)
            else:
                os.environ[env_name] = cls._orig_state[key]
        cls._tmpdir.cleanup()

    def test_api_analyze_uncompressed_oblique_qc_batch_and_security(self) -> None:
        oblique_nii = make_synthetic_flair_nifti(
            self._tmp_path / "oblique_las.nii", shape=(32, 32, 24), lps=True, oblique=True
        )
        scan_gz = make_synthetic_flair_nifti(
            self._tmp_path / "scan_sub01.nii.gz", shape=(32, 32, 24), lps=True, oblique=False
        )

        with TestClient(api_main.app) as client:
            # 1. Health & Index
            health = client.get("/api/v1/health")
            self.assertEqual(health.status_code, 200)
            self.assertTrue(health.json()["model_loaded"])
            self.assertEqual(client.get("/").status_code, 200)

            # 2. Path traversal / invalid job IDs -> 404
            self.assertEqual(client.get("/api/v1/jobs/not-a-uuid").status_code, 404)
            self.assertEqual(client.get("/api/v1/jobs/..%2F..%2Fetc").status_code, 404)
            self.assertEqual(client.get("/api/v1/batch/bad-id").status_code, 404)

            # 3. Deterministic 3-lesion oblique prediction (including 1-voxel punctate lesion)
            # to verify NiiVue convertMM2Frac(mm, true) and QC /filter cache invalidation
            engine = api_main.get_engine()
            orig_pred_prob = engine.predict_probability

            def _deterministic_prob(input_path, _validate=True, tta=None, brain_mask=None, apply_brain_mask=False):
                img = nib.load(str(input_path))
                p = np.zeros(img.shape[:3], dtype=np.float32)
                p[14:18, 14:18, 10:13] = 0.90  # large lesion
                p[10:12, 20:22, 12:14] = 0.85  # medium lesion
                p[21, 11, 15] = 0.92           # 1-voxel punctate lesion
                return p

            engine.predict_probability = _deterministic_prob
            try:
                res_post = client.post(
                    "/api/v1/analyze",
                    files={"file": ("oblique_las.nii", oblique_nii.read_bytes(), "application/octet-stream")},
                    data={"prob_threshold": "0.45", "min_lesion_voxels": "1", "skull_strip": "false", "tta": "true"},
                )
            finally:
                engine.predict_probability = orig_pred_prob

            self.assertEqual(res_post.status_code, 200)
            job_id = res_post.json()["job_id"]
            job_data = client.get(f"/api/v1/jobs/{job_id}").json()
            self.assertEqual(job_data["status"], "completed")
            self.assertEqual(job_data["stage"], "completed")
            self.assertEqual(job_data["progress_pct"], 100)
            self.assertEqual(job_data["original_filename"], "oblique_las.nii")
            self.assertTrue(job_data["result"]["provenance"]["tta"])
            lesions = job_data["result"]["lesions"]
            self.assertEqual(len(lesions), 3)

            # Viewer input for uncompressed .nii must be uncompressed canonical RAS
            vin = client.get(f"/api/v1/jobs/{job_id}/input?viewer=1")
            self.assertEqual(vin.status_code, 200)
            self.assertNotEqual(vin.content[:2], b"\x1f\x8b")
            vin_tmp = self._tmp_path / "vin_check.nii"
            vin_tmp.write_bytes(vin.content)
            self.assertEqual(nib.aff2axcodes(nib.load(str(vin_tmp)).affine), ("R", "A", "S"))

            # Viewer mask must be canonical RAS .nii.gz and ALL 3 lesions must hit mask==1 under mm2frac(mm, 0, true)
            vmask = client.get(f"/api/v1/jobs/{job_id}/mask?viewer=1")
            self.assertEqual(vmask.status_code, 200)
            self.assertEqual(vmask.content[:2], b"\x1f\x8b")
            vm_before_path = self._tmp_path / "vm_before.nii.gz"
            vm_before_path.write_bytes(vmask.content)
            vm_nii = nib.load(str(vm_before_path))
            self.assertEqual(nib.aff2axcodes(vm_nii.affine), ("R", "A", "S"))
            vm_arr = np.asarray(vm_nii.dataobj)
            inv_mat = np.linalg.inv(vm_nii.affine.astype(np.float64))
            dims = np.array(vm_nii.shape, dtype=np.float64)
            for l in lesions:
                mm = np.array(l["centroid_ras_mm"], dtype=np.float64)
                vox = (inv_mat @ np.append(mm, 1.0))[:3]
                frac = (vox + 0.5) / dims
                ivox = np.round(frac * dims - 0.5).astype(int)
                self.assertGreater(int(vm_arr[tuple(ivox)]), 0, f"Lesion #{l['id']} missed viewer_mask!")

            # QC filter keeping only lesion #3 (1-vx punctate) invalidates viewer_mask cache & updates PDF
            flt = client.post(f"/api/v1/jobs/{job_id}/filter", json={"approved_lesion_ids": [lesions[-1]["id"]]})
            self.assertEqual(flt.status_code, 200)
            self.assertEqual(flt.json()["result"]["summary"]["lesion_count"], 1)

            vmask_after = client.get(f"/api/v1/jobs/{job_id}/mask?viewer=1")
            vm_after_path = self._tmp_path / "vm_after.nii.gz"
            vm_after_path.write_bytes(vmask_after.content)
            self.assertEqual(int((np.asarray(nib.load(str(vm_after_path)).dataobj) > 0).sum()), 1)

            pdf_resp = client.get(f"/api/v1/jobs/{job_id}/report.pdf")
            self.assertEqual(pdf_resp.status_code, 200)
            self.assertTrue(pdf_resp.content.startswith(b"%PDF"))

            # 4. Concurrent PDF generation with XML special characters
            job_dir = api_main.JOBS_ROOT / job_id
            fake_res = copy.deepcopy(flt.json()["result"])
            fake_res["provenance"]["checkpoint_path"] = "ckpt_<v1>&test.pth"

            def _make_pdf(idx: int) -> bytes:
                p = job_dir / f"concurrent_{idx}.pdf"
                generate_pdf_report(
                    job_id=f"{job_id[:8]}<&>{idx}",
                    input_path=job_dir / "input.nii",
                    mask_path=job_dir / "mask.nii.gz",
                    result=fake_res,
                    output_pdf_path=p,
                    params={"filename": "scan_<A>&B.nii.gz", "tta": True},
                )
                return p.read_bytes()

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                for pdf_bytes in ex.map(_make_pdf, range(4)):
                    self.assertTrue(pdf_bytes.startswith(b"%PDF"))

            # 5. Batch filename filter & CSV tta column
            b_resp = client.post(
                "/api/v1/batch",
                files=[
                    ("files", ("sub-01_wmh_flair.nii.gz", scan_gz.read_bytes(), "application/gzip")),
                    ("files", ("sub-01_wmh.nii.gz", scan_gz.read_bytes(), "application/gzip")),
                ],
                data={"prob_threshold": "0.45", "min_lesion_voxels": "1", "tta": "true"},
            )
            self.assertEqual(b_resp.status_code, 200)
            b_data = b_resp.json()
            self.assertEqual(b_data["total_subjects"], 1)
            b_status = client.get(f"/api/v1/batch/{b_data['batch_id']}").json()
            self.assertEqual(b_status["status"], "completed", msg=f"Batch failed: {b_status}")
            self.assertEqual(b_status["completed_subjects"], 1)
            self.assertEqual(b_status["failed_subjects"], 0)
            self.assertEqual(
                b_status["items"][0]["status"],
                "completed",
                msg=f"Batch item failed: {b_status['items'][0].get('error')}",
            )
            csv_resp = client.get(f"/api/v1/batch/{b_data['batch_id']}/export.csv")
            self.assertEqual(csv_resp.status_code, 200)
            csv_lines = csv_resp.text.splitlines()
            self.assertEqual(len(csv_lines), 2)
            header = csv_lines[0].split(",")
            row = csv_lines[1].split(",")
            self.assertIn("status", header)
            self.assertIn("tta", header)
            self.assertEqual(row[header.index("status")], "completed")
            self.assertEqual(row[header.index("tta")], "True")

            # 6. Upload cap -> HTTP 413
            prev_cap = os.environ.get("WMH_MAX_UPLOAD_BYTES")
            try:
                os.environ["WMH_MAX_UPLOAD_BYTES"] = "512"
                big = client.post(
                    "/api/v1/analyze",
                    files={"file": ("too_big.nii.gz", b"x" * 1024, "application/gzip")},
                )
                self.assertEqual(big.status_code, 413)
            finally:
                if prev_cap is None:
                    os.environ.pop("WMH_MAX_UPLOAD_BYTES", None)
                else:
                    os.environ["WMH_MAX_UPLOAD_BYTES"] = prev_cap

    def test_streamlit_helpers_and_frontend_guards(self) -> None:
        from app.app import _is_excluded_nifti, dice

        self.assertFalse(_is_excluded_nifti("subject1_flair.nii.gz"))
        self.assertFalse(_is_excluded_nifti("patient1_flair.nii.gz"))
        self.assertFalse(_is_excluded_nifti("sub-01_wmh_flair.nii.gz"))
        self.assertTrue(_is_excluded_nifti("wmh.nii.gz"))
        self.assertTrue(_is_excluded_nifti("sub-01_T1w.nii.gz"))

        gt_raw = np.zeros((10, 10, 10), dtype=np.uint8)
        gt_raw[1:4, 1:4, 1:4] = 1
        gt_raw[6:8, 6:8, 6:8] = 2
        pred = np.zeros((10, 10, 10), dtype=np.uint8)
        pred[1:4, 1:4, 1:4] = 1
        pred[6:8, 6:8, 6:8] = 1
        self.assertAlmostEqual(
            dice(pred, gt_raw == 1, valid_mask=(gt_raw != 2)),
            compute_challenge_metrics(gt_raw, pred, zooms=(1.0, 1.0, 1.0))["dsc"],
            places=4,
        )

        app_js = (ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
        for token in ("mm2frac(mmVec, 0, true)", "show3Dcrosshair: true", "crosshairGap: 8", "setCrosshairWidth"):
            self.assertIn(token, app_js)
        self.assertIn("nameSpan.textContent = String(item.subject_id", app_js)
        self.assertNotIn("btn.innerHTML", app_js)
        for token in ("openJobFromUrl", "syncJobUrl", "searchParams.set(\"job\"", "renderPipelineProgress", "resetResultsUI", "getAnalyzeButtonLabel"):
            self.assertIn(token, app_js)

        index_html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
        for token in ("help-tip-trigger", "pipeline-steps", "qc-hint-banner"):
            self.assertIn(token, index_html)

        self.assertEqual(api_main._csv_safe("=SUM(A1:A2)"), "'=SUM(A1:A2)")
        self.assertEqual(api_main._csv_safe("sub-01"), "sub-01")

        from src.download_weights import compute_sha256, verify_checkpoint

        dummy_ckpt = self._tmp_path / "dummy_weights.pth"
        dummy_ckpt.write_bytes(b"neurowmh-test-weights")
        digest = compute_sha256(dummy_ckpt)
        self.assertTrue(verify_checkpoint(dummy_ckpt, digest))
        self.assertFalse(verify_checkpoint(dummy_ckpt, "0" * 64))

    def test_frontend_is_fully_offline(self) -> None:
        import re

        index_html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
        asset_loads = re.findall(r"""<(?:script|link|img|source|iframe)[^>]+(?:src|href)=["'](https?://[^"']+)""", index_html)
        self.assertEqual(asset_loads, [], f"index.html loads external assets: {asset_loads}")
        self.assertNotIn("cdn.tailwindcss.com", index_html)
        for rel in ("niivue.umd.js", "tailwind.css", "fonts.css", "fonts/inter-latin-400-normal.woff2"):
            self.assertTrue((ROOT / "frontend" / "vendor" / rel).is_file(), f"missing vendored asset: {rel}")
        for css in ("fonts.css", "tailwind.css"):
            text = (ROOT / "frontend" / "vendor" / css).read_text(encoding="utf-8")
            self.assertNotRegex(text, r"(?i)url\(\s*[\"']?(?:https?:)?//|@import", f"{css} loads a remote resource")
        with TestClient(api_main.app) as client:
            for path in (
                "/static/vendor/niivue.umd.js",
                "/static/vendor/tailwind.css",
                "/static/vendor/fonts.css",
                "/favicon.ico",
                "/static/favicon.svg",
                "/api/v1/demo-scan",
            ):
                self.assertEqual(client.get(path).status_code, 200, path)

    def test_ttl_cleanup_removes_only_expired_jobs_and_batches(self) -> None:
        import time
        import uuid

        now = time.time()
        ttl = 3600.0

        def _make_job(age_sec: float) -> str:
            jid = uuid.uuid4().hex
            jdir = api_main.JOBS_ROOT / jid
            jdir.mkdir(parents=True)
            (jdir / "job.json").write_text("{}", encoding="utf-8")
            (jdir / "input.nii.gz").write_bytes(b"x")
            for p in (jdir / "job.json", jdir / "input.nii.gz", jdir):
                os.utime(p, (now - age_sec, now - age_sec))
            return jid

        old_job = _make_job(5 * ttl)
        fresh_job = _make_job(60)
        active_job = _make_job(1.5 * ttl)
        api_main._JOBS[active_job] = {"job_id": active_job, "status": "processing"}
        api_main._JOBS[old_job] = {"job_id": old_job, "status": "completed"}

        old_batch = uuid.uuid4().hex
        fresh_batch = uuid.uuid4().hex
        for bid, age in ((old_batch, 5 * ttl), (fresh_batch, 60)):
            bfile = api_main.BATCHES_ROOT / f"{bid}.json"
            bfile.write_text("{}", encoding="utf-8")
            os.utime(bfile, (now - age, now - age))
        api_main._BATCHES[old_batch] = {"batch_id": old_batch, "items": []}

        stats = api_main.cleanup_expired_jobs(ttl, now=now)

        self.assertGreaterEqual(stats["jobs"], 1)
        self.assertGreaterEqual(stats["batches"], 1)
        self.assertFalse((api_main.JOBS_ROOT / old_job).exists())
        self.assertNotIn(old_job, api_main._JOBS)
        self.assertTrue((api_main.JOBS_ROOT / fresh_job).exists())
        self.assertTrue((api_main.JOBS_ROOT / active_job).exists(), "running job must survive until 2x TTL")
        self.assertFalse((api_main.BATCHES_ROOT / f"{old_batch}.json").exists())
        self.assertNotIn(old_batch, api_main._BATCHES)
        self.assertTrue((api_main.BATCHES_ROOT / f"{fresh_batch}.json").exists())
        self.assertTrue(api_main.BATCHES_ROOT.exists(), "the batches/ directory itself must never be removed")
        self.assertEqual(api_main.cleanup_expired_jobs(0.0, now=now), {"jobs": 0, "batches": 0})

        with TestClient(api_main.app) as client:
            self.assertEqual(client.get(f"/api/v1/jobs/{old_job}").status_code, 404)

        api_main._JOBS.pop(active_job, None)


if __name__ == "__main__":
    unittest.main()
