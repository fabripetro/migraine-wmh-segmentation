# 🧠 NeuroWMH — Automated 3D Migraine WMH Segmentation

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch + MONAI](https://img.shields.io/badge/PyTorch-%26%20MONAI-EE4C2C?logo=pytorch&logoColor=white)](https://monai.io/)
[![FastAPI + NiiVue WebGL2](https://img.shields.io/badge/FastAPI-WebGL2%20MPR-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Google Antigravity](https://img.shields.io/badge/Built%20with-Google%20Antigravity%20AI-06b6d4)](#-neurowmh--automated-3d-migraine-wmh-segmentation)
[![License: MIT](https://img.shields.io/badge/License-MIT-zinc)](LICENSE)

**End-to-end 3D deep learning workstation for White Matter Hyperintensity (WMH) segmentation on T2-FLAIR brain MRI — featuring direct hospital DICOM ingestion, WebGL2 multiplanar visualization, Human-in-the-Loop QC, and automated PDF reporting.**

> **Clinician / End-User Guide:** Looking for a non-technical step-by-step walkthrough on uploading hospital DICOMs, navigating 3D slices, rejecting artifacts, and downloading PDF reports? Read **[`USER_GUIDE.md`](USER_GUIDE.md)**.

https://github.com/user-attachments/assets/702d97de-d19b-43e2-931d-1d9b1c7382d9

---

## Project Background

NeuroWMH is an independent experimental project developed purely for fun and as a hands-on exploration of AI-assisted software engineering using **[Google Antigravity](https://antigravity.google/)**.

The project was built as a personal learning initiative, driven by curiosity about medical imaging, deep learning, and automated neuroimaging workflows.

I do not have a professional background in neurology, neurosurgery, or medical imaging. The goal was not to develop a clinically validated diagnostic tool, but to explore how modern AI-assisted development environments can help transform an idea into a structured, functional software application.

AI-assisted development was used throughout the entire engineering process, including architecture exploration, implementation, debugging, and documentation.

This project is intended for educational and research exploration only. It is not a medical device and its outputs must not be used for clinical diagnosis or treatment decisions.

---

## Why NeuroWMH?

Migraine — especially **migraine with aura** — is associated with a higher burden of small, punctate **deep white matter hyperintensities (`DWMH`)** ([Kruit et al., *JAMA* 2004](https://pubmed.ncbi.nlm.nih.gov/14747499/); [Bashir et al., *Neurology* 2013](https://pubmed.ncbi.nlm.nih.gov/23986296/)). Manual slice-by-slice counting is slow and operator-dependent, while raw WMH lesions occupy under **0.1%** of brain voxels.

While existing academic WMH segmentation tools (such as **DeepWMH** or **MARS-WMH**) are primarily **CLI-only** research pipelines focused on offline batch scripting, **NeuroWMH** is built as a **complete, 100% offline, T2-FLAIR-only, interactive WebGL2 workstation** — combining direct hospital DICOM ingestion, live step-by-step pipeline transparency, **human-in-the-loop lesion QC**, BIDS-ready **batch CSV export**, and automated **multiplanar PDF reporting** in a single turnkey deployment:

| Capability | What It Does |
|---|---|
| **Zero-Friction Hospital DICOM & NIfTI** | Accepts `.nii` / `.nii.gz`, raw **hospital PACS `.zip` archives**, and **multi-slice `.dcm`/`.dicom`/`.ima` uploads** via pure-Python [`src/dicom_utils.py`](src/dicom_utils.py) (optional `pydicom` acceleration) — auto-selects T2-FLAIR using DICOM tags & MR physics (`TI`, `TR`, `TE`), converts **LPS+ → RAS+**, and strips PHI headers. |
| **Domain-Robust 3D Inference Engine** | 3D **SegResNet** (~18.8M params, MONAI; also supports residual 3D **UNet** & multi-model ensembles) with sagittal-flip **TTA**, hybrid linear + nearest native-grid probability inversion, adaptive unstripped scalp-fat outlier taming, and thick-slice (`>= 2.5 mm³`) confident `~3 mm³` punctate lesion preservation. |
| **Quantitative Anatomical Biomarkers** | Exact voxel volumetry ($\|\det A_{3\times3}\|$), **Periventricular (`PWMH` ≤ 10 mm) vs. Deep (`DWMH` > 10 mm)** compartmentalization, brain-normalized WMH load (`%`), **Left/Right** laterality & Asymmetry Index (`AI`), and optional **HD-BET** / Otsu brain extraction. |
| **Interactive WebGL2 PACS Studio** | **FastAPI** async queue + **NiiVue WebGL2** 3D/MPR viewer + **Human-in-the-Loop QC** (click to jump to any lesion, uncheck false positives to recompute biomarkers, `.nii.gz` masks, and `.pdf` reports live). |

---

## Architecture

```mermaid
flowchart LR
    A["Hospital DICOM (.zip / .dcm)<br/>or NIfTI (.nii / .nii.gz)"] --> B["src/dicom_utils.py<br/>Auto-FLAIR · LPS+ → RAS+ · Anon"]
    B --> C["FastAPI Queue<br/>/api/v1/analyze & /batch"]
    C --> D["WMHInferenceEngine<br/>1mm Iso · Sliding Window + TTA · Invertd · cc3d"]
    D --> E["mask.nii.gz + JSON Biomarkers"]
    D --> F["Multiplanar ReportLab PDF"]
    E --> G["NiiVue WebGL2 Studio + Live QC"]
    F --> G
```

---

## Quick Start

### 1. Local Installation (CPU, 4 GB Laptop GPU, or Workstation GPU)
```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install --upgrade pip

# Pick PyTorch matching your GPU (or standard CPU wheel):
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### 2. Download Pre-Trained Weights (1 Command)
Download and verify the default 3D **SegResNet** (`18.8M` params) checkpoint into `checkpoints/best_model_segresnet.pth`:
```bash
python src/download_weights.py
# Or verify an already-present local checkpoint:
python src/download_weights.py --verify-only
```
| Artifact | Default Path | SHA-256 Checksum |
|---|---|---|
| `best_model_segresnet.pth` | `checkpoints/best_model_segresnet.pth` | `b65b04b63def7dd93d39911d43aa15521a382cc83d3e4d5e71e6848722e806e4` |

*(You can also point to any custom checkpoint via `WMH_CHECKPOINT_PATH=/path/to/model.pth` or `checkpoints/best_model.pth`.)*

### 3. Launch the Web Workstation
```bash
source .venv/bin/activate
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser — or follow **[`USER_GUIDE.md`](USER_GUIDE.md)**.

### 4. Docker Deployment (Production CPU Container)
```bash
docker compose up --build       # mounts ./checkpoints read-only, exposes port 8000
curl http://localhost:8000/api/v1/health
```
The image is **slim** (CPU PyTorch + web runtime only, see [`requirements-api.txt`](requirements-api.txt); Streamlit/pandas/plotly live in [`requirements-dev.txt`](requirements-dev.txt)).

**Hospital-ready behaviour**
* **100% offline UI** — NiiVue, compiled Tailwind CSS and fonts are vendored in [`frontend/vendor/`](frontend/vendor); no CDN or internet access is needed in the browser.
* **Automatic data retention** — job inputs, masks and reports in `WMH_JOBS_DIR` are deleted after `WMH_JOB_TTL_HOURS` of inactivity (default `24`, `0` disables; sweep every `WMH_CLEANUP_INTERVAL_MIN`, default `15`).
* **Shareable results** — the viewer URL keeps `?job=<id>`, so a completed analysis can be reopened or bookmarked until it expires.

---

## Benchmark & Multi-Scanner Validation

Evaluated on the official **MICCAI 2017 WMH Segmentation Challenge** ([doi:10.34894/AECRSD](https://doi.org/10.34894/AECRSD)) **full 110-subject test set** across all 5 scanners following Kuijf et al. (*IEEE TMI*, 2019), excluding label `2` (*other pathology*), using the single-channel T2-FLAIR **`SegResNet` (`18.8M` params, `best_model_segresnet.pth`)** with `--tta --threshold 0.45`:

| Scanner / Hospital Site | Domain Status | n | DSC ↑ | HD95 (mm) ↓ | AVD (%) ↓ | Lesion Recall (%) ↑ | Lesion F1 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| `Amsterdam/GE1T5` (1.5T) | **Unseen scanner** | 10 | 0.7127 | 6.00 | 45.6 | 76.5 | 0.8010 |
| `Amsterdam/GE3T` (3T) | Seen site | 30 | 0.7284 | 4.55 | 40.1 | 71.9 | 0.7521 |
| `Amsterdam/Philips_VU .PETMR_01.` | **Unseen scanner** | 10 | 0.7485 | 5.71 | 21.8 | 52.7 | 0.6580 |
| `Singapore` (Siemens TrioTim 3T) | Seen site | 30 | 0.7824 | 4.27 | 23.3 | 62.7 | 0.6985 |
| `Utrecht` (Philips Achieva 3T) | Seen site | 30 | 0.7352 | 9.08 | 26.7 | 55.0 | 0.6190 |
| **Overall Mean (Full Official Test Set)** | **All 5 Scanners** | **110** | **0.7454** | **5.95** | **30.7** | **63.4** | **0.6970** |

![MICCAI WMH Test Benchmark (110 scans)](docs/scanner_benchmark.png)

### Model Ablation & Ensemble Comparison (Full 110-Subject Test Set, Threshold `0.45`)

| Configuration | TTA | n | DSC ↑ | HD95 (mm) ↓ | AVD (%) ↓ | Lesion Recall (%) ↑ | Lesion F1 ↑ | Runtime (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| UNet 4.8M (`best_model.pth`) | True | 110 | 0.7138 | 8.99 | 38.1 | 48.5 | 0.5610 | 439.6 |
| UNet 12.9M (`best_model_strada_b.pth`) | True | 110 | 0.7139 | 9.54 | 42.0 | 54.5 | 0.5851 | 563.6 |
| 3-Model Ensemble (SegResNet + UNet 4.8M + UNet 12.9M) | True | 110 | 0.7410 | 7.22 | 33.8 | 53.5 | 0.6236 | 1422.9 |
| 2-Model Ensemble (SegResNet + UNet 4.8M) | True | 110 | **0.7465** | 6.76 | 32.0 | 54.3 | 0.6422 | 1074.0 |
| SegResNet 18.8M (No TTA) | False | 110 | 0.7439 | 6.50 | 31.0 | **63.8** | 0.6943 | 629.6 |
| **SegResNet 18.8M (`best_model_segresnet.pth`, Default)** | **True** | **110** | 0.7454 | **5.95** | **30.7** | 63.4 | **0.6970** | 1306.6 |

### Threshold Sensitivity Analysis (`SegResNet 18.8M + TTA`, 110 Scans)

| Threshold | n | DSC ↑ | HD95 (mm) ↓ | AVD (%) ↓ | Lesion Recall (%) ↑ | Lesion F1 ↑ |
|---:|---:|---:|---:|---:|---:|---:|
| 0.35 | 110 | 0.7265 | 6.04 | 44.5 | **66.0** | 0.6963 |
| 0.40 | 110 | 0.7371 | 5.90 | 36.8 | 64.6 | **0.6990** |
| 0.42 | 110 | 0.7409 | **5.88** | 34.1 | 64.1 | 0.6986 |
| **0.45 (Default)** | **110** | 0.7454 | 5.95 | 30.7 | 63.4 | 0.6970 |
| 0.48 | 110 | 0.7497 | 5.98 | 27.7 | 62.8 | 0.6940 |
| 0.50 | 110 | **0.7522** | 5.96 | **25.8** | 62.6 | 0.6926 |

> **Why `SegResNet 18.8M + TTA` at `0.45` is the default:**
> 1. **Best punctate lesion detection:** `0.6970` Lesion F1 and `63.4%` Lesion Recall — outperforming standalone UNets (`+11.2` to `+13.6` F1) and ensembles (`+5.5` to `+7.3` F1), where equal-weight averaging with UNet dilutes small punctate WMH clusters below threshold.
> 2. **Lowest boundary & volume error:** `5.95 mm` HD95 and `30.7%` AVD across all 5 vendors (including unseen `1.5T` and `PET-MR` scanners).
> 3. **Proven TTA benefit:** Sagittal-flip TTA reduces HD95 by `0.55 mm` (`6.50 → 5.95 mm`) and improves DSC, AVD, and Lesion F1 with zero retraining.

<details>
<summary><strong>Reproduce Evaluation Benchmarks (Fast Stratified or Full 110-Scan Test Set)</strong></summary>

```bash
# Fast stratified benchmark (1 subject per scanner across all 5 vendors):
python src/evaluate.py --data_dir data/real/doi-10.34894-aecrsd/test --checkpoint checkpoints/best_model_segresnet.pth --max_per_scanner 1 --tta --threshold 0.45

# Full 110-subject official multi-scanner evaluation (GPU recommended):
python src/evaluate.py --data_dir data/real/doi-10.34894-aecrsd/test --checkpoint checkpoints/best_model_segresnet.pth --tta --threshold 0.45 --sweep_thresholds 0.35 0.40 0.42 0.45 0.48 0.50
```

Or run the self-contained interactive Colab notebook: [`notebooks/colab_evaluation.ipynb`](notebooks/colab_evaluation.ipynb).

</details>

---

## Pushing Further: Training Upgrades & Path to MICCAI Top-3

The repository's training pipeline (`configs/config.yaml`, `src/dataset.py`, `src/train.py`) already includes **Strada B** domain-robustness upgrades while staying **100% backward-compatible** with legacy checkpoints:

1. **Included & Ready in `feat` / `main`**:
   * `clip_percentiles: [1.0, 99.5]` — non-zero winsorization prior to z-scoring to prevent bright scalp-fat tails from compressing brain contrast.
   * `ignore_label_value: 2` — isolates WMH Challenge *"other pathology"* voxels inside a separate `ignore_mask`, masking them cleanly out of `DiceFocalLoss` (`lambda_focal: 1.0`) and `DiceMetric` without skewing patch sampling.
2. **To Challenge MICCAI Top-3 Leaderboard (`~0.78–0.81 DSC` / `0.70+ Lesion F1`)**:
   * Retrain using [`notebooks/colab_training.ipynb`](notebooks/colab_training.ipynb) on full WMH Challenge data with **Strada B** config across both **`unet`** and **`segresnet`** (or 5-fold cross-validation) and average predicted probabilities.
   * Optionally extend training input to **2 channels (`T2-FLAIR + registered T1`)** where co-registered T1 is consistently available.

```bash
# Full GPU training (Google Colab / local GPU):
python src/train.py --mode full --data_dir data/real/doi-10.34894-aecrsd/training --epochs 120 --model unet --output_dir checkpoints

# Fast 2-epoch CPU/debug smoke test on synthetic phantom volumes:
python src/generate_dummy_data.py
python src/train.py --data_dir data/synthetic --epochs 2 --mode debug
```

---

## Project Structure

```
migraine-wmh-segmentation/
├── api/
│   ├── main.py                 # FastAPI backend, BackgroundTasks queue, DICOM/NIfTI endpoints
│   ├── report.py               # 3-plane RAS+ Matplotlib figures + ReportLab PDF generator
│   └── schemas.py              # Pydantic v2 response & provenance schemas
├── frontend/
│   ├── index.html              # Dark-mode PACS SPA + NiiVue WebGL2 viewport
│   ├── app.js                  # Drag & drop (NIfTI/DICOM/.zip), polling, live QC, lesion jump, ?job= deep link
│   ├── style.css               # Custom dark theme & WebGL layout
│   └── vendor/                 # Offline assets: NiiVue, compiled Tailwind CSS, Inter / JetBrains Mono fonts
├── src/
│   ├── dicom_utils.py          # Pure-Python DICOM Part 10 parser/writer, auto-FLAIR, LPS+→RAS+
│   ├── download_weights.py     # 1-command checkpoint downloader & SHA-256 verifier
│   ├── inference_engine.py     # Standalone WMHInferenceEngine (TTA, HD-BET fallback, cc3d, biomarkers)
│   ├── dataset.py              # MONAI transforms, percentile clipping, ignore_mask, loaders
│   ├── model.py                # 3D UNet / SegResNet builder
│   ├── train.py                # AMP + DiceFocal + ignore-masked training CLI
│   ├── evaluate.py             # Official MICCAI WMH Challenge evaluation suite
│   ├── generate_dummy_data.py  # Synthetic FLAIR + lesion phantom generator
│   └── utils.py                # Config, logging, seeding, device helpers
├── app/                        # Legacy Streamlit dashboard (powered by WMHInferenceEngine)
├── configs/config.yaml         # Hyperparameters & debug/full profiles
├── docs/scanner_benchmark.png  # Official 110-subject multi-scanner benchmark chart
├── notebooks/
│   ├── colab_training.ipynb    # Self-contained GPU training notebook
│   └── colab_evaluation.ipynb  # Self-contained 110-subject evaluation & ablation notebook
├── tests/                      # Self-contained unit & FastAPI integration CI suite
├── checkpoints/                # Place best_model_segresnet.pth here
├── USER_GUIDE.md               # Non-technical English User Guide for clinicians
├── Dockerfile & docker-compose.yml
└── requirements.txt            # = requirements-api.txt (runtime/Docker) + requirements-dev.txt (Streamlit, tests)
```

---

## Technical Reference (API, Python SDK & Config)

<details>
<summary><strong>REST API Endpoints (<code>api/main.py</code>)</strong></summary>

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Serves the NiiVue WebGL2 SPA (`frontend/index.html`) |
| `GET` | `/api/v1/health` | Returns `{"status": "ok", "device": str, "model_loaded": bool}` |
| `GET` | `/api/v1/demo-scan` | Serves a lightweight synthetic 3D FLAIR phantom (`.nii.gz`) for 1-click evaluation |
| `POST` | `/api/v1/analyze` | Single-exam upload (`.nii`, `.nii.gz`, or single-study DICOM `.zip`) → `job_id` |
| `GET` | `/api/v1/jobs/{job_id}` | Polls job state (`queued` \| `processing` \| `completed` \| `failed`) & biomarker JSON |
| `POST` | `/api/v1/jobs/{job_id}/filter` | Human-in-the-Loop QC: filter approved lesion IDs & regenerate mask + PDF |
| `POST` | `/api/v1/batch` | Multi-subject NIfTI, BIDS/DICOM `.zip`, or multi-slice `.dcm`/`.dicom`/`.ima` batch |
| `GET` | `/api/v1/batch/{batch_id}` | Polls cohort queue progress & per-subject summaries |
| `GET` | `/api/v1/batch/{batch_id}/export.csv` | Downloads BIDS-ready cohort statistical CSV with FAIR provenance |
| `GET` | `/api/v1/jobs/{job_id}/input` | Streams original / DICOM-reconstructed RAS+ NIfTI volume |
| `GET` | `/api/v1/jobs/{job_id}/mask` | Downloads predicted binary mask (`.nii.gz`) |
| `GET` | `/api/v1/jobs/{job_id}/report.pdf` | Downloads multiplanar quantitative PDF report |

</details>

<details>
<summary><strong>Python SDK & JSON Contract (<code>src/inference_engine.py</code>)</strong></summary>

```python
from src.inference_engine import WMHInferenceEngine

engine = WMHInferenceEngine(checkpoint_path="checkpoints/best_model_segresnet.pth", device="auto")
result = engine.predict(
    input_path="data/synthetic/subject_001/flair.nii.gz",
    output_mask_path="outputs/mask.nii.gz",
    prob_threshold=0.45,
    min_lesion_voxels=3,
    tta=True,
)
print(result["summary"])
print(result["lesions"])
```

Returned payload excerpt:
```json
{
  "summary": {
    "lesion_count": 54,
    "total_volume_mm3": 23620.0,
    "total_volume_ml": 23.62,
    "pwmh_ml": 20.89,
    "dwmh_ml": 2.72,
    "left_wmh_ml": 12.96,
    "right_wmh_ml": 10.66,
    "asymmetry_index": 0.097,
    "normalized_wmh_pct": 1.90,
    "burden_level": "High"
  },
  "lesions": [
    {
      "id": 1,
      "voxels": 3884,
      "volume_mm3": 11652.0,
      "centroid_ras_mm": [-10.86, 6.94, 46.07],
      "location": "PWMH",
      "hemisphere": "Left",
      "ventricle_dist_mm": 3.32,
      "approved": true
    }
  ],
  "provenance": {
    "checkpoint_path": "best_model_segresnet.pth",
    "model_architecture": "segresnet",
    "prob_threshold": 0.45,
    "min_lesion_voxels": 3,
    "qc_filtered": false
  }
}
```

</details>

<details>
<summary><strong>Configuration, Legacy Streamlit & CLI Tools</strong></summary>

* **Hyperparameters (`configs/config.yaml`)**: `data` (`wmh_label_value`, `ignore_label_value`, `clip_percentiles`, `target_spacing`), `augmentation`, `model`, `training`, `inference`, `modes` (`debug`/`full`).
* **Legacy CLI inference**:
  ```bash
  python src/inference.py --input data/synthetic/subject_001/flair.nii.gz --checkpoint checkpoints/best_model.pth --output_dir outputs/
  ```
* **Legacy Streamlit inspection dashboard**:
  ```bash
  streamlit run app/app.py
  ```

</details>

---

## Intended Use, Domain Scope & Limitations

* **Intended Use & Domain Scope**: The baseline checkpoint (`best_model_segresnet.pth`) is trained and evaluated on the multi-scanner **MICCAI 2017 WMH Segmentation Challenge** cohort (a mixed vascular and aging population across 5 scanners). NeuroWMH is designed to accelerate standardized quantitative WMH data collection, lesion compartmentalization (`PWMH`/`DWMH`), and semi-automated human-in-the-loop review in **migraine and cerebrovascular research** — for dedicated migraine cohorts dominated by tiny punctate `DWMH`, see the calibration checklist in [`USER_GUIDE.md`](USER_GUIDE.md#4-recommended-research-pilot-protocol).
* **Compressed DICOM pixel syntaxes**: The zero-dependency pure-Python DICOM reader natively parses uncompressed Part 10 Little/Big-Endian exams; JPEG Lossless or RLE exports require installing `pydicom` with pixel decoders (`pylibjpeg` / `gdcm`) or re-exporting uncompressed DICOM / `.nii.gz`.
* **Single-modality model**: Current weights perform T2-FLAIR-only inference (for maximum clinical simplicity without T1 registration).

> ⚠️ **Research & educational prototype only — NOT a certified medical device.**  
> This software has no CE marking or FDA clearance and **must not be used for medical diagnosis, prognosis, or treatment decisions**. Severity labels (`Low`/`Moderate`/`High`) use indicative volumetric cutoffs and do not replace the Fazekas scale or radiological reporting. Always comply with institutional GDPR/HIPAA regulations before processing patient scans.

---

### License & References
* **Built purely for fun by Fabrizio — 100% with [Google Antigravity](https://antigravity.google/) AI Agents** · Licensed under the **[MIT License](LICENSE)**.
* Kruit MC et al., *Migraine as a risk factor for subclinical brain lesions*, JAMA 2004 (CAMERA) · Bashir A et al., *Neurology* 2013 · Kuijf HJ et al., *IEEE TMI* 2019 (WMH Challenge) · Cardoso MJ et al., *MONAI* 2022 · Lin TY et al., *Focal Loss*, ICCV 2017.
