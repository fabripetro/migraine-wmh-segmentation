# 🧠 Migraine WMH Segmentation

**End-to-end 3D deep learning platform for automatic segmentation of White Matter Hyperintensities (WMH) on T2-FLAIR MRI, quantitative clinical-research biomarkers, 60 FPS WebGL visualization (NiiVue), and automated PDF reporting.**

Built with **PyTorch** + **MONAI**, `nibabel`, `cc3d`, **FastAPI**, **NiiVue (WebGL2)**, **ReportLab / Matplotlib**, and **Docker** (with backward-compatible **Streamlit** support). Runs on CPU, low-VRAM laptop GPUs (GTX 1050, 4 GB), and Google Colab.

---

## Table of contents
1. [Clinical background](#1-clinical-background)
2. [What the system does](#2-what-the-system-does)
3. [Architecture](#3-architecture)
4. [Project structure](#4-project-structure)
5. [Installation](#5-installation)
6. [Training on real data & Colab](#6-training-on-real-data--colab)
7. [Benchmark results & clinical validation](#7-benchmark-results--clinical-validation)
8. [Web application (FastAPI + WebGL NiiVue)](#8-web-application-fastapi--webgl-niivue)
9. [Docker deployment](#9-docker-deployment)
10. [Inference & quantitative biomarkers](#10-inference--quantitative-biomarkers)
11. [Legacy Streamlit dashboard](#11-legacy-streamlit-dashboard)
12. [Configuration](#12-configuration)
13. [Design choices](#13-design-choices)
14. [Limitations & roadmap](#14-limitations--roadmap)
15. [Medical disclaimer](#15-medical-disclaimer)

---

## 1. Clinical background

**White Matter Hyperintensities** are small areas of high signal in the cerebral white matter on T2-weighted and
**FLAIR** (Fluid-Attenuated Inversion Recovery) MRI. FLAIR nulls the signal of the cerebrospinal fluid, so
periventricular and deep lesions stand out as bright spots against the grey-ish white matter.

**Why migraine?**
- Population and case-control studies (e.g. the CAMERA study, meta-analyses by Kruit et al. and Bashir et al.)
  report that people with migraine, **especially migraine with aura**, have a higher prevalence and burden of
  deep WMH than controls.
- Migraine-related WMH are typically **small, punctate, multiple and located in the deep/subcortical white matter**,
  often in the frontal lobes. This makes manual counting and volumetry slow, operator-dependent and poorly reproducible.
- The visual **Fazekas scale** is coarse; **quantitative biomarkers** (lesion count, total lesion load in mm³,
  lesion size distribution) are better suited to longitudinal follow-up and research.

**Technical challenge:** lesions occupy a tiny fraction of the brain (often < 0.1 % of the voxels), creating an
extreme class imbalance; many lesions are only a few voxels in size, so false positives from noise must be filtered
without deleting true micro-lesions.

## 2. What the system does

| Step | Description |
|------|-------------|
| **Input** | 3D T2-FLAIR volume in NIfTI (`.nii` / `.nii.gz`) |
| **Preprocessing** | Reorientation to **RAS**, resampling to **1 × 1 × 1 mm**, z-score normalisation on brain voxels |
| **Segmentation** | 3D **residual UNet** (or **SegResNet**) with patch-based **sliding-window inference** |
| **Post-processing** | Inverse resampling to the native grid, **3D connected components (cc3d, 26-connectivity)**, removal of small clusters (default < 3 voxels) |
| **Output** | Binary mask `.nii.gz` preserving the **original affine** + JSON biomarkers + multiplanar PDF report |
| **Visualization** | Hardware-accelerated **NiiVue WebGL2** multiplanar viewer (Axial, Coronal, Sagittal, 3D) with real-time overlay opacity & lesion jump |

## 3. Architecture

```mermaid
flowchart LR
    A["FLAIR .nii / .nii.gz"] --> B["FastAPI POST /api/v1/analyze"]
    B --> C["BackgroundTasks Worker (/tmp/wmh_jobs)"]
    C --> D["WMHInferenceEngine (RAS -> 1mm -> Sliding Window -> Invertd -> cc3d)"]
    D --> E["mask.nii.gz + Summary & Lesion JSON"]
    D --> F["Matplotlib + ReportLab PDF Generator (Axial/Coronal/Sagittal + Tables)"]
    E --> G["WebGL Frontend (NiiVue + Tailwind + Lesion Inventory)"]
    F --> G
```

**Network (default):** MONAI `UNet`, 5 levels (16-32-64-128-256 channels), stride-2 down-sampling, 2 residual units
per block, instance normalisation, dropout 0.1, ~4.8 M parameters, 2 output channels (background / WMH).

**Loss:** `DiceFocalLoss(to_onehot_y=True, softmax=True)`. The Dice term optimises overlap directly and is insensitive
to the background size; the Focal term down-weights easy background voxels and focuses on hard, small lesions.

**Voxel volume:** computed from the affine as |det(A₃ₓ₃)| — robust to anisotropic, oblique or flipped acquisitions
(not just the product of header `pixdim`).

## 4. Project structure

```
migraine-wmh-segmentation/
├── api/
│   ├── __init__.py
│   ├── main.py                 # FastAPI app, BackgroundTasks job queue, static SPA & REST endpoints
│   ├── report.py               # 3-plane RAS+ Matplotlib orthogonal figures + ReportLab PDF builder
│   └── schemas.py              # Pydantic v2 response & biomarker schemas
├── frontend/
│   ├── index.html              # Dark-mode Tailwind SPA + NiiVue WebGL2 viewport
│   ├── app.js                  # Drag & drop upload, polling, NiiVue volume rendering, lesion jump
│   └── style.css               # Custom dark theme & WebGL canvas layout
├── app/
│   ├── __init__.py
│   ├── app.py                  # Streamlit dashboard refactored to use WMHInferenceEngine
│   └── dashboard.py            # Backward-compatible Streamlit entrypoint delegating to app/app.py
├── configs/
│   └── config.yaml             # Hyper-parameters + debug/full execution profiles
├── notebooks/
│   └── colab_training.ipynb    # Colab: clone, mount Drive, train on WMH Challenge, save weights
├── src/
│   ├── __init__.py
│   ├── utils.py                # Config loading, seeding, device, logging
│   ├── generate_dummy_data.py  # Synthetic FLAIR + lesion masks with realistic affine
│   ├── dataset.py              # MONAI transforms, subject discovery, data loaders
│   ├── model.py                # UNet / SegResNet factory
│   ├── train.py                # Training CLI (AMP, DiceFocal, sliding-window validation)
│   ├── evaluate.py             # Official MICCAI WMH Challenge multi-scanner evaluation suite
│   ├── inference_engine.py     # Standalone WMHInferenceEngine (framework-independent core)
│   └── inference.py            # Legacy CLI inference module
├── checkpoints/                # best_model.pth (keep weights here)
├── Dockerfile                  # Lightweight CPU PyTorch + FastAPI container image
├── docker-compose.yml          # Port 8000 service mounting ./checkpoints
├── .dockerignore
├── requirements.txt
└── README.md
```

## 5. Installation

Requirements: Python **3.11+**, optionally an NVIDIA GPU with CUDA.

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install --upgrade pip

# PyTorch: pick the wheel matching your GPU (or CPU wheel):
# Pascal GPUs such as the GTX 1050 (sm_61) are supported by CUDA 12.6 wheels:
pip install torch --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt
```

## 6. Training on real data & Colab

The benchmark dataset used is the **MICCAI 2017 WMH Segmentation Challenge** ([doi:10.34894/AECRSD](https://doi.org/10.34894/AECRSD), 60 multi-centre subjects from 3 hospital sites and distinct MRI scanners, with manual expert annotations).

### Data layout
```
data/real/doi-10.34894-aecrsd/training/
├── Utrecht/ (Philips Achieva 3T)
│   └── 49/ ── pre/FLAIR.nii.gz, wmh.nii.gz
├── Singapore/ (Siemens TrioTim 3T)
│   └── 62/ ── pre/FLAIR.nii.gz, wmh.nii.gz
└── Amsterdam/ (GE Signa HDxt 1.5T / GE3T 3T)
    └── GE3T/100/ ── pre/FLAIR.nii.gz, wmh.nii.gz
```
> Label value mapping: in the WMH Challenge, `1` corresponds to White Matter Hyperintensities, while `2` represents other pathologies (e.g., stroke/infarcts). The dataset pipeline automatically filters labels (`BinarizeLabel`), keeping strictly `label == 1` and excluding `2`.

### Training on Google Colab (`--mode full`)
Use [`notebooks/colab_training.ipynb`](notebooks/colab_training.ipynb) or run:
```bash
python src/train.py --mode full \
    --data_dir data/real/doi-10.34894-aecrsd/training \
    --epochs 120 \
    --model unet \
    --output_dir checkpoints
```

---

## 7. Benchmark results & clinical validation

The 3D residual U-Net architecture was trained on the real multi-centre dataset on Google Colab (NVIDIA L4 GPU, 120 epochs, mixed precision AMP):

- **Dataset split**: 60 multi-site subjects (40 train / 20 validation, subject-level split).
- **Patch size & batch**: $96 \times 96 \times 96$ voxels, patch-balanced sampling (2 lesion : 1 background).
- **Optimization**: AdamW ($\text{lr} = 10^{-3}$, cosine annealing decay), `DiceFocalLoss(squared_pred=True, include_background=False)`.
- **Best Validation Dice**: **0.7286** (reached at epoch 109).

### Multi-Scanner Test Evaluation (`src/evaluate.py`)

Evaluated on the official **MICCAI 2017 WMH Segmentation Challenge** test cohort following Kuijf et al. (*IEEE TMI*, 2019), masking out ground-truth label `2` ("other pathology"), using sagittal-flip TTA (`--tta`), hybrid trilinear + nearest native-grid inversion, intracranial brain masking, physical-volume-aware dust filtering (`>= 4.5 mm^3` on thick-slice grids), and `threshold=0.42`. Stratified sample (`n = 1` per scanner across all 5 test scanners, including 2 **unseen** scanners not present in training):

| Scanner / Site | Status | n | DSC | HD95 (mm) | AVD (%) | Lesion Recall (%) | Lesion F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `Utrecht` (Philips Achieva 3T) | Seen site | 1 | 0.6035 | 18.47 | 33.5 | 32.9 | 0.4658 |
| `Singapore` (Siemens TrioTim 3T) | Seen site | 1 | 0.7553 | 5.94 | 33.8 | 39.1 | 0.5319 |
| `Amsterdam/GE3T` (GE 3T) | Seen site | 1 | 0.7802 | 2.29 | 38.6 | 53.0 | 0.6213 |
| `Amsterdam/GE1T5` (GE Signa 1.5T) | **Unseen scanner** | 1 | 0.7062 | 3.97 | 49.0 | 54.8 | 0.6301 |
| `Amsterdam/Philips_VU .PETMR_01.` | **Unseen scanner** | 1 | 0.8360 | 4.17 | 5.1 | 23.7 | 0.3833 |
| **Overall Mean (Stratified Sample)** | **All 5 scanners** | **5** | **0.7362** | **6.97** | **32.0** | **40.7** | **0.5265** |

*(Compared to the raw baseline without TTA, intracranial masking, and hybrid inversion: `HD95` dropped from `19.70 mm` to `6.97 mm`, `Lesion Recall` rose from `30.8%` to `40.7%`, and `Lesion F1` rose from `0.4441` to `0.5265`.)*

Reproduce on the full 110-subject test set (recommended on GPU) or stratified subset:
```bash
# Full 110-subject multi-scanner evaluation:
python src/evaluate.py --data_dir data/real/doi-10.34894-aecrsd/test --checkpoint checkpoints/best_model.pth --tta --threshold 0.42

# Fast stratified benchmark (1 subject per scanner):
python src/evaluate.py --data_dir data/real/doi-10.34894-aecrsd/test --max_per_scanner 1 --tta --threshold 0.42
```

---

## 8. Web application (FastAPI + WebGL NiiVue)

Ensure your trained weights are placed at `checkpoints/best_model.pth` (or set `WMH_CHECKPOINT_PATH`).

### Start locally

```bash
source .venv/bin/activate
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Then open **http://localhost:8000** in your browser.

### REST API Endpoints (`api/main.py`)

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Serves the NiiVue WebGL SPA (`frontend/index.html`) |
| `GET` | `/static/*` | Serves static assets from `frontend/` |
| `GET` | `/api/v1/health` | Returns `{"status": "ok", "device": str, "model_loaded": bool}` |
| `POST` | `/api/v1/analyze` | Accepts multipart `file` (`.nii`/`.nii.gz`), `prob_threshold`, `min_lesion_voxels`, `skull_strip` -> `{"job_id": str, "status": "queued"}` |
| `GET` | `/api/v1/jobs/{job_id}` | Polls job state (`queued` \| `processing` \| `completed` \| `failed`) and returns biomarker `result` |
| `POST` | `/api/v1/jobs/{job_id}/filter` | Human-in-the-Loop QC: filters approved lesion IDs and regenerates mask, summary biomarkers, and PDF report |
| `POST` | `/api/v1/batch` | Submits multiple NIfTI scans or a BIDS `.zip` archive for sequential cohort batch analysis |
| `GET` | `/api/v1/batch/{batch_id}` | Polls cohort batch progress and per-subject biomarker summaries |
| `GET` | `/api/v1/batch/{batch_id}/export.csv` | Downloads a BIDS-ready cohort statistical CSV with FAIR provenance columns |
| `GET` | `/api/v1/jobs/{job_id}/input` | Streams original uploaded NIfTI volume |
| `GET` | `/api/v1/jobs/{job_id}/mask` | Downloads predicted binary WMH mask (`.nii.gz`) |
| `GET` | `/api/v1/jobs/{job_id}/report.pdf` | Downloads quantitative PDF report with Axial, Coronal & Sagittal overlays |

---

## 9. Docker deployment

Build and run the lightweight CPU production container via Docker Compose (mounts `./checkpoints` read-only and exposes port `8000`):

```bash
docker compose up --build
```

Or run in detached mode:

```bash
docker compose up -d --build
```

Verify health:

```bash
curl http://localhost:8000/api/v1/health
```

Open **http://localhost:8000** to access NeuroWMH Studio.

---

## 10. Inference & quantitative biomarkers

### Python Engine API (`src/inference_engine.py`)

```python
from src.inference_engine import WMHInferenceEngine

engine = WMHInferenceEngine(checkpoint_path="checkpoints/best_model.pth", device="auto")
result = engine.predict(
    input_path="data/synthetic/subject_001/flair.nii.gz",
    output_mask_path="outputs/mask.nii.gz",
    prob_threshold=0.5,
    min_lesion_voxels=3,
)
print(result["summary"])
print(result["lesions"])
```

Returned contract structure:
```json
{
  "summary": {
    "lesion_count": 37,
    "total_volume_mm3": 22689.015,
    "total_volume_ml": 22.689,
    "mean_volume_mm3": 613.217,
    "largest_lesion_mm3": 11652.008,
    "burden_level": "High",
    "inference_time_sec": 17.8,
    "voxel_spacing_mm": [1.0, 1.0, 3.0],
    "brain_volume_ml": 1183.8,
    "normalized_wmh_pct": 1.9166,
    "pwmh_ml": 20.022,
    "dwmh_ml": 2.667,
    "left_wmh_ml": 12.774,
    "right_wmh_ml": 9.915,
    "asymmetry_index": 0.126,
    "skull_strip": false,
    "skull_strip_method": "morphological"
  },
  "lesions": [
    {
      "id": 1,
      "voxels": 3884,
      "volume_mm3": 11652.008,
      "centroid_mm": [-10.86, 6.94, 46.07],
      "centroid_ras_mm": [-10.86, 6.94, 46.07],
      "centroid_vox": [147.0, 124.0, 30.0],
      "location": "PWMH",
      "hemisphere": "Left",
      "ventricle_dist_mm": 3.32,
      "left_volume_mm3": 11652.008,
      "right_volume_mm3": 0.0,
      "approved": true
    }
  ],
  "provenance": {
    "checkpoint_path": "best_model.pth",
    "checkpoint_sha256": "...",
    "model_architecture": "unet",
    "prob_threshold": 0.5,
    "min_lesion_voxels": 3,
    "voxel_spacing_mm": [1.0, 1.0, 3.0],
    "skull_strip": false,
    "skull_strip_method": "morphological",
    "qc_filtered": false,
    "approved_lesion_ids": [1],
    "timestamp_utc": "2026-11-17T20:00:00Z"
  }
}
```

### Legacy CLI inference

```bash
python src/generate_dummy_data.py
python src/inference.py --input data/synthetic/subject_001/flair.nii.gz --checkpoint checkpoints/best_model.pth --output_dir outputs/
```

---

## 11. Legacy Streamlit dashboard

The Streamlit inspection dashboard remains available and is powered by `WMHInferenceEngine`:

```bash
streamlit run app/app.py
# or backward-compatible entrypoint:
streamlit run app/dashboard.py
```

---

## 12. Configuration

All model and inference settings live in [`configs/config.yaml`](configs/config.yaml):

| Section | Main keys |
|---------|-----------|
| `data` | `data_dir`, `image_glob`, `label_name`, `wmh_label_value`, `val_fraction`, `target_spacing` [1,1,1], `cache_rate` |
| `augmentation` | `pos_neg_ratio` [2,1], flip / rotation / intensity probabilities |
| `model` | `name` (`unet`/`segresnet`), channels, strides, residual units, norm, dropout |
| `training` | `learning_rate`, `weight_decay`, `epochs`, `amp`, Dice/Focal weights, `output_dir` |
| `inference` | `sw_overlap`, `sw_mode`, `min_lesion_voxels` (3), `connectivity` (26), load thresholds |
| `modes` | `debug` / `full` profiles: `patch_size`, `batch_size`, `num_samples`, `sw_batch_size`, `epochs` |

## 13. Design choices

- **Decoupled `WMHInferenceEngine`** keeps PyTorch/MONAI/cc3d execution completely independent of Streamlit or FastAPI.
- **Native-grid hybrid probability inversion** blends trilinear and nearest-neighbour `Invertd` outputs back onto the native voxel grid before thresholding, preserving smooth boundaries on confluent lesions as well as peak probabilities on single-slice punctate lesions on thick-slice (3 mm) clinical scans.
- **Physical-volume-aware `cc3d.dust` + 26-connectivity** removes isolated noise clusters while adapting to thick-slice grids and computing physical volumes via $|\det(A_{3\times3})|$.
- **Self-contained checkpoints** store the training config so inference always reproduces the exact preprocessing.

## 14. Limitations & roadmap

- **Implemented**: HD-BET skull-stripping (with p85-clipped Otsu + cranial-vault morphological fallback), periventricular vs. deep white matter compartmentalization (`PWMH <= 10 mm` vs. `DWMH > 10 mm`), brain-normalized WMH burden (`normalized_wmh_pct`), hemispheric laterality / asymmetry index, sagittal-flip TTA, Human-in-the-Loop QC lesion filtering (`POST /api/v1/jobs/{job_id}/filter`), BIDS cohort `.zip` batch processing with CSV export, and official multi-scanner evaluation (`src/evaluate.py`).
- **Current limitations**: Single-modality (`FLAIR`) inference using NIfTI (`.nii`/`.nii.gz`) inputs; in the WMH Challenge training pipeline, label `2` ("other pathology") is currently mapped to background rather than masked out of the loss, and intensity normalization does not clip scalp fat outliers prior to z-scoring.
- **Roadmap**: Automatic DICOM-to-NIfTI `.zip` ingestion for hospital PACS CDs, training pipeline upgrade (percentile clipping + label-2 loss masking + Tversky loss), and ONNX / TensorRT export.

## 15. Medical disclaimer

> ⚠️ **This software is a research and educational prototype. It is NOT a certified medical device** (it has no
> CE marking / FDA clearance) and **must not be used for diagnosis, treatment or any clinical decision-making.**
> The "burden level" uses arbitrary, non-validated thresholds and does not replace the Fazekas scale or a
> radiological report. All outputs must be reviewed by qualified healthcare professionals. Never upload identifiable
> patient data to third-party services without proper consent and data-protection safeguards (GDPR/HIPAA).

---

### References
- Kruit MC et al. *Migraine as a risk factor for subclinical brain lesions.* JAMA, 2004 (CAMERA study).
- Bashir A et al. *Migraine and structural changes in the brain: a systematic review and meta-analysis.* Neurology, 2013.
- Kuijf HJ et al. *Standardized assessment of automatic segmentation of white matter hyperintensities: results of the WMH Segmentation Challenge.* IEEE TMI, 2019.
- Cardoso MJ et al. *MONAI: An open-source framework for deep learning in healthcare.* arXiv:2211.02701, 2022.
- Lin TY et al. *Focal Loss for Dense Object Detection.* ICCV, 2017.

### License
MIT
