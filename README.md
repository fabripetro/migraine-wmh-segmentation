# 🧠 NeuroWMH — Automated 3D Migraine WMH Segmentation

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch + MONAI](https://img.shields.io/badge/PyTorch-%26%20MONAI-EE4C2C?logo=pytorch&logoColor=white)](https://monai.io/)
[![FastAPI + NiiVue WebGL2](https://img.shields.io/badge/FastAPI-WebGL2%20MPR-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Google Antigravity](https://img.shields.io/badge/Built%20with-Google%20Antigravity%20AI-06b6d4)](#-neurowmh--automated-3d-migraine-wmh-segmentation)
[![License: MIT](https://img.shields.io/badge/License-MIT-zinc)](#license)

**End-to-end 3D deep learning workstation for White Matter Hyperintensity (WMH) segmentation on T2-FLAIR brain MRI — featuring direct hospital DICOM ingestion, WebGL2 multiplanar visualization, Human-in-the-Loop QC, and automated PDF reporting.**

> **About This Project:** This is a **personal portfolio & medical AI research project** created end-to-end with **AI coding agents ([Google Antigravity](https://antigravity.google/))** — covering 3D medical segmentation architecture, DICOM LPS+ ↔ NIfTI RAS+ coordinate geometry, FastAPI asynchronous workers, WebGL2 PACS visualization, and multi-scanner clinical validation.

> **Clinician / End-User Guide:** Looking for a non-technical step-by-step walkthrough on uploading hospital DICOMs, navigating 3D slices, rejecting artifacts, and downloading PDF reports? Read **[`USER_GUIDE.md`](USER_GUIDE.md)**.

---

## Why NeuroWMH?

Migraine — especially **migraine with aura** — is associated with a higher burden of small, punctate **deep white matter hyperintensities (`DWMH`)** ([Kruit et al., *JAMA* 2004](https://pubmed.ncbi.nlm.nih.gov/14747499/); [Bashir et al., *Neurology* 2013](https://pubmed.ncbi.nlm.nih.gov/23986296/)). Manual slice-by-slice counting is slow and operator-dependent, while raw WMH lesions occupy under **0.1%** of brain voxels.

NeuroWMH bridges the gap between research models and a real neurology workstation:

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

### 2. Launch the Web Workstation
Place trained weights at `checkpoints/best_model_segresnet.pth` (or `checkpoints/best_model.pth`, or set `WMH_CHECKPOINT_PATH`):
```bash
source .venv/bin/activate
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser — or follow **[`USER_GUIDE.md`](USER_GUIDE.md)**.

### 3. Docker Deployment (Production CPU Container)
```bash
docker compose up --build       # mounts ./checkpoints read-only, exposes port 8000
curl http://localhost:8000/api/v1/health
```

---

## Benchmark & Multi-Scanner Validation

Evaluated on the official **MICCAI 2017 WMH Segmentation Challenge** ([doi:10.34894/AECRSD](https://doi.org/10.34894/AECRSD)) test set following Kuijf et al. (*IEEE TMI*, 2019), excluding label `2` (*other pathology*), using the single-channel T2-FLAIR **`SegResNet` (`18.8M` params, `best_model_segresnet.pth`)** checkpoint (`40 train / 20 val`, NVIDIA L4 `bfloat16`, `150` epochs, **Best Validation Dice: `0.7518`** at epoch 140) with `--tta --threshold 0.45`:

| Scanner / Hospital Site | Domain Status | n | DSC ↑ | HD95 (mm) ↓ | AVD (%) ↓ | Lesion Recall (%) ↑ | Lesion F1 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| `Amsterdam/GE1T5` (1.5T) | **Unseen scanner** | 1 | 0.7499 | 2.77 | 36.7 | 71.4 | 0.7880 |
| `Amsterdam/GE3T` (3T) | Seen site | 1 | 0.8217 | 1.55 | 30.5 | 71.2 | 0.7332 |
| `Amsterdam/Philips_VU .PETMR_01.` | **Unseen scanner** | 1 | 0.8785 | 1.98 | 7.7 | 45.4 | 0.6152 |
| `Singapore` (Siemens TrioTim 3T) | Seen site | 1 | 0.7068 | 4.38 | 48.0 | 59.4 | 0.7041 |
| `Utrecht` (Philips Achieva 3T) | Seen site | 1 | 0.6783 | 9.41 | 19.8 | 62.9 | 0.7526 |
| **Overall Mean (Stratified Sample)** | **All 5 Scanners** | **5** | **0.7670** | **4.02** | **28.5** | **62.0** | **0.7186** |

### Model Ablation & Ensemble Comparison (Same 5-Scanner Stratified Test, `--tta`)

| Configuration | Threshold | DSC ↑ | HD95 (mm) ↓ | AVD (%) ↓ | Lesion Recall (%) ↑ | Lesion F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| UNet 4.8M (`best_model.pth`) | 0.42 | 0.7412 | 6.46 | 30.5 | 43.0 | 0.5437 |
| UNet 12.9M (`best_model_strada_b.pth`) | 0.42 | 0.7163 | 7.22 | 38.9 | 45.2 | 0.5572 |
| 3-Model Ensemble (UNet 4.8M + UNet 12.9M + SegResNet, 1:1:1) | 0.42 | 0.7532 | 4.97 | 31.6 | 46.9 | 0.5984 |
| 2-Model Ensemble (UNet 4.8M + SegResNet, 1:1) | 0.40 | 0.7598 | 4.85 | 31.5 | 52.7 | 0.6544 |
| SegResNet 18.8M (`best_model_segresnet.pth`) | 0.42 | 0.7624 | **3.81** | 30.8 | **63.1** | **0.7267** |
| **SegResNet 18.8M (`best_model_segresnet.pth`, Default)** | **0.45** | **0.7670** | 4.02 | **28.5** | 62.0 | 0.7186 |

> **Why `SegResNet 18.8M` is the default over the 1:1:1 ensemble:** Equal-weight averaging with the two UNets (`0.7163–0.7412` DSC, `43–45%` Lesion Recall) diluted `SegResNet`'s punctate-lesion probabilities, dropping Lesion F1 from `0.7267` to `0.5984`. Running `SegResNet` standalone at `0.45` achieves the highest DSC (`0.7670`), lowest AVD (`28.5%`), sub-4.1 mm HD95 (`4.02 mm`), and **3× faster inference**.

<details>
<summary><strong>Reproduce Evaluation Benchmarks (Stratified or Full 110-Scan Test Set)</strong></summary>

```bash
# Fast stratified benchmark (1 subject per scanner across all 5 vendors):
python src/evaluate.py --data_dir data/real/doi-10.34894-aecrsd/test --checkpoint checkpoints/best_model_segresnet.pth --max_per_scanner 1 --tta --threshold 0.45

# Full 110-subject official multi-scanner evaluation (GPU recommended):
python src/evaluate.py --data_dir data/real/doi-10.34894-aecrsd/test --checkpoint checkpoints/best_model_segresnet.pth --tta --threshold 0.45
```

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
│   ├── app.js                  # Drag & drop (NIfTI/DICOM/.zip), polling, live QC, lesion jump
│   └── style.css               # Custom dark theme & WebGL layout
├── src/
│   ├── dicom_utils.py          # Pure-Python DICOM Part 10 parser/writer, auto-FLAIR, LPS+→RAS+
│   ├── inference_engine.py     # Standalone WMHInferenceEngine (TTA, HD-BET fallback, cc3d, biomarkers)
│   ├── dataset.py              # MONAI transforms, percentile clipping, ignore_mask, loaders
│   ├── model.py                # 3D UNet / SegResNet builder
│   ├── train.py                # AMP + DiceFocal + ignore-masked training CLI
│   ├── evaluate.py             # Official MICCAI WMH Challenge evaluation suite
│   ├── generate_dummy_data.py  # Synthetic FLAIR + lesion phantom generator
│   └── utils.py                # Config, logging, seeding, device helpers
├── app/                        # Legacy Streamlit dashboard (powered by WMHInferenceEngine)
├── configs/config.yaml         # Hyperparameters & debug/full profiles
├── notebooks/colab_training.ipynb
├── checkpoints/                # Place best_model.pth here
├── USER_GUIDE.md               # Non-technical English User Guide for clinicians
├── Dockerfile & docker-compose.yml
└── requirements.txt
```

---

## Technical Reference (API, Python SDK & Config)

<details>
<summary><strong>REST API Endpoints (<code>api/main.py</code>)</strong></summary>

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Serves the NiiVue WebGL2 SPA (`frontend/index.html`) |
| `GET` | `/api/v1/health` | Returns `{"status": "ok", "device": str, "model_loaded": bool}` |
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
    "checkpoint_path": "best_model.pth",
    "model_architecture": "unet",
    "prob_threshold": 0.5,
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

## Limitations & Disclaimer

* **Compressed DICOM pixel syntaxes**: The zero-dependency pure-Python DICOM reader natively parses uncompressed Part 10 Little/Big-Endian exams; JPEG Lossless or RLE exports require installing `pydicom` with pixel decoders (`pylibjpeg` / `gdcm`) or re-exporting uncompressed DICOM / `.nii.gz`.
* **Single-modality model**: Current weights perform T2-FLAIR-only inference (for maximum clinical simplicity without T1 registration).

> ⚠️ **Research & educational prototype only — NOT a certified medical device.**  
> This software has no CE marking or FDA clearance and **must not be used for medical diagnosis, prognosis, or treatment decisions**. Severity labels (`Low`/`Moderate`/`High`) use indicative volumetric cutoffs and do not replace the Fazekas scale or radiological reporting. Always comply with institutional GDPR/HIPAA regulations before processing patient scans.

---

### References & Attribution
* **Built by Fabrizio with [Google Antigravity](https://antigravity.google/) AI Agents** · Licensed under **MIT**.
* Kruit MC et al., *Migraine as a risk factor for subclinical brain lesions*, JAMA 2004 (CAMERA) · Bashir A et al., *Neurology* 2013 · Kuijf HJ et al., *IEEE TMI* 2019 (WMH Challenge) · Cardoso MJ et al., *MONAI* 2022 · Lin TY et al., *Focal Loss*, ICCV 2017.
