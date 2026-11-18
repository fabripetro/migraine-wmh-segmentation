# 🧠 NeuroWMH — Migraine WMH Segmentation

**End-to-end 3D deep learning platform for automated segmentation of White Matter Hyperintensities (WMH) on T2-FLAIR MRI, quantitative clinical-research biomarkers, 60 FPS WebGL2 visualization, and automated PDF reporting.**

> 🤖 **Personal Project — Built with AI Agents ([Google Antigravity](https://antigravity.google/))**  
> This repository is a **personal portfolio & research project** designed, implemented, debugged, and documented end-to-end using **AI coding agents (Google Antigravity)** across deep learning training, medical image coordinate geometry (DICOM LPS+ ↔ NIfTI RAS+), backend APIs, WebGL visualization, and quantitative validation.

> 📖 **End-User / Clinician Guide:** Looking for a non-technical walkthrough on how to upload hospital DICOM/NIfTI scans, inspect 3D lesions, run QC, and export PDF reports? See **[`USER_GUIDE.md`](USER_GUIDE.md)**.

---

## Highlights at a Glance

| Capability | Details |
|---|---|
| **Direct Hospital DICOM + NIfTI** | Accepts `.nii` / `.nii.gz`, raw **hospital DICOM `.zip` archives**, or **multi-slice `.dcm`/`.dicom`/`.ima` uploads** — auto-detects the T2-FLAIR series via DICOM tags & physics (`TI`, `TR`, `TE`), converts **LPS+ → RAS+**, and strips PHI headers without external `dcm2niix` binaries. |
| **3D Deep Learning Engine** | Residual 3D **UNet** (~4.8M params) / **SegResNet** via **PyTorch + MONAI**, sliding-window inference, sagittal-flip TTA, and hybrid trilinear + nearest native-grid probability inversion. |
| **Neuroimaging Biomarkers** | Physical volume ($\|\det A_{3\times3}\|$), **Periventricular (`PWMH`) vs. Deep (`DWMH`)** compartmentalization, normalized brain load (`%`), hemispheric asymmetry (`L`/`R`/`AI`), and optional **HD-BET** / Otsu skull-stripping. |
| **Interactive PACS Web Studio** | **FastAPI** async worker + **NiiVue WebGL2** 3D/MPR viewer (`Axial`, `Coronal`, `Sagittal`, `3D Volume`) + **Human-in-the-Loop QC** (click to focus on any lesion, uncheck false positives to recompute volumes & PDF live). |
| **Batch & FAIR Exports** | Process multi-patient cohorts or hospital archives in queue, download **`.pdf` clinical reports**, **`.nii.gz` binary masks**, **`.json` provenance**, and BIDS-ready **`.csv` statistical tables**. |

---

## How It Works

```mermaid
flowchart LR
    A["Hospital DICOM (.zip / .dcm)<br/>or NIfTI (.nii / .nii.gz)"] --> B["dicom_utils<br/>(Auto-FLAIR + LPS→RAS+ + Anon)"]
    B --> C["FastAPI Worker<br/>(/analyze or /batch)"]
    C --> D["WMHInferenceEngine<br/>(RAS → 1mm → Sliding Window → Invertd → cc3d)"]
    D --> E["mask.nii.gz + Summary & Lesion JSON"]
    D --> F["Multiplanar ReportLab PDF"]
    E --> G["NiiVue WebGL2 Studio + Live QC Filter"]
    F --> G
```

---

## Quick Start

### 1. Install
Requires **Python 3.11+** (runs on CPU, low-VRAM laptop GPUs such as GTX 1050 4 GB, or Google Colab GPU).

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install --upgrade pip

# Pick PyTorch matching your CUDA version (or standard CPU wheel):
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### 2. Launch the Web App (Recommended)
Ensure trained weights are at `checkpoints/best_model.pth` (or set `WMH_CHECKPOINT_PATH`):

```bash
source .venv/bin/activate
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Open **`http://localhost:8000`** in your browser. *(For clinical usage instructions, see [`USER_GUIDE.md`](USER_GUIDE.md)).*

### 3. Docker Deployment (CPU Production Container)
```bash
docker compose up --build       # mounts ./checkpoints read-only and exposes port 8000
curl http://localhost:8000/api/v1/health
```

---

## Clinical Background

**White Matter Hyperintensities (WMH)** appear as bright foci on T2-FLAIR MRI where cerebrospinal fluid is nulled. Studies (e.g., CAMERA; Kruit et al., *JAMA* 2004; Bashir et al., *Neurology* 2013) link **migraine (especially with aura)** to an elevated burden of **small, punctate, deep/subcortical WMH (`DWMH`)**.

Manual counting is slow and operator-dependent, while the visual Fazekas scale is coarse. Automating 3D volumetry solves an extreme class-imbalance problem (< 0.1% lesion voxels) while preserving tiny punctate clusters.

---

## Benchmark & Validation Results

Evaluated on the **MICCAI 2017 WMH Segmentation Challenge** ([doi:10.34894/AECRSD](https://doi.org/10.34894/AECRSD), multi-centre cohort across seen & unseen MRI scanners):

* **Training Setup (v2.1 baseline checkpoint)**: 3D residual U-Net trained on NVIDIA L4 (Google Colab, 120 epochs, AMP, 96³ patches, 40 train / 20 val split) → **Best Validation Dice: `0.7286`** (epoch 109).
* **Multi-Scanner Test Protocol (`src/evaluate.py`)**: Official challenge evaluation following Kuijf et al. (*IEEE TMI*, 2019), excluding label `2` (*other pathology*), with sagittal-flip TTA (`--tta`), hybrid native-grid probability inversion, intracranial masking, physical-volume dust filtering (`>= 4.5 mm³`), and `threshold=0.42`:

| Scanner / Site | Status | n | DSC ↑ | HD95 (mm) ↓ | AVD (%) ↓ | Lesion Recall (%) ↑ | Lesion F1 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| `Utrecht` (Philips Achieva 3T) | Seen site | 1 | 0.6035 | 18.47 | 33.5 | 32.9 | 0.4658 |
| `Singapore` (Siemens TrioTim 3T) | Seen site | 1 | 0.7553 | 5.94 | 33.8 | 39.1 | 0.5319 |
| `Amsterdam/GE3T` (GE 3T) | Seen site | 1 | 0.7802 | 2.29 | 38.6 | 53.0 | 0.6213 |
| `Amsterdam/GE1T5` (GE Signa 1.5T) | **Unseen scanner** | 1 | 0.7062 | 3.97 | 49.0 | 54.8 | 0.6301 |
| `Amsterdam/Philips_VU .PETMR_01.` | **Unseen scanner** | 1 | 0.8360 | 4.17 | 5.1 | 23.7 | 0.3833 |
| **Mean (Stratified Sample)** | **All 5 scanners** | **5** | **0.7362** | **6.97** | **32.0** | **40.7** | **0.5265** |

*(Compared to raw inference without TTA/intracranial masking/hybrid inversion, HD95 improved from `19.70 mm` to `6.97 mm` and Lesion F1 from `0.4441` to `0.5265`.)*

Reproduce evaluation locally:
```bash
# Stratified fast benchmark (1 scan per scanner):
python src/evaluate.py --data_dir data/real/doi-10.34894-aecrsd/test --max_per_scanner 1 --tta --threshold 0.42

# Full 110-subject multi-scanner evaluation:
python src/evaluate.py --data_dir data/real/doi-10.34894-aecrsd/test --checkpoint checkpoints/best_model.pth --tta --threshold 0.42
```

---

## Training Pipeline (including Colab & Strada B Upgrades)

`configs/config.yaml` and `src/dataset.py` + `src/train.py` include upgraded single-channel FLAIR training safeguards while staying **100% backward-compatible** with existing checkpoints:

* **Non-zero percentile winsorization** (`clip_percentiles: [1.0, 99.5]`): stabilizes z-score normalization against scanner-specific bright scalp fat outliers (applied automatically only when present in checkpoint/config).
* **Dedicated `ignore_mask` for non-WMH pathology** (`ignore_label_value: 2`): WMH Challenge label `2` (stroke/infarcts) is excluded from `DiceFocalLoss` (`lambda_focal: 2.0`) and validation `DiceMetric` without distorting foreground patch sampling.

```bash
# Full training (GPU / Google Colab — see notebooks/colab_training.ipynb):
python src/train.py --mode full --data_dir data/real/doi-10.34894-aecrsd/training --epochs 120 --model unet --output_dir checkpoints

# Fast CPU/4GB VRAM smoke test on synthetic scans:
python src/generate_dummy_data.py
python src/train.py --data_dir data/synthetic --epochs 2 --mode debug
```

---

## Project Structure

```
migraine-wmh-segmentation/
├── api/
│   ├── main.py                 # FastAPI server, async queue, DICOM/NIfTI ingestion & REST endpoints
│   ├── report.py               # 3-plane RAS+ Matplotlib orthogonal figures + ReportLab PDF builder
│   └── schemas.py              # Pydantic v2 biomarker & provenance contracts
├── frontend/
│   ├── index.html              # Dark-mode PACS SPA + NiiVue WebGL2 viewport
│   ├── app.js                  # Multi-format dropzone (NIfTI/DICOM/.zip), live QC filter, lesion jump
│   └── style.css               # Custom workstation layout
├── src/
│   ├── dicom_utils.py          # Pure-Python DICOM Part 10 reader/writer, auto-FLAIR selector, LPS→RAS+
│   ├── inference_engine.py     # Standalone WMHInferenceEngine (RAS, TTA, HD-BET fallback, cc3d, biomarkers)
│   ├── dataset.py              # MONAI transforms, percentile clipping, ignore_mask, DataLoaders
│   ├── model.py                # 3D UNet / SegResNet factory
│   ├── train.py                # AMP + DiceFocal + masked-loss training loop
│   ├── evaluate.py             # Official MICCAI WMH Challenge evaluation suite
│   ├── generate_dummy_data.py  # Synthetic FLAIR + lesion phantom generator
│   └── utils.py                # Config loading, logging, seeding, device selection
├── app/                        # Legacy Streamlit inspection UI (delegates to WMHInferenceEngine)
├── configs/config.yaml         # Model, data, loss & inference hyperparameters
├── notebooks/colab_training.ipynb
├── checkpoints/                # Place best_model.pth here
├── USER_GUIDE.md               # Non-technical User Guide for clinicians & researchers
├── Dockerfile & docker-compose.yml
└── requirements.txt
```

---

## Technical Reference (API, Python SDK & Config)

<details>
<summary><strong>REST API Endpoints (<code>api/main.py</code>)</strong></summary>

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | NiiVue WebGL2 SPA (`frontend/index.html`) |
| `GET` | `/api/v1/health` | `{"status": "ok", "device": str, "model_loaded": bool}` |
| `POST` | `/api/v1/analyze` | Single-exam upload (`.nii`, `.nii.gz`, or single-study DICOM `.zip`) |
| `GET` | `/api/v1/jobs/{job_id}` | Poll job state & quantitative biomarker payload |
| `POST` | `/api/v1/jobs/{job_id}/filter` | Human-in-the-Loop QC: approve lesion IDs & regenerate mask + PDF |
| `POST` | `/api/v1/batch` | Multi-subject NIfTI, BIDS/DICOM `.zip`, or multi-slice `.dcm`/`.dicom`/`.ima` batch |
| `GET` | `/api/v1/batch/{batch_id}` | Poll cohort queue progress |
| `GET` | `/api/v1/batch/{batch_id}/export.csv` | BIDS-ready cohort statistical CSV with provenance |
| `GET` | `/api/v1/jobs/{job_id}/input` | Original / reconstructed RAS+ FLAIR NIfTI stream |
| `GET` | `/api/v1/jobs/{job_id}/mask` | Download predicted binary mask (`.nii.gz`) |
| `GET` | `/api/v1/jobs/{job_id}/report.pdf` | Download 3-plane quantitative PDF report |

</details>

<details>
<summary><strong>Python Engine SDK & JSON Output Contract (<code>src/inference_engine.py</code>)</strong></summary>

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

Example output structure:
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

* **Hyperparameters (`configs/config.yaml`)**: `data` (`wmh_label_value`, `ignore_label_value`, `clip_percentiles`, `target_spacing`), `augmentation`, `model`, `training` (`lambda_dice`, `lambda_focal`), `inference`, `modes` (`debug`/`full`).
* **Legacy CLI inference**:
  ```bash
  python src/inference.py --input data/synthetic/subject_001/flair.nii.gz --checkpoint checkpoints/best_model.pth --output_dir outputs/
  ```
* **Legacy Streamlit dashboard**:
  ```bash
  streamlit run app/app.py
  ```

</details>

---

## Current Limitations & Future Roadmap

* **Compressed DICOM transfer syntaxes**: The built-in pure-Python DICOM parser handles uncompressed Part 10 Little/Big-Endian files natively; JPEG Lossless / RLE hospital exports require installing `pydicom` with pixel decoders (`pylibjpeg` / `gdcm`) or exporting uncompressed DICOM / `.nii.gz`.
* **Single-modality inference**: Current inference operates on T2-FLAIR only without T1 multi-channel fusion.
* **Next steps**: Retrain `best_model.pth` with the Strada B config (`clip_percentiles` + `ignore_label_value: 2` + `lambda_focal: 2.0`), add optional multi-modal T1+FLAIR ensembling, and export ONNX / TensorRT weights.

---

## Medical Disclaimer

> ⚠️ **Research & educational prototype only — NOT a certified medical device.**  
> This software carries no CE marking or FDA clearance and **must not be used for clinical diagnosis, prognosis, or treatment decisions**. Burden thresholds are indicative and do not replace the Fazekas scale or radiological reporting. Always obtain qualified medical review and comply with GDPR/HIPAA regulations before handling patient imaging data.

### References & License
* Kruit MC et al., *JAMA* 2004 (CAMERA study) · Bashir A et al., *Neurology* 2013 · Kuijf HJ et al., *IEEE TMI* 2019 (WMH Challenge) · Cardoso MJ et al., *MONAI* 2022 · Lin TY et al., *Focal Loss*, ICCV 2017.
* Built with **Google Antigravity** · Licensed under **MIT**.
