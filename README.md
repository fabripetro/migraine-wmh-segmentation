# 🧠 Migraine WMH Segmentation

**End-to-end 3D deep learning pipeline for automatic segmentation of White Matter Hyperintensities (WMH) on T2-FLAIR MRI and extraction of quantitative clinical biomarkers.**

Built with **PyTorch** + **MONAI**, `nibabel`, `cc3d` and **Streamlit**. It runs on a low-VRAM laptop GPU (GTX 1050, 4 GB) and on Google Colab.

---

## Table of contents
1. [Clinical background](#1-clinical-background)
2. [What the system does](#2-what-the-system-does)
3. [Architecture](#3-architecture)
4. [Project structure](#4-project-structure)
5. [Installation](#5-installation)
6. [Quick start (synthetic data)](#6-quick-start-synthetic-data)
7. [Training on real data](#7-training-on-real-data)
8. [Inference & biomarkers](#8-inference--biomarkers)
9. [Dashboard](#9-dashboard)
10. [Configuration](#10-configuration)
11. [Design choices](#11-design-choices)
12. [Limitations & roadmap](#12-limitations--roadmap)
13. [Medical disclaimer](#13-medical-disclaimer)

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
| **Post-processing** | Inverse resampling to the native grid, **3D connected components (cc3d, 26-connectivity)**, removal of clusters < 3 voxels |
| **Output** | Binary mask `.nii.gz` with the **original affine** + JSON biomarker report |
| **Biomarkers** | Number of lesions · Total lesion load (mm³ / mL) · Mean / max / min lesion volume · Per-lesion volume and centroid · Indicative load category |

## 3. Architecture

```mermaid
flowchart LR
    A["FLAIR .nii.gz"] --> B["LoadImaged + EnsureChannelFirstd"]
    B --> C["Orientationd RAS"]
    C --> D["Spacingd 1x1x1 mm"]
    D --> E["NormalizeIntensityd (nonzero, channel-wise)"]
    E -->|training| F["RandCropByPosNegLabeld 2:1 + flips / rotations / intensity aug"]
    F --> G["3D UNet / SegResNet"]
    G --> H["DiceFocalLoss + AMP + GradScaler"]
    E -->|inference| I["sliding_window_inference (Gaussian)"]
    I --> J["Invertd: back to native grid"]
    J --> K["cc3d: drop clusters under 3 voxels"]
    K --> L["Biomarkers JSON + mask with original affine"]
    L --> M["Streamlit dashboard"]
```

**Network (default):** MONAI `UNet`, 5 levels (16-32-64-128-256 channels), stride-2 down-sampling, 2 residual units
per block, instance normalisation, dropout 0.1, ~4.8 M parameters, 2 output channels (background / WMH).

**Loss:** `DiceFocalLoss(to_onehot_y=True, softmax=True)`. The Dice term optimises overlap directly and is insensitive
to the background size; the Focal term down-weights easy background voxels and focuses on hard, small lesions.

**Voxel volume:** computed from the affine as \|det(A₃ₓ₃)\| — robust to anisotropic, oblique or flipped acquisitions
(not just the product of header `pixdim`).

## 4. Project structure

```
migraine-wmh-segmentation/
├── app/
│   └── dashboard.py            # Streamlit web app (upload, analysis, MPR viewer, downloads)
├── configs/
│   └── config.yaml             # all hyper-parameters + debug/full execution profiles
├── notebooks/
│   └── colab_training.ipynb    # Colab: clone, mount Drive, train on WMH Challenge, save weights
├── src/
│   ├── __init__.py
│   ├── utils.py                # config loading, seeding, device, logging
│   ├── generate_dummy_data.py  # synthetic FLAIR + lesion masks with realistic affine
│   ├── dataset.py              # MONAI transforms, subject discovery, data loaders
│   ├── model.py                # UNet / SegResNet factory
│   ├── train.py                # training CLI (AMP, DiceFocal, sliding-window validation)
│   └── inference.py            # inference CLI/module + cc3d biomarkers
├── data/                       # (git-ignored) datasets
├── checkpoints/                # (git-ignored) best_model.pth, last_model.pth, logs
├── requirements.txt
└── README.md
```

## 5. Installation

Requirements: Python **3.11+**, optionally an NVIDIA GPU with CUDA.

```bash
git clone https://github.com/<your-username>/migraine-wmh-segmentation.git
cd migraine-wmh-segmentation
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install --upgrade pip

# PyTorch: pick the wheel matching your GPU (see https://pytorch.org/get-started/locally/)
# Pascal GPUs such as the GTX 1050 (sm_61) are supported by the CUDA 12.6 wheels:
pip install torch --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt
```

## 6. Quick start (synthetic data)

```bash
# 1) 6 synthetic subjects in data/synthetic/subject_XXX/{flair,label}.nii.gz
python src/generate_dummy_data.py

# 2) 2-epoch smoke test (64^3 patches, AMP on GPU)
python src/train.py --data_dir data/synthetic --epochs 2 --mode debug

# 3) Real local training run (50 epochs in debug mode)
python src/train.py --data_dir data/synthetic --mode debug

# 4) Inference + biomarkers
python src/inference.py --input data/synthetic/subject_001/flair.nii.gz --checkpoint checkpoints/best_model.pth

# 5) Dashboard
streamlit run app/dashboard.py
```

The synthetic volumes use an anisotropic (1.2 × 1.0 × 1.2 mm), left-right flipped (LAS) affine on purpose, so that
orientation handling, resampling and affine-based volumetry are really tested. A `ground_truth_summary.json` lists the
true number and volume of the lesions of each subject.

### Execution profiles

| Mode | Target | Patch | Batch × patches | sw batch | Epochs |
|------|--------|-------|-----------------|----------|--------|
| `debug` | GTX 1050 4 GB (AMP) | 64³ | 1 × 2 | 1 | 50 |
| `full` | Colab T4 / L4 / A100 | 96³ | 2 × 4 | 4 | 300 |

Any value can be overridden from the command line (`--epochs`, `--batch_size`, `--lr`, `--model segresnet`,
`--cache_rate`, `--no_amp`, `--device cpu`, `--resume checkpoints/last_model.pth`, ...).

## 7. Training on real data

The recommended public dataset is the **MICCAI 2017 WMH Segmentation Challenge** (https://wmh.isi.uu.nl/,
60 training subjects from 3 scanners, manual expert annotations). Keep the original layout:

```
data/WMH/Utrecht/0/pre/FLAIR.nii.gz
data/WMH/Utrecht/0/wmh.nii.gz        # 0 = background, 1 = WMH, 2 = other pathology
```

```bash
python src/train.py --mode full --data_dir data/WMH \
    --image_glob "**/pre/FLAIR.nii.gz" --label_name wmh.nii.gz
```

Label `2` ("other pathology") is mapped to background (`data.wmh_label_value: 1`). On Colab, open
[`notebooks/colab_training.ipynb`](notebooks/colab_training.ipynb): it mounts Google Drive, copies the data to the
local SSD, trains in `full` mode and saves the checkpoints to Drive.

**Training outputs** (`checkpoints/` by default):
- `best_model.pth` — best validation Dice (weights + optimiser + full config used for training)
- `last_model.pth` — last epoch, used with `--resume`
- `training_log.csv` — loss, Dice, learning rate, epoch time, peak VRAM per epoch
- `metrics.json`, `train.log`, `split.json` (train/validation subjects)

## 8. Inference & biomarkers

```bash
python src/inference.py -i path/to/FLAIR.nii.gz -c checkpoints/best_model.pth -o outputs/ \
    [--min_voxels 3] [--threshold 0.5] [--save_prob] [--mode debug]
```

As a Python module:

```python
from src.inference import WMHSegmenter

seg = WMHSegmenter("checkpoints/best_model.pth")
res = seg.predict("data/synthetic/subject_001/flair.nii.gz", output_dir="outputs")
print(res["biomarkers"]["n_lesions"], res["biomarkers"]["total_lesion_volume_mm3"])
```

Example of the JSON report:

```json
{
  "n_lesions": 11,
  "total_lesion_volume_mm3": 2874.24,
  "total_lesion_volume_ml": 2.8742,
  "mean_lesion_volume_mm3": 261.295,
  "max_lesion_volume_mm3": 669.6,
  "min_lesion_volume_mm3": 38.88,
  "lesion_load_category": "Moderate",
  "voxel_volume_mm3": 1.44,
  "removed_small_clusters": 2,
  "lesions": [{"id": 1, "voxels": 465, "volume_mm3": 669.6, "centroid_voxel": [..], "centroid_mm": [..]}, "..."]
}
```

The mask is saved on the **native voxel grid** of the input scan with the **original affine, qform and sform**, so it
overlays perfectly in any viewer (ITK-SNAP, 3D Slicer, FSLeyes, MRIcroGL).

## 9. Dashboard

```bash
streamlit run app/dashboard.py
```

- Upload a `.nii.gz` or pick a scan from `data/`
- Tune minimum lesion size, probability threshold and overlay opacity
- Clinical metric cards: lesion count, lesion load (mm³ / mL), mean and largest lesion, indicative load category
- **Multiplanar viewer** (axial / coronal / sagittal sliders) with the predicted mask in transparency
  (and the ground truth when available, with the Dice score)
- Lesion inventory table, volume histogram, download of the mask and JSON report

## 10. Configuration

All settings live in [`configs/config.yaml`](configs/config.yaml):

| Section | Main keys |
|---------|-----------|
| `data` | `data_dir`, `image_glob`, `label_name`, `wmh_label_value`, `val_fraction`, `target_spacing` [1,1,1], `cache_rate` |
| `augmentation` | `pos_neg_ratio` [2,1], flip / rotation / intensity probabilities |
| `model` | `name` (`unet`/`segresnet`), channels, strides, residual units, norm, dropout |
| `training` | `learning_rate`, `weight_decay`, `epochs`, `amp`, Dice/Focal weights, `output_dir` |
| `inference` | `sw_overlap`, `sw_mode`, `min_lesion_voxels` (3), `connectivity` (26), load thresholds |
| `modes` | `debug` / `full` profiles: `patch_size`, `batch_size`, `num_samples`, `sw_batch_size`, `epochs` |

## 11. Design choices

- **Patch-based 3D training** keeps the full spatial context of lesions while fitting in 4 GB VRAM
  (64³ patches + fp16 autocast + `GradScaler`).
- **`RandCropByPosNegLabeld` (2:1)** oversamples lesion-centred patches to counter the class imbalance.
- **Sliding-window inference with Gaussian blending** removes patch-border artefacts.
- **Probabilities are inverted, not labels**: the softmax map is resampled back to the native grid (bilinear) and
  then thresholded, which preserves small lesions better than nearest-neighbour resampling of a binary mask.
- **`cc3d.dust`** removes isolated clusters below the minimum size (default 3 voxels) before counting lesions with
  26-connectivity.
- **Self-contained checkpoints** store the training config, so inference always reproduces the exact preprocessing.

## 12. Limitations & roadmap

- Synthetic data only validate the *software pipeline*; meaningful performance requires real annotated data.
- No skull stripping / bias field correction is performed inside the pipeline (the WMH Challenge `pre/` data are
  already bias-corrected); HD-BET or SynthStrip can be added as a preprocessing step.
- Single-modality (FLAIR). Adding T1 as a second channel usually improves specificity.
- Roadmap: lesion-wise F1 / AVD / H95 metrics (WMH Challenge protocol), periventricular vs deep classification,
  test-time augmentation, ONNX export, Docker image.

## 13. Medical disclaimer

> ⚠️ **This software is a research and educational prototype. It is NOT a certified medical device** (it has no
> CE marking / FDA clearance) and **must not be used for diagnosis, treatment or any clinical decision-making.**
> The "lesion load category" uses arbitrary, non-validated thresholds and does not replace the Fazekas scale or a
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
