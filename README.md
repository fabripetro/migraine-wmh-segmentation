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
6. [Training on real data & Colab](#6-training-on-real-data--colab)
7. [Benchmark results & clinical validation](#7-benchmark-results--clinical-validation)
8. [Quick start & dummy data testing](#8-quick-start--dummy-data-testing)
9. [Inference & quantitative biomarkers](#9-inference--quantitative-biomarkers)
10. [Interactive dashboard](#10-interactive-dashboard)
11. [Configuration](#11-configuration)
12. [Design choices](#12-design-choices)
13. [Limitations & roadmap](#13-limitations--roadmap)
14. [Medical disclaimer](#14-medical-disclaimer)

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

## 6. Training on real data & Colab

The benchmark dataset used is the **MICCAI 2017 WMH Segmentation Challenge** ([doi:10.34894/AECRSD](https://doi.org/10.34894/AECRSD), 60 multi-centre subjects from 3 hospital sites and distinct MRI scanners, with manual expert annotations).

### Data layout
The pipeline automatically and recursively scans directories regardless of depth:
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
Use the provided notebook [`notebooks/colab_training.ipynb`](notebooks/colab_training.ipynb) to train on an NVIDIA GPU (e.g., L4, A100 or T4):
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

### Multi-centre training benchmarks
- **Dataset split**: 60 multi-site subjects (40 train / 20 validation, subject-level split).
- **Patch size & batch**: $96 \times 96 \times 96$ voxels, patch-balanced sampling (2 lesion : 1 background).
- **Optimization**: AdamW ($\text{lr} = 10^{-3}$, cosine annealing decay), `DiceFocalLoss(squared_pred=True, include_background=False)`.
- **Validation metric**:
  - **Best Validation Dice**: **0.7286** (reached at epoch 109).

### Cross-scanner inference on unseen subjects
When evaluating `checkpoints/best_model.pth` across unseen acquisitions from different vendor platforms (e.g., GE 1.5T and Siemens 3T):
- **Generalization Dice**: **~0.71 – 0.79** on out-of-sample scanner acquisitions.
- **Micro-lesion detection**: Connected-component analysis (`cc3d`, 26-connectivity) with $\ge 3$ voxel cluster thresholding successfully eliminates spurious single-voxel background noise while maintaining sensitivity for small subcortical punctate lesions typical of migraine pathophysiology.
- **Inference speed**: ~7–9 seconds per 3D volume using sliding-window inference with Gaussian patch blending.

---

## 8. Quick start & dummy data testing

To test the entire pipeline locally without downloading external datasets, you can generate 6 synthetic brain volumes with realistic anisotropic LAS affine headers:

```bash
# 1) Generate synthetic subjects in data/synthetic/
python src/generate_dummy_data.py

# 2) Smoke test on local GPU or CPU (64³ patches, debug mode)
python src/train.py --data_dir data/synthetic --epochs 2 --mode debug

# 3) Run quantitative inference
python src/inference.py --input data/synthetic/subject_001/flair.nii.gz --checkpoint checkpoints/best_model.pth

# 4) Launch the web dashboard
streamlit run app/dashboard.py
```

### Execution profiles

| Mode | Target Hardware | Patch Size | Batch × Patches | Sliding Window Batch | Default Epochs |
|------|-----------------|------------|-----------------|----------------------|----------------|
| `debug` | Local GPU (GTX 1050 4GB) / CPU | $64 \times 64 \times 64$ | $1 \times 2$ | 1 | 50 |
| `full` | Cloud GPU (Colab L4 / T4 / A100) | $96 \times 96 \times 96$ | $2 \times 4$ | 4 | 120–300 |

---

## 9. Inference & quantitative biomarkers

Run standalone inference on any FLAIR NIfTI volume:

```bash
python src/inference.py -i path/to/FLAIR.nii.gz -c checkpoints/best_model.pth -o outputs/ \
    [--min_voxels 3] [--threshold 0.5] [--save_prob]
```

### Python API example
```python
from src.inference import WMHSegmenter

segmenter = WMHSegmenter("checkpoints/best_model.pth")
result = segmenter.predict("data/real/doi-10.34894-aecrsd/training/Utrecht/49/pre/FLAIR.nii.gz", output_dir="outputs")
biomarkers = result["biomarkers"]

print(f"Lesion count: {biomarkers['n_lesions']}")
print(f"Total WMH Load: {biomarkers['total_lesion_volume_mm3']:.1f} mm³ ({biomarkers['total_lesion_volume_ml']:.3f} mL)")
print(f"Classification: {biomarkers['lesion_load_category']}")
```

### Clinical quantitative JSON report
```json
{
  "n_lesions": 28,
  "total_lesion_volume_mm3": 3842.15,
  "total_lesion_volume_ml": 3.842,
  "mean_lesion_volume_mm3": 137.22,
  "max_lesion_volume_mm3": 541.30,
  "min_lesion_volume_mm3": 4.50,
  "lesion_load_category": "Moderate",
  "voxel_volume_mm3": 0.98,
  "removed_small_clusters": 4,
  "lesions": [
    {
      "id": 1,
      "voxels": 552,
      "volume_mm3": 541.30,
      "centroid_voxel": [112.4, 134.1, 88.0],
      "centroid_mm": [-12.5, 4.2, 18.0]
    }
  ]
}
```

The output mask is saved on the **original native grid and preserves the original affine matrix** (qform/sform), allowing direct overlay in clinical tools (ITK-SNAP, 3D Slicer, FSLeyes, Horos).

---

## 10. Interactive dashboard

Launch the Streamlit clinical inspection dashboard:

```bash
streamlit run app/dashboard.py
```

> 💡 **Model Checkpoint Setup**:
> Prior to running the dashboard, ensure you have trained the model or copied your trained weights to `checkpoints/best_model.pth`:
> - If training on **Google Colab**, download `best_model.pth` from your Google Drive output directory (`MyDrive/migraine-wmh/checkpoints/best_model.pth`) and place it in the local `checkpoints/` folder.
> - Alternatively, point the dashboard to your custom checkpoint path directly via the sidebar text field.

**Key Dashboard Features**:
- **Data Selection & Upload**: Choose any local volume from `data/` or upload an arbitrary `.nii` / `.nii.gz` file.
- **Biomarker Metrics**: Real-time display of total lesion count, overall volume load ($\text{mm}^3$ and $\text{mL}$), mean/max lesion size, and indicative clinical stratification.
- **Multiplanar Orthogonal Viewer**: Interactive axial, coronal, and sagittal slice visualization with adjustable semi-transparent lesion overlay (and ground-truth comparison when available).
- **Lesion Table & Size Distribution**: Interactive inventory of individual lesions sorted by volume with 3D centroid coordinates.
- **Clinical Export**: One-click download of the segmented NIfTI mask and the full biomarker report in JSON format.

---

## 11. Configuration

All settings live in [`configs/config.yaml`](configs/config.yaml):

| Section | Main keys |
|---------|-----------|
| `data` | `data_dir`, `image_glob`, `label_name`, `wmh_label_value`, `val_fraction`, `target_spacing` [1,1,1], `cache_rate` |
| `augmentation` | `pos_neg_ratio` [2,1], flip / rotation / intensity probabilities |
| `model` | `name` (`unet`/`segresnet`), channels, strides, residual units, norm, dropout |
| `training` | `learning_rate`, `weight_decay`, `epochs`, `amp`, Dice/Focal weights, `output_dir` |
| `inference` | `sw_overlap`, `sw_mode`, `min_lesion_voxels` (3), `connectivity` (26), load thresholds |
| `modes` | `debug` / `full` profiles: `patch_size`, `batch_size`, `num_samples`, `sw_batch_size`, `epochs` |

## 12. Design choices

- **Patch-based 3D training** keeps the full spatial context of lesions while fitting in 4 GB VRAM
  (64³ patches + fp16 autocast + `GradScaler`).
- **`RandCropByPosNegLabeld` (2:1)** oversamples lesion-centred patches to counter the class imbalance.
- **Sliding-window inference with Gaussian blending** removes patch-border artefacts.
- **Probabilities are inverted, not labels**: the softmax map is resampled back to the native grid (bilinear) and
  then thresholded, which preserves small lesions better than nearest-neighbour resampling of a binary mask.
- **`cc3d.dust`** removes isolated clusters below the minimum size (default 3 voxels) before counting lesions with
  26-connectivity.
- **Self-contained checkpoints** store the training config, so inference always reproduces the exact preprocessing.

## 13. Limitations & roadmap

- While the model exhibits solid generalization across distinct 1.5T and 3T scanner platforms, adding bias field correction or skull stripping (e.g. HD-BET, SynthStrip) upstream can further reduce peripheral skull false positives on noisy acquisitions.
- Single-modality (FLAIR). Adding registered 3D T1-weighted scans as a dual-channel input ($C=2$) can further improve discrimination near the ventricles and cortex.
- Roadmap: lesion-wise F1 / AVD / H95 metrics (WMH Challenge protocol), periventricular vs deep white matter classification, test-time augmentation (TTA), and ONNX / TensorRT export.

## 14. Medical disclaimer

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
