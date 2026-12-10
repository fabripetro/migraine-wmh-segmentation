# User Guide — NeuroWMH Studio

**A practical, clinician-friendly guide to automated 3D White Matter Hyperintensity (WMH) segmentation on T2-FLAIR brain MRI.**

> **Clinical Notice:** NeuroWMH Studio is a research and quantitative decision-support prototype. It is **not** a certified medical device (no CE mark / FDA clearance) and must **not** be used for standalone diagnosis, prognosis, or treatment decisions.

---

## 1. Installation & First Launch

NeuroWMH runs **100% locally and offline** — no MRI data ever leaves your workstation, and the browser UI requires no internet connection.

### Option A — Local Python Setup (Recommended for Laptops & Workstations)
```bash
# 1. Create and activate an isolated Python environment (Python 3.11+)
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install --upgrade pip

# 2. Install PyTorch (CPU or matching CUDA wheel) and NeuroWMH dependencies
pip install torch
pip install -r requirements.txt

# 3. Download and verify the pre-trained 3D SegResNet checkpoint
python src/download_weights.py

# 4. Launch the workstation
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in Chrome, Firefox, Edge, or Safari. When the top-left badge turns green (**`Ready · CPU`** or **`Ready · CUDA`**), the workstation is ready.

### Option B — Docker Compose (Turnkey CPU Container)
```bash
python src/download_weights.py         # places weights in ./checkpoints/
docker compose up --build              # serves http://localhost:8000
```

> **Quick Smoke Test:** Don't have a scan handy? Click **`Try Sample Volume`** in the center panel (or **`Try synthetic demo scan`** in the left sidebar) to load a built-in synthetic 3D T2-FLAIR volume with simulated lesions and test the full workflow immediately.

---

## 2. Step-by-Step Workstation Walkthrough

### Step 1 — Load an MRI Exam (`Input & Parameters`)
Drag and drop your files into the upload dropzone (or click **`Load Scan`**):

| What you have | How to upload it | Automatic behavior |
|---|---|---|
| **Hospital PACS Archive (`.zip`)** | Drop the entire `.zip` archive directly | Automatically picks the **T2-FLAIR** series (ignoring T1/T2/DWI/localizers), strips patient PHI header tags, reconstructs 3D RAS+, and sets the button to **`Run Archive Analysis`**. |
| **Folder of `.dcm` slices** | Open the series folder, select **all** `.dcm` / `.dicom` / `.ima` slices together, and drop them | Merges every slice into one 3D exam (**`Analyze DICOM Series`**). |
| **Research NIfTI scan (`.nii` / `.nii.gz`)** | Drop a single `FLAIR.nii.gz` file | Ready for single-scan **`Run Segmentation`**. |
| **Multi-subject study** | Drop multiple `.nii.gz` files or a multi-patient BIDS/DICOM `.zip` | Opens the **`Cohort Queue`** for sequential batch processing and `.csv` export. |

> **Tip:** Never upload a **single `.dcm` file** on its own — one `.dcm` file contains only a single 2D slice, not a 3D brain volume. Always select all slices of the series or upload the exam `.zip`.

---

### Step 2 — Adjust Sensitivity & Pipeline Parameters (Optional)
Hover or focus the discreet **`?`** icon next to any control in the sidebar for inline help:

* **`Prob. Threshold`** *(default: `0.45`)* — Controls the **sensitivity vs. specificity** trade-off:
  * **Lower (`0.30 – 0.40`)**: catches fainter, tiny punctate deep white matter lesions (often preferred in migraine-with-aura cohorts), then reject any false positives using the interactive QC table.
  * **Default (`0.45`)**: optimal balance calibrated on the 110-subject multi-scanner MICCAI 2017 benchmark.
  * **Higher (`0.55 – 0.65`)**: stricter filtering against subtle motion or flow artifacts.
* **`Min Lesion Size`** *(default: `3` vx)* — Minimum 3D connected-component cluster size retained. Filters isolated 1–2 voxel noise specks while automatically preserving high-confidence (`≥ 0.55`) ~3 mm³ punctate foci on thick-slice clinical scans.
* **`Skull-Stripping · HD-BET`** *(default: Off)* — **Enable** for raw unstripped hospital T2-FLAIR scans containing bright skull or scalp fat; **disable** for already skull-stripped research volumes. If `hd-bet` is not installed locally, the engine gracefully falls back to morphological Otsu brain extraction.
* **`Test-Time Aug · TTA`** *(default: Off)* — Runs 3D inference on both the original and sagittal (left–right) mirrored volume, averaging probabilities for smoother lesion borders and lower HD95 at roughly ~2× inference time.

Click **`Run Segmentation`** (or **`Run Archive Analysis`** / **`Analyze DICOM Series`**). The sidebar status box displays live **step-by-step pipeline progress**:

```text
Ingest (validate volume) → Brain (mask / HD-BET) → 3D AI (SegResNet + optional TTA) → Morpho (cc3d + PWMH/DWMH) → PDF (multiplanar report)
```

---

### Step 3 — Read the Summary Biomarker Cards (Top KPI Bar)
* **`Total WMH Load`**: Total lesion volume in **mm³** and **mL**, plus **`Norm: ...% · Brain: ... mL`** (WMH volume expressed as a percentage of total intracranial brain parenchyma).
* **`Lesion Count`**: Total isolated 3D lesions, inference time, and volumetric split between **Periventricular (`PWMH`)** and **Deep White Matter (`DWMH`)**.
* **`Largest Lesion`**: Largest single lesion volume, mean lesion volume, and **Left (`L`) vs. Right (`R`)** hemispheric load with **Asymmetry Index (`AI`)**.
* **`Burden Level*`** *(Indicative)*: Non-validated volumetric stratum (`Low`, `Moderate`, `High`) and native scan voxel spacing (`Grid`).

---

### Step 4 — Navigate the 3D `MPR Viewer`
* **Mouse wheel**: scroll smoothly through brain slices.
* **Left-click & drag**: move synchronized 3D crosshairs across Axial, Coronal, and Sagittal planes (live **RAS** millimeter coordinates appear at the top-right).
* **Right-click & drag**: adjust brightness and contrast (**Window / Level**), useful for raw hospital DICOM contrast variations.
* **`Viewer Controls` (left sidebar)**: adjust **`Mask Opacity`** (`0.00–1.00`), toggle **`Overlay`** or **`Crosshair`**, and switch between **`MPR + 3D`**, **`Axial`**, **`Coronal`**, **`Sagittal`**, or **`3D Volume`**.

---

### Step 5 — Human-in-the-Loop Quality Control (`Lesion Inventory & QC`)
Click **`Lesion Inventory & QC`** at the bottom of the viewer to inspect every detected lesion ranked from largest to smallest:
* **Jump to any lesion**: click anywhere on a row (or its **`Focus`** badge) → all three anatomical planes snap immediately to that lesion's physical centroid.
* **Reject a false positive**: uncheck the **`QC`** checkbox on any suspected artifact (e.g., choroid plexus, septum pellucidum, or cortical flow artifact). Immediately and automatically:
  1. The **3D WebGL lesion overlay** updates in the viewport.
  2. The **top KPI cards** recompute (`Total WMH Load`, `Lesion Count`, `PWMH/DWMH`, `AI`, `Norm %`).
  3. The downloadable **`Mask .nii.gz`**, **`Biomarkers .json`**, and **`Report .pdf`** are regenerated with your QC selections recorded in FAIR provenance (`qc_filtered: true`).

---

### Step 6 — Export Reports & Cohort Data
Use the buttons in the top-right header (and left sidebar in batch mode):
* **`Mask .nii.gz`**: aligned 3D binary segmentation mask on the scan's native voxel grid — opens directly in *3D Slicer*, *ITK-SNAP*, or *Horos*.
* **`Biomarkers .json`**: structured lesion inventory, RAS centroids, compartmental volumes, and FAIR provenance (checkpoint SHA-256, parameters, QC audit trail).
* **`Report .pdf`**: publication- and review-ready multiplanar PDF report (Axial, Coronal, and Sagittal figures + anatomical tables + disclaimer).
* **`Export Cohort .csv`** *(batch mode)*: BIDS-ready spreadsheet containing one row per subject with all volumetric biomarkers and provenance columns.
* **Shareable local link**: the browser address bar preserves `?job=<id>` so you can bookmark or reopen a completed analysis on the same workstation until the automatic retention TTL expires (default 24 hours).

---

## 3. "Under the Hood" Explained Simply

### How the 3D SegResNet Processes a T2-FLAIR Scan
1. **Ingestion & Anonymization**: If you upload a hospital DICOM archive, NeuroWMH reads the DICOM headers, selects the T2-FLAIR series using sequence descriptions and MR physics (`TI`, `TR`, `TE`), converts from hospital **LPS+** to neuroimaging **RAS+** coordinates, and discards patient-identifying metadata.
2. **Spatial & Intensity Standardization**: Every scan is reoriented to canonical **RAS+**, resampled to isotropic **1.0 × 1.0 × 1.0 mm** voxels, and intensity-normalized (non-zero winsorization + per-volume z-scoring) so scans from 1.5T, 3T, Siemens, Philips, and GE scanners share a consistent intensity scale.
3. **3D Sliding-Window Inference**: A 3D **SegResNet** (~18.8M parameters, trained on multi-scanner T2-FLAIR volumes) scans overlapping 3D patches across the entire brain using Gaussian blending to avoid seam artifacts. When **TTA** is enabled, the network runs a second pass on the left–right mirrored brain and averages both probability maps.
4. **Native-Grid Inversion**: Predicted probabilities are mapped back onto your scan's **original native voxel grid** using a hybrid linear + nearest-neighbor inversion that preserves small punctate lesions on thick-slice clinical acquisitions.
5. **Exact Physical Volumetry**: Connected 3D lesions (`cc3d`, 26-connectivity) are measured using the exact physical voxel volume $|\det A_{3\times 3}|$ from the NIfTI affine matrix — handling oblique acquisitions accurately.

### How PWMH vs. DWMH and Laterality (`AI`) Are Computed
* **Periventricular (`PWMH`) vs. Deep (`DWMH`)**: NeuroWMH automatically identifies the central hypointense CSF lateral ventricles inside the brain parenchyma and computes a 3D Euclidean distance map (in millimeters) from the ventricular wall. Following the standard neuroimaging convention:
  * **`PWMH`** = lesions with minimum distance **≤ 10 mm** from the lateral ventricles.
  * **`DWMH`** = lesions located **> 10 mm** from the lateral ventricles (of particular interest in migraine-with-aura studies).
* **Hemispheric Laterality & Asymmetry Index (`AI`)**: Using the brain's mid-sagittal plane ($x_{\text{mid}}$ in RAS coordinates), every lesion voxel is assigned to the Left ($V_L$) or Right ($V_R$) hemisphere:
  $$\text{AI} = \frac{V_L - V_R}{V_L + V_R} \in [-1,\ +1]$$
  Values near `0.00` indicate symmetric burden; positive values indicate Left-predominant WMH; negative values indicate Right-predominant WMH.

### Interpreting `Total WMH Load`, `Norm %`, and Burden Tiers (vs. Fazekas Scale)
* **`Total WMH Load` (mm³ / mL)** measures absolute lesion volume, while **`Norm %`** (`Total WMH / Brain Parenchyma × 100`) adjusts for individual head/brain size differences across subjects — useful for group comparisons.
* **Indicative Burden Tiers** (`Low < 1,000 mm³`, `Moderate 1,000–5,000 mm³`, `High ≥ 5,000 mm³`) are **simple volumetric convenience strata**, *not* a clinical grading scale.
* **Why this does not replace the Fazekas scale**: The clinical **Fazekas scale** (0–3) evaluates qualitative spatial confluence (punctate foci vs. beginning confluence vs. large confluent areas) and distinguishes periventricular caps/halos from deep lesions in clinical context. Two patients with the same total volume (e.g., 1,200 mm³) can have very different Fazekas scores (many tiny punctate migraine lesions vs. one confluent periventricular cap). Always use NeuroWMH metrics alongside neuroradiological assessment.

---

## 4. Recommended Research Pilot Protocol

For neurology and neuroimaging groups evaluating NeuroWMH on a migraine or cerebrovascular research cohort, we recommend the following 5-step protocol:

1. **Environment & Synthetic Smoke Test**
   - Verify local weights (`python src/download_weights.py --verify-only`) and run **`Try Sample Volume`** to confirm WebGL2 MPR rendering, QC filtering, and PDF/CSV export on your workstation.
2. **Small Anonymized Local Pilot (10–20 Subjects)**
   - Select a representative subset of anonymized local T2-FLAIR scans (covering every scanner/field strength in your study) with existing neuroradiologist manual masks or lesion counts.
   - Run NeuroWMH with default settings (`Prob. Threshold = 0.45`, `Min Lesion Size = 3`, `TTA = On`; enable `HD-BET` if scans are unstripped).
3. **Threshold Calibration for Punctate Migraine Lesions**
   - Compare automated masks against your neuroradiologist reference (using `src/evaluate.py --sweep_thresholds 0.30 0.35 0.40 0.45 0.50` if ground-truth NIfTI masks are available).
   - For younger migraine cohorts dominated by tiny punctate DWMH, lowering `Prob. Threshold` to **`0.35–0.42`** typically improves lesion recall, with false positives easily removed during QC.
4. **Standardized Human-in-the-Loop QC Review**
   - Define a short written QC checklist for raters (e.g., verify punctate subcortical hyperintensities on all 3 planes; uncheck common confounders such as bright choroid plexus, pineal gland, septum pellucidum, or pulsation artifacts).
   - Keep the resulting `Biomarkers .json` and `Report .pdf` so `qc_filtered` and `approved_lesion_ids` preserve full auditability.
5. **Cohort Batch Scaling & Statistical Export**
   - Drop the full anonymized BIDS/DICOM `.zip` or multi-subject NIfTI folder into **`Cohort Queue`**, perform rapid per-subject QC by clicking each completed subject in the sidebar, and click **`Export Cohort .csv`** for R / Python / SPSS statistical analysis.

---

## 5. Frequently Asked Questions (FAQ)

* **My `.zip` archive contains T1, T2, DWI, and FLAIR together. Do I need to extract T2-FLAIR manually?**  
  No. Upload the full PACS `.zip` directly: NeuroWMH inspects DICOM sequence tags and MR physics (`TI`, `TR`, `TE`) to automatically pick the T2-FLAIR series and ignore other sequences.
* **Why do I see *"Compressed DICOM pixel data"*?**  
  Some PACS systems export JPEG Lossless or RLE-compressed DICOMs. Re-export from your PACS workstation as **Uncompressed / Explicit Little Endian DICOM** or **NIfTI (`.nii.gz`)**, or install `pydicom` + `pylibjpeg` / `gdcm` in your Python environment.
* **Does DICOM conversion keep patient names inside exported files?**  
  No. During DICOM-to-NIfTI reconstruction, only image voxels and spatial geometry are extracted while patient-identifying header fields are stripped. Always comply with institutional GDPR/HIPAA rules and run locally on approved hardware.
* **How long are uploaded scans kept on disk?**  
  Temporary job folders in `WMH_JOBS_DIR` (default `/tmp/wmh_jobs`) are automatically deleted after `WMH_JOB_TTL_HOURS` of inactivity (default `24` hours; set to `0` to disable).
