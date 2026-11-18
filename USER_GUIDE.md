# User Guide — NeuroWMH Studio

**A practical guide to automated 3D White Matter Hyperintensity (WMH) segmentation on T2-FLAIR brain MRI.**

> **Important Notice:** NeuroWMH Studio is a research and quantitative support tool. It does not replace specialist radiological or neurological evaluation and is not a certified medical device.

---

## What NeuroWMH Studio Does Automatically

NeuroWMH Studio helps clinicians and researchers detect, count, and measure **White Matter Hyperintensities (WMH)** in 3D from T2-FLAIR brain MRI scans.

When you upload an MRI scan (including raw hospital PACS exports), the application automatically:
1. **Identifies the T2-FLAIR sequence** (filtering out localizers, T1, T2, or DWI series included in the same exam archive).
2. **Strips patient-identifying header fields** from the reconstructed 3D volume during DICOM conversion.
3. **Segments all lesions in 3D**, separating **Periventricular (`PWMH`)** from **Deep / Subcortical (`DWMH`)** lesions and computing real physical volumes in mm³ and mL.
4. Lets you **inspect every lesion in 3D, exclude false positives**, and download an updated **PDF Report**.

---

## 1. Uploading an MRI Exam

Open the application in your browser (e.g., `http://localhost:8000`) and check that the top-left status badge is green (**`Ready`**).

Under **`Input & Parameters`** on the left sidebar, drag and drop files into the upload box (or click **`Load FLAIR NIfTI / DICOM`** in the center viewport). Four workflows are supported:

| What you have on your computer | How to upload it | What the app does |
|---|---|---|
| **Hospital PACS Archive (`.zip`)** | Drag the `.zip` file directly | Automatically picks the **T2-FLAIR** series, reconstructs the 3D volume, and queues **`Run Archive Analysis`**. |
| **Folder of `.dcm` slices** | Select **all** `.dcm` (or `.dicom` / `.ima`) slices of the scan together and drop them | Merges all slices into a single 3D exam (**`Analyze DICOM Series`**). |
| **Research NIfTI file (`.nii` / `.nii.gz`)** | Drop the single `FLAIR.nii.gz` file | Ready for single-scan **`Run Segmentation`**. |
| **Multi-subject cohort** | Drop multiple `.nii.gz` files or a multi-patient `.zip` | Opens the **`Cohort Queue`** to process every scan sequentially and export a cohort CSV table. |

> **Tip:** Never upload a **single `.dcm` file** on its own—one `.dcm` file only contains one 2D slice, not the full 3D brain. Always select all slices of the series or upload the exam `.zip`.

---

## 2. Optional Analysis Parameters

Before starting, you can keep the default parameters or fine-tune them under **`Input & Parameters`**:

* **`Prob. Threshold`** *(default: `0.50`)* — Controls detection sensitivity:
  * **Lower values (`0.35 – 0.42`)**: capture fainter, punctate micro-lesions (useful in migraine cohorts).
  * **Higher values (`0.55 – 0.65`)**: suppress subtle imaging noise or motion artifacts.
* **`Min Lesion Size`** *(default: `3` vx)* — Minimum cluster size in voxels; tiny isolated specks smaller than this threshold are removed.
* **`Skull-Stripping · HD-BET`** *(toggle)* — Masks out the skull and scalp fat prior to analysis (recommended on unstripped clinical scans with bright subcutaneous fat or peripheral artifacts).

Click **`Run Segmentation`** / **`Run Archive Analysis`** / **`Analyze DICOM Series`** to launch processing.

---

## 3. Reading the Summary Cards (Top KPI Bar)

Once complete (a few seconds on GPU, ~20–30 seconds on CPU), the **4 top summary cards** show:

1. **`Total WMH Load`**
   * Total lesion volume in **mm³** and **mL**.
   * **`Norm: ...% · Brain: ... mL`**: percentage of intracranial brain tissue occupied by WMH (useful for comparing subjects with different head sizes).
2. **`Lesion Count`**
   * Total number of distinct 3D lesions and processing time.
   * **`PWMH` vs `DWMH`**: automatic compartmentalization into **Periventricular (`PWMH` ≤ 10 mm from ventricles)** and **Deep White Matter (`DWMH` > 10 mm)** lesions.
3. **`Largest Lesion`**
   * Largest individual lesion volume, mean lesion size, and breakdown across **Left (`L`)** and **Right (`R`)** hemispheres with **Asymmetry Index (`AI`)**.
4. **`Burden Level*`** *(Indicative)*
   * Indicative severity category (`Minimal`, `Low`, `Moderate`, `High`) and native scan voxel spacing (`Grid`).

---

## 4. Exploring the 3D Viewer (`MPR Viewer`)

The central viewport renders the MRI across synchronized Axial, Coronal, Sagittal, and 3D views:

* **Mouse wheel**: scroll through brain slices.
* **Left-click & drag**: move the synchronized 3D crosshair across all three planes (RAS millimeter coordinates update in the top-right corner).
* **Right-click & drag**: adjust brightness and contrast (**Window / Level**), helpful for raw hospital DICOM scans.
* **Left sidebar (`Viewer Controls`)**:
  * **`Mask Opacity`**: adjust how strongly detected lesions stand out over the FLAIR background.
  * **`Overlay: On`** / **`Crosshair: On`**: quickly hide/show the lesion mask or crosshair lines.
  * **`Viewport Layout`**: switch between **`MPR + 3D`**, single-plane **`Axial`**, **`Coronal`**, **`Sagittal`**, or full **`3D Volume`** rendering.

---

## 5. Clinician Quality Control (`Lesion Inventory & QC`)

Click the **`Lesion Inventory & QC`** bar at the bottom to expand the table of every individual lesion, sorted from largest to smallest with **Location** (`PWMH` / `DWMH`), **Hemisphere**, voxel count, volume, and RAS coordinates:

* **Jump straight to a lesion**: click **`Focus`** on any row → all three planes snap immediately to that lesion's center.
* **Exclude a false positive / artifact**: uncheck the **`QC`** box on the left of any row you want to reject → all 4 top summary cards, the downloadable 3D mask, and the PDF report update automatically!

---

## 6. Exporting Reports & Data

Three export buttons sit in the top-right corner as soon as analysis finishes:

* **`Report .pdf`**: downloads a **multiplanar quantitative PDF report** (Axial, Coronal, and Sagittal snapshots + volumetric summary tables), reflecting any `QC` exclusions.
* **`Mask .nii.gz`**: downloads the **3D binary lesion mask** aligned to the original scan (compatible with *3D Slicer*, *ITK-SNAP*, or *Horos*).
* **`Biomarkers .json`**: downloads all quantitative metrics, per-lesion coordinates, and full reproducibility provenance.

*(In cohort batch mode, click **`Export Cohort .csv`** on the left sidebar to download a spreadsheet-ready summary table for the entire batch).*

---

## Frequently Asked Questions (FAQ)

* **My `.zip` archive contains T1, T2, DWI, and FLAIR series together. Do I need to separate them?**
  No. Drop the entire PACS `.zip` archive as-is: NeuroWMH inspects DICOM sequence descriptions and acquisition physics (`TI`, `TR`, `TE`) to select the T2-FLAIR series automatically.
* **I see an error mentioning *"Compressed DICOM pixel data"* — what should I do?**
  Some hospital PACS workstations export JPEG Lossless or RLE-compressed DICOMs. Re-export the study as **Uncompressed / Explicit Little Endian DICOM** or **NIfTI (`.nii.gz`)** and re-upload.
* **Are patient names or dates from DICOM files retained?**
  During automatic DICOM-to-NIfTI reconstruction, only pixel intensities and spatial geometry are extracted; patient-identifying header tags are stripped. Still, always ensure compliance with local GDPR/HIPAA and institutional policies before uploading patient scans.
