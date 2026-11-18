# User Guide — NeuroWMH Studio

**A practical, visual guide to automated 3D White Matter Hyperintensity (WMH) segmentation on T2-FLAIR brain MRI.**

> **Clinical Notice:** NeuroWMH Studio is a research and quantitative decision-support prototype. It is **not** a certified medical device and does not replace specialist neurological or radiological diagnosis.

---

## Visual Overview: What You See After Uploading a Scan

![NeuroWMH Studio 3D Slice Sweep](docs/assets/wmh_3d_slices_demo.gif)

NeuroWMH automatically aligns your MRI into canonical anatomical coordinates, highlights **Periventricular lesions (`PWMH` ≤ 10 mm from ventricles, cyan)** separately from **Deep / Subcortical lesions (`DWMH` > 10 mm, orange)**, and computes exact physical volumes across the brain.

---

## Workstation Tour (`[1]` – `[6]`)

![NeuroWMH Studio Annotated UI](docs/assets/workstation_ui_guide.png)

Follow the numbered areas shown above:

### `[1]` Upload an MRI Exam (`Input & Parameters`)
Drag and drop your files into the upload box (or click **`Load FLAIR NIfTI / DICOM`** in the center panel):

| What you have | How to upload it | Automatic behavior |
|---|---|---|
| **Hospital PACS Archive (`.zip`)** | Drop the entire `.zip` archive directly | Automatically picks the **T2-FLAIR** series (ignoring T1/T2/DWI/localizer series), strips patient header tags, reconstructs 3D RAS+, and shows **`Run Archive Analysis`**. |
| **Folder of `.dcm` slices** | Open the series folder, select **all** `.dcm` / `.dicom` / `.ima` slices together, and drop them | Merges every slice into one 3D exam (**`Analyze DICOM Series`**). |
| **Research NIfTI scan (`.nii` / `.nii.gz`)** | Drop a single `FLAIR.nii.gz` file | Ready for single-scan **`Run Segmentation`**. |
| **Multi-subject study** | Drop multiple `.nii.gz` files or a multi-patient `.zip` | Opens the **`Cohort Queue`** for sequential batch processing and Excel/CSV export. |

> **Tip:** Never upload a **single `.dcm` file** on its own—one `.dcm` file contains only a single 2D slice, not a 3D brain volume. Always select all slices of the series or upload the exam `.zip`.

---

### `[2]` Analysis Sensitivity & Viewer Controls (Optional)
Before running analysis (or leave defaults):
* **`Prob. Threshold`** *(default: `0.50`)*:
  * **Lower (`0.35 – 0.42`)**: captures fainter punctate micro-lesions (recommended for migraine cohorts).
  * **Higher (`0.55 – 0.65`)**: filters out subtle imaging noise.
* **`Min Lesion Size`** *(default: `3` vx)*: minimum cluster size kept after 3D connected-component filtering.
* **`Skull-Stripping · HD-BET`**: masks out non-brain skull and bright scalp fat prior to segmentation (recommended for raw unstripped clinical MRI scans).

While viewing results (`Viewer Controls`):
* **`Mask Opacity`**: adjust overlay transparency from `0.00` to `1.00`.
* **`Overlay: On`** / **`Crosshair: On`**: toggle colored lesion overlay or 3D crosshairs cleanly.
* **`Viewport Layout`**: switch between **`MPR + 3D`**, **`Axial`**, **`Coronal`**, **`Sagittal`**, or **`3D Volume`**.

---

### `[3]` Summary Biomarker Cards (Top KPI Bar)
* **`Total WMH Load`**: total lesion load in **mm³** and **mL**, plus **`Norm: ...% · Brain: ... mL`** (WMH load normalized to total intracranial parenchyma volume).
* **`Lesion Count`**: total number of isolated 3D lesions and split between **Periventricular (`PWMH`)** and **Deep White Matter (`DWMH`)** volume.
* **`Largest Lesion`**: largest lesion volume, mean lesion volume, and **Left (`L`) vs. Right (`R`)** hemispheric load with **Asymmetry Index (`AI`)**.
* **`Burden Level*`** *(Indicative)*: indicative severity tier (`Low`, `Moderate`, `High`) and native scan voxel spacing (`Grid`).

![Multiplanar 3D Segmentation and Anatomical Breakdown](docs/assets/multiplanar_biomarkers.png)

---

### `[4]` Navigating the 3D `MPR Viewer`
* **Mouse wheel**: scroll smoothly through brain slices.
* **Left-click & drag**: move synchronized 3D crosshairs across Axial, Coronal, and Sagittal views (live **RAS** millimeter coordinates appear at the top-right).
* **Right-click & drag**: adjust brightness and contrast (**Window / Level**), essential for raw hospital DICOM contrast variations.

---

### `[5]` Clinician Quality Control (`Lesion Inventory & QC`)
Click **`Lesion Inventory & QC`** at the bottom to expand the table of every detected lesion ranked from largest to smallest:
* **Jump to any lesion**: click **`Focus`** on a row → all three anatomical planes snap immediately to that lesion's centroid.
* **Reject a false positive**: uncheck the **`QC`** box on any suspected artifact → summary KPI cards, downloadable 3D mask, and PDF report recompute automatically in real time.

---

### `[6]` Exporting Reports & Research Data
Once finished, use the three buttons in the top-right header:
* **`Report .pdf`**: multiplanar quantitative PDF report (Axial, Coronal, and Sagittal screenshots + anatomical tables), updated with your `QC` selections.
* **`Mask .nii.gz`**: aligned 3D binary segmentation mask ready for *3D Slicer*, *ITK-SNAP*, or *Horos*.
* **`Biomarkers .json`**: structured lesion metrics, coordinates, and model provenance.
* **`Export Cohort .csv`** *(left sidebar in batch mode)*: spreadsheet-ready summary statistics across all scanned subjects.

---

## Frequently Asked Questions (FAQ)

* **My `.zip` archive contains T1, T2, DWI, and FLAIR together. Do I need to extract T2-FLAIR manually?**
  No. Upload the full PACS `.zip` directly: NeuroWMH inspects DICOM sequence tags and MR physics (`TI`, `TR`, `TE`) to automatically pick the T2-FLAIR series and ignore other sequences.
* **Why do I see *"Compressed DICOM pixel data"*?**
  Some PACS systems export JPEG Lossless or RLE-compressed DICOMs. Re-export from your PACS workstation as **Uncompressed / Explicit Little Endian DICOM** or **NIfTI (`.nii.gz`)** and drop it again.
* **Does DICOM conversion keep patient names inside exported files?**
  No. During DICOM-to-NIfTI reconstruction, only image voxels and spatial geometry are extracted while patient-identifying header fields are stripped. Always follow institutional GDPR/HIPAA rules before uploading scans to external servers.
