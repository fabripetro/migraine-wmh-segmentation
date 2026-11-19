# NeuroWMH — Pre-Release Roadmap & UX Backlog

This document tracks the planned improvements to make NeuroWMH intuitive, transparent, and turnkey for neurology researchers before making the repository public.

---

## 1. Clinician-Friendly UX & In-App Explainability
- [ ] **Parameter Tooltips & Inline Help**: Add discreet `?` tooltips next to every control explaining in plain clinical/imaging terms what it does and when to adjust it:
  - `Prob. Threshold`: Sensitivity vs. specificity trade-off (e.g., lowering to `0.30–0.35` to catch small punctate migraine lesions, then reviewing via QC).
  - `Min Lesion Size (vx)`: Noise filtering vs. tiny punctate lesion retention.
  - `Skull-Stripping (HD-BET)`: When to enable (raw hospital T2-FLAIR) vs. disable (already skull-stripped research volumes).
  - `Test-Time Aug (TTA)`: 8-flip ensemble averaging for higher stability at the cost of extra inference time.
- [ ] **Pipeline Transparency ("What is happening?")**: Show clear step-by-step progress during inference (e.g., *DICOM/NIfTI ingestion → RAS canonicalization & 1 mm resampling → Optional HD-BET → SegResNet 3D sliding-window inference → Connected-component morphometry & PWMH/DWMH 10 mm classification → PDF generation*).
- [ ] **Human-in-the-Loop QC Workflow Highlight**: Make the interactive QC checkboxes in `Lesion Inventory & QC` more discoverable (brief inline hint explaining that unchecking false positives immediately updates the 3D overlay, volumetric metrics, NIfTI mask, JSON, and PDF report).
- [ ] **Aesthetic Refinement**: Keep the dark clinical PACS aesthetic strictly utilitarian and distraction-free (no flashy gradients, no hype copy, consistent typography and spacing).

## 2. Comprehensive User Guide (`USER_GUIDE.md`)
- [ ] **Step-by-step Illustrated Walkthrough**: Clear guide for non-programmers covering installation, loading NIfTI / DICOM / BIDS `.zip`, running segmentation, navigating the MPR + 3D viewer, and exporting results.
- [ ] **"Under the Hood" Explained Simply**: Plain-language section explaining:
  - How the 3D SegResNet processes a T2-FLAIR scan.
  - How PWMH vs. DWMH (10 mm ventricular distance rule) and Laterality / Asymmetry Index (`AI`) are computed.
  - How to interpret `Total WMH Load`, normalized brain percentage, and the indicative burden tiers (and why they are *not* a replacement for the clinical Fazekas scale).
- [ ] **Recommended Research Pilot Protocol**: Practical checklist for neurology groups (run on synthetic/public data first → validate on a small anonymized local cohort against neuroradiologist ground truth → tune threshold for punctate lesions → scale to batch cohort analysis).

## 3. Turnkey Model Weights Distribution
- [ ] **Public Weights Hosting**: Publish `best_model_segresnet.pth` via GitHub Releases (or Hugging Face) upon going public.
- [ ] **1-Command Weight Download**: Add a lightweight download script (e.g., `python src/download_weights.py`) and document the exact checkpoint path and SHA-256 checksum in `README.md`.

## 4. Scientific Positioning & Documentation Polish
- [ ] **Clear Unique Value Proposition in `README.md`**: Position NeuroWMH clearly alongside CLI-only academic tools (e.g., DeepWMH, MARS-WMH) as a **complete, 100% offline, FLAIR-only, interactive WebGL workstation with human-in-the-loop lesion QC, batch CSV export, and PDF reporting**.
- [ ] **Explicit Domain Scope**: State clearly in *Intended Use* that the baseline checkpoint is trained/evaluated on the multi-scanner MICCAI 2017 WMH Challenge cohort (mixed vascular/aging population) and is designed to accelerate standardized quantitative WMH data collection and semi-automated review in migraine research.
- [ ] **Open-Source Readiness**:
  - Add `LICENSE` (MIT) when ready to publish.
  - Verify `docker compose up --build` end-to-end on a clean environment.
  - Add `.github/ISSUE_TEMPLATE/` for bug reports and feature requests.
