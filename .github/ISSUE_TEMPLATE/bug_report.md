---
name: Bug report
about: Report a crash, incorrect segmentation/geometry, DICOM issue, or UI bug
title: "[Bug]: "
labels: bug
assignees: ""
---

### Summary
A clear, concise description of the bug.

> **Privacy Reminder:** Never attach identifiable patient MRI scans, DICOM headers, or screenshots containing Protected Health Information (PHI). Use anonymized or synthetic scans only.

### Steps to Reproduce
1. Launch method (`uvicorn`, `docker compose`, or CLI script):
2. Input type (`.nii.gz`, `.nii`, DICOM `.zip`, multi-slice `.dcm`, or synthetic demo):
3. Parameters used (`Prob. Threshold`, `Min Lesion Size`, `HD-BET`, `TTA`):
4. Steps that trigger the issue:

### Expected vs. Actual Behavior
- **Expected:**
- **Actual:**

### Environment
- **OS:** (e.g., Ubuntu 24.04, macOS 15, Windows 11)
- **Runtime:** (e.g., Python 3.11 + `.venv`, Docker Compose)
- **Device:** (e.g., CPU, NVIDIA RTX 3060 / CUDA 12.6, Apple MPS)
- **Browser (if UI issue):** (e.g., Chrome, Firefox, Safari)
- **Checkpoint:** (e.g., `best_model_segresnet.pth`)

### Logs / Error Output
```text
Paste relevant terminal logs, API error responses, or browser console errors here.
```
