"""Clinical-quantitative PDF report generator with 3-plane orthogonal MRI figures."""

from __future__ import annotations

import io
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure matplotlib always has a writable config/cache directory in containers/sandboxes.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cc3d
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.platypus import Image as RLImage  # noqa: E402
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402


_BURDEN_HEX = {
    "Low": colors.HexColor("#16a34a"),
    "Moderate": colors.HexColor("#d97706"),
    "High": colors.HexColor("#dc2626"),
}


def _select_focus_indices(mask_c: np.ndarray) -> tuple[int, int, int]:
    """Choose representative RAS voxel coordinates (x, y, z) centered on the largest lesion."""
    binary = mask_c > 0
    if not np.any(binary):
        cx, cy, cz = (np.array(mask_c.shape[:3]) // 2).tolist()
        return int(cx), int(cy), int(cz)

    labels, n_comp = cc3d.connected_components(
        np.ascontiguousarray(binary, dtype=np.uint8),
        connectivity=26,
        return_N=True,
    )
    if n_comp > 0:
        counts = np.bincount(labels.ravel(), minlength=n_comp + 1)[1:]
        largest_id = int(np.argmax(counts)) + 1
        coords = np.argwhere(labels == largest_id)
    else:
        coords = np.argwhere(binary)

    centre = np.round(coords.mean(axis=0)).astype(int)
    cx = int(np.clip(centre[0], 0, mask_c.shape[0] - 1))
    cy = int(np.clip(centre[1], 0, mask_c.shape[1] - 1))
    cz = int(np.clip(centre[2], 0, mask_c.shape[2] - 1))
    return cx, cy, cz


def render_orthogonal_figure(
    input_path: str | Path,
    mask_path: str | Path,
) -> io.BytesIO:
    """Render Axial, Coronal, and Sagittal RAS+ views with red WMH lesion overlay to PNG bytes."""
    img_raw = nib.load(str(input_path))
    mask_raw = nib.load(str(mask_path))

    img_can = nib.as_closest_canonical(img_raw)
    mask_can = nib.as_closest_canonical(mask_raw)

    img_c = np.asarray(img_can.get_fdata(dtype=np.float32))
    mask_c = np.asarray(mask_can.dataobj) > 0
    zooms = np.asarray(img_can.header.get_zooms()[:3], dtype=np.float64)

    brain = img_c[img_c > 0]
    if brain.size:
        vmin = float(np.percentile(brain, 0.5))
        vmax = float(np.percentile(brain, 99.5))
        if vmax <= vmin:
            vmax = vmin + 1.0
    else:
        vmin, vmax = 0.0, 1.0

    cx, cy, cz = _select_focus_indices(mask_c)
    lesion_cmap = ListedColormap([[1.0, 0.09, 0.27, 0.68]])

    planes = [
        ("Axial (I → S)", img_c[:, :, cz].T, mask_c[:, :, cz].T, zooms[1] / max(zooms[0], 1e-3), (cx, cy), f"z={cz}"),
        ("Coronal (P → A)", img_c[:, cy, :].T, mask_c[:, cy, :].T, zooms[2] / max(zooms[0], 1e-3), (cx, cz), f"y={cy}"),
        ("Sagittal (L → R)", img_c[cx, :, :].T, mask_c[cx, :, :].T, zooms[2] / max(zooms[1], 1e-3), (cy, cz), f"x={cx}"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), dpi=200, facecolor="#0b1120")
    for ax, (title, img2d, msk2d, aspect, cross, coord_lbl) in zip(axes, planes):
        ax.set_facecolor("#000000")
        ax.imshow(
            img2d,
            cmap="gray",
            origin="lower",
            vmin=vmin,
            vmax=vmax,
            aspect=aspect,
            interpolation="bilinear",
        )
        overlay = np.ma.masked_where(~msk2d, np.ones_like(msk2d, dtype=np.float32))
        ax.imshow(
            overlay,
            cmap=lesion_cmap,
            origin="lower",
            aspect=aspect,
            interpolation="nearest",
        )
        ax.axvline(cross[0], color="#38bdf8", linestyle="--", linewidth=0.65, alpha=0.55)
        ax.axhline(cross[1], color="#38bdf8", linestyle="--", linewidth=0.65, alpha=0.55)
        ax.set_title(f"{title}  [{coord_lbl}]", color="#f8fafc", fontsize=10, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")
            spine.set_linewidth(0.8)

    fig.suptitle(
        "Multiplanar T2-FLAIR + Predicted WMH Overlay (RAS+ Convention · Red = WMH)",
        color="#cbd5e1",
        fontsize=10.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_pdf_report(
    job_id: str,
    input_path: str | Path,
    mask_path: str | Path,
    result: dict[str, Any],
    output_pdf_path: str | Path,
    params: dict[str, Any] | None = None,
) -> Path:
    """Create a quantitative neuroimaging PDF report with orthogonal views and tables."""
    out_path = Path(output_pdf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    params = params or {}

    summary = result["summary"]
    lesions = result.get("lesions", [])
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=17,
        leading=21,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=12,
        leading=15,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyTextSmall",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#334155"),
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#7f1d1d"),
        backColor=colors.HexColor("#fef2f2"),
        borderColor=colors.HexColor("#fecaca"),
        borderWidth=0.6,
        borderPadding=6,
    )

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title=f"WMH Quantitative Report - {job_id[:8]}",
        author="Migraine WMH Segmentation Pipeline",
    )
    content_width = A4[0] - 30 * mm

    story: list[Any] = []
    story.append(Paragraph("Migraine WMH Quantitative Neuroimaging Report", title_style))
    story.append(
        Paragraph(
            f"Automated 3D T2-FLAIR White Matter Hyperintensity Segmentation &amp; Volumetry · "
            f"Job ID: <b>{job_id[:12]}</b> · Generated: {timestamp_utc}",
            subtitle_style,
        )
    )

    # ---- Metadata Bar -------------------------------------------------------
    spacing_str = " × ".join(f"{v:.2f}" for v in summary["voxel_spacing_mm"]) + " mm"
    orig_name = str(params.get("filename") or Path(input_path).name)
    prob_thr = params.get("prob_threshold", 0.5)
    min_vox = params.get("min_lesion_voxels", 3)

    meta_rows = [
        ["Input Volume", orig_name, "Voxel Spacing", spacing_str],
        ["Prob. Threshold", f"{float(prob_thr):.2f}", "Min Lesion Cluster", f"{int(min_vox)} voxels"],
        ["Inference Runtime", f"{summary['inference_time_sec']:.3f} s", "Coordinate Space", "RAS+ (Physical mm)"],
    ]
    meta_table = Table(
        meta_rows,
        colWidths=[content_width * 0.20, content_width * 0.30, content_width * 0.22, content_width * 0.28],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f1f5f9")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0f172a")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 8))

    # ---- Summary Biomarkers Table ------------------------------------------
    story.append(Paragraph("1. Quantitative Biomarker Summary", section_style))
    burden = str(summary["burden_level"])
    burden_color = _BURDEN_HEX.get(burden, colors.HexColor("#475569"))

    summary_rows = [
        ["Lesion Count", "Total WMH Load (mm³)", "Total Load (mL)", "Mean Volume (mm³)", "Largest Lesion (mm³)", "Burden Level*"],
        [
            str(summary["lesion_count"]),
            f"{summary['total_volume_mm3']:.2f}",
            f"{summary['total_volume_ml']:.4f}",
            f"{summary['mean_volume_mm3']:.2f}",
            f"{summary['largest_lesion_mm3']:.2f}",
            burden,
        ],
    ]
    summary_table = Table(summary_rows, colWidths=[content_width / 6.0] * 6)
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                ("BACKGROUND", (0, 1), (4, 1), colors.HexColor("#f8fafc")),
                ("BACKGROUND", (5, 1), (5, 1), burden_color),
                ("TEXTCOLOR", (5, 1), (5, 1), colors.white),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 1), (-1, 1), 10),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 8))

    # ---- Orthogonal Multiplanar Visualization -------------------------------
    story.append(Paragraph("2. Multiplanar Lesion Overlay (Axial · Coronal · Sagittal)", section_style))
    png_buf = render_orthogonal_figure(input_path, mask_path)
    img_width = content_width
    img_height = img_width * (4.0 / 11.5)
    story.append(RLImage(png_buf, width=img_width, height=img_height))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "Slices are centered on the largest detected WMH component (or volume center if no lesions are detected) "
            "and displayed in neurological RAS+ orientation with 26-connectivity post-processing.",
            body_style,
        )
    )
    story.append(Spacer(1, 8))

    # ---- Lesion Inventory Table --------------------------------------------
    story.append(Paragraph("3. Individual Lesion Inventory (Sorted by Volume)", section_style))
    total_vol = max(float(summary["total_volume_mm3"]), 1e-9)
    lesion_rows = [["Lesion ID", "Voxels", "Volume (mm³)", "Load Share (%)", "Centroid RAS (x, y, z mm)"]]
    if lesions:
        for item in lesions:
            share = (float(item["volume_mm3"]) / total_vol) * 100.0 if summary["total_volume_mm3"] > 0 else 0.0
            cx, cy, cz = item["centroid_mm"]
            lesion_rows.append(
                [
                    f"#{item['id']}",
                    str(item["voxels"]),
                    f"{item['volume_mm3']:.2f}",
                    f"{share:.1f}%",
                    f"({cx:.2f}, {cy:.2f}, {cz:.2f})",
                ]
            )
    else:
        lesion_rows.append(["—", "0", "0.00", "0.0%", "No WMH lesions detected above threshold"])

    lesion_table = Table(
        lesion_rows,
        colWidths=[
            content_width * 0.14,
            content_width * 0.14,
            content_width * 0.18,
            content_width * 0.18,
            content_width * 0.36,
        ],
        repeatRows=1,
    )
    lesion_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("ALIGN", (0, 0), (3, -1), "CENTER"),
                ("ALIGN", (4, 0), (4, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(lesion_table)
    story.append(Spacer(1, 12))

    # ---- Medical Disclaimer ------------------------------------------------
    story.append(
        Paragraph(
            "<b>*Clinical &amp; Research Disclaimer:</b> Indicative burden thresholds "
            "(Low &lt; 1,000 mm³, Moderate 1,000–5,000 mm³, High ≥ 5,000 mm³) are non-validated research strata "
            "and do not replace the Fazekas scale or radiological diagnosis. This software is a research prototype, "
            "NOT a certified medical device (no CE/FDA clearance), and must not be used for standalone clinical decision-making.",
            disclaimer_style,
        )
    )

    doc.build(story)
    return out_path
