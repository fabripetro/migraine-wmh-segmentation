"""Clinical-quantitative PDF report generator with 3-plane orthogonal MRI figures and FAIR provenance."""

from __future__ import annotations

import io
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

# Ensure matplotlib always has a writable config/cache directory in containers/sandboxes.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cc3d
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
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


def _select_focus_indices(
    mask_c: np.ndarray,
    zooms: tuple[float, float, float] | np.ndarray | None = None,
) -> tuple[int, int, int]:
    """Choose representative RAS voxel coordinates (x, y, z) on the largest lesion."""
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

    mean_coord = coords.mean(axis=0)
    diff = coords - mean_coord
    if zooms is not None:
        diff = diff * np.asarray(zooms, dtype=np.float64)
    nearest = coords[int(np.argmin(np.sum(diff ** 2, axis=1)))]
    cx = int(np.clip(nearest[0], 0, mask_c.shape[0] - 1))
    cy = int(np.clip(nearest[1], 0, mask_c.shape[1] - 1))
    cz = int(np.clip(nearest[2], 0, mask_c.shape[2] - 1))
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
    if img_c.ndim > 3:
        img_c = np.squeeze(img_c)[..., 0] if np.squeeze(img_c).ndim > 3 else np.squeeze(img_c)
    mask_c = np.asarray(mask_can.dataobj) > 0
    if mask_c.ndim > 3:
        mask_c = np.squeeze(mask_c)[..., 0] if np.squeeze(mask_c).ndim > 3 else np.squeeze(mask_c)
    zooms = np.asarray(img_can.header.get_zooms()[:3], dtype=np.float64)

    brain = img_c[img_c > 0]
    if brain.size:
        vmin = float(np.percentile(brain, 0.5))
        vmax = float(np.percentile(brain, 99.5))
        if vmax <= vmin:
            vmax = vmin + 1.0
    else:
        vmin, vmax = 0.0, 1.0

    cx, cy, cz = _select_focus_indices(mask_c, zooms=zooms)
    lesion_cmap = ListedColormap([[1.0, 0.09, 0.27, 0.68]])

    planes = [
        ("Axial (I → S)", img_c[:, :, cz].T, mask_c[:, :, cz].T, zooms[1] / max(zooms[0], 1e-3), (cx, cy), f"z={cz}"),
        ("Coronal (P → A)", img_c[:, cy, :].T, mask_c[:, cy, :].T, zooms[2] / max(zooms[0], 1e-3), (cx, cz), f"y={cy}"),
        ("Sagittal (L → R)", img_c[cx, :, :].T, mask_c[cx, :, :].T, zooms[2] / max(zooms[1], 1e-3), (cy, cz), f"x={cx}"),
    ]

    fig = Figure(figsize=(11.5, 4.0), dpi=200, facecolor="#09090b")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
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
        ax.axvline(cross[0], color="#06b6d4", linestyle="--", linewidth=0.65, alpha=0.6)
        ax.axhline(cross[1], color="#06b6d4", linestyle="--", linewidth=0.65, alpha=0.6)
        ax.set_title(f"{title}  [{coord_lbl}]", color="#f4f4f5", fontsize=10, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#27272a")
            spine.set_linewidth(0.8)

    fig.suptitle(
        "Multiplanar T2-FLAIR + Approved WMH Overlay (RAS+ Convention · Red = WMH)",
        color="#d4d4d8",
        fontsize=10.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor=fig.get_facecolor())
    fig.clear()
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
    """Create a quantitative neuroimaging PDF report with compartmentalization, views, and FAIR provenance."""
    out_path = Path(output_pdf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    params = params or {}

    summary = result["summary"]
    all_lesions = result.get("lesions", [])
    active_lesions = [item for item in all_lesions if item.get("approved", True)]
    excluded_count = len(all_lesions) - len(active_lesions)
    provenance = result.get("provenance") or {}
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=16.5,
        leading=20,
        textColor=colors.HexColor("#09090b"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor("#52525b"),
        spaceAfter=9,
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=11.5,
        leading=14,
        textColor=colors.HexColor("#09090b"),
        spaceBefore=9,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "BodyTextSmall",
        parent=styles["Normal"],
        fontSize=8.2,
        leading=11.5,
        textColor=colors.HexColor("#3f3f46"),
    )
    provenance_style = ParagraphStyle(
        "ProvenanceBox",
        parent=styles["Normal"],
        fontSize=7.6,
        leading=10.5,
        textColor=colors.HexColor("#27272a"),
        backColor=colors.HexColor("#f4f4f5"),
        borderColor=colors.HexColor("#d4d4d8"),
        borderWidth=0.6,
        borderPadding=6,
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=7.8,
        leading=10.5,
        textColor=colors.HexColor("#7f1d1d"),
        backColor=colors.HexColor("#fef2f2"),
        borderColor=colors.HexColor("#fecaca"),
        borderWidth=0.6,
        borderPadding=6,
    )

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=13 * mm,
        bottomMargin=13 * mm,
        title=f"NeuroWMH Quantitative Report - {job_id[:8]}",
        author="NeuroWMH Research Pipeline",
    )
    content_width = A4[0] - 28 * mm

    story: list[Any] = []
    story.append(Paragraph("NeuroWMH Quantitative Neuroradiology Report", title_style))
    story.append(
        Paragraph(
            f"3D T2-FLAIR White Matter Hyperintensity Volumetry &amp; Anatomical Compartmentalization · "
            f"Job: <b>{xml_escape(job_id[:12])}</b> · Generated: {timestamp_utc}",
            subtitle_style,
        )
    )

    # ---- Metadata Bar -------------------------------------------------------
    spacing_str = " × ".join(f"{v:.2f}" for v in summary["voxel_spacing_mm"]) + " mm"
    orig_name = str(params.get("filename") or Path(input_path).name)
    prob_thr = provenance.get("prob_threshold", params.get("prob_threshold", 0.45))
    min_vox = provenance.get("min_lesion_voxels", params.get("min_lesion_voxels", 3))
    strip_flag = bool(summary.get("skull_strip", params.get("skull_strip", False)))
    strip_method = str(summary.get("skull_strip_method", "morphological"))
    if strip_flag:
        strip_display = "HD-BET (hd-bet)" if strip_method == "hd-bet" else f"Enabled ({strip_method})"
    else:
        strip_display = f"Disabled ({strip_method} brain mask)"

    meta_rows = [
        ["Input Volume", Paragraph(xml_escape(orig_name), body_style), "Voxel Spacing", spacing_str],
        ["Prob. Threshold", f"{float(prob_thr):.2f}", "Min Lesion Size", f"{int(min_vox)} voxels"],
        ["Skull-Stripping", strip_display, "Runtime", f"{summary['inference_time_sec']:.3f} s"],
    ]
    meta_table = Table(
        meta_rows,
        colWidths=[content_width * 0.19, content_width * 0.31, content_width * 0.21, content_width * 0.29],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f4f4f5")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f4f4f5")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#18181b")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d4d4d8")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 6))

    # ---- Summary Biomarkers & Anatomical Distribution -----------------------
    story.append(Paragraph("1. Quantitative &amp; Anatomical Biomarker Summary", section_style))
    burden = str(summary["burden_level"])
    burden_color = _BURDEN_HEX.get(burden, colors.HexColor("#52525b"))

    summary_rows = [
        ["Lesion Count", "Total WMH (mm³ / mL)", "Brain Vol (mL)", "Normalized WMH (%)", "Largest (mm³)", "Burden Level*"],
        [
            str(summary["lesion_count"]),
            f"{summary['total_volume_mm3']:.1f} / {summary['total_volume_ml']:.3f}",
            f"{summary.get('brain_volume_ml', 0.0):.1f}",
            f"{summary.get('normalized_wmh_pct', 0.0):.4f}%",
            f"{summary['largest_lesion_mm3']:.1f}",
            burden,
        ],
    ]
    summary_table = Table(summary_rows, colWidths=[content_width / 6.0] * 6)
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111114")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.0),
                ("BACKGROUND", (0, 1), (4, 1), colors.HexColor("#fafafa")),
                ("BACKGROUND", (5, 1), (5, 1), burden_color),
                ("TEXTCOLOR", (5, 1), (5, 1), colors.white),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 1), (-1, 1), 9.2),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d4d4d8")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 5))

    anat_rows = [
        ["Periventricular (PWMH)", "Deep (DWMH)", "Left Hemisphere", "Right Hemisphere", "Asymmetry Index"],
        [
            f"{summary.get('pwmh_ml', 0.0):.4f} mL",
            f"{summary.get('dwmh_ml', 0.0):.4f} mL",
            f"{summary.get('left_wmh_ml', 0.0):.4f} mL",
            f"{summary.get('right_wmh_ml', 0.0):.4f} mL",
            f"{summary.get('asymmetry_index', 0.0):+.4f}",
        ],
    ]
    anat_table = Table(anat_rows, colWidths=[content_width / 5.0] * 5)
    anat_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#27272a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.0),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#f4f4f5")),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 1), (-1, 1), 8.8),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d4d4d8")),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    story.append(anat_table)
    story.append(Spacer(1, 7))

    # ---- Orthogonal Multiplanar Visualization -------------------------------
    story.append(Paragraph("2. Multiplanar Lesion Overlay (Axial · Coronal · Sagittal)", section_style))
    png_buf = render_orthogonal_figure(input_path, mask_path)
    img_width = content_width
    img_height = img_width * (4.0 / 11.5)
    story.append(RLImage(png_buf, width=img_width, height=img_height))
    story.append(Spacer(1, 3))
    qc_note = f" ({excluded_count} lesion(s) excluded via Human-in-the-Loop QC)" if excluded_count else ""
    story.append(
        Paragraph(
            f"Slices centered on the largest approved WMH component in RAS+ orientation{qc_note}. "
            "PWMH defined as ≤ 10 mm from lateral ventricles; DWMH > 10 mm.",
            body_style,
        )
    )
    story.append(Spacer(1, 6))

    # ---- Lesion Inventory Table --------------------------------------------
    story.append(Paragraph("3. Individual Lesion Inventory (Approved Lesions)", section_style))
    total_vol = max(float(summary["total_volume_mm3"]), 1e-9)
    lesion_rows = [["ID", "Location", "Hemisphere", "Voxels", "Volume (mm³)", "Share (%)", "Centroid RAS (x, y, z mm)"]]
    if active_lesions:
        for item in active_lesions:
            share = (float(item["volume_mm3"]) / total_vol) * 100.0 if summary["total_volume_mm3"] > 0 else 0.0
            cx, cy, cz = item["centroid_mm"]
            lesion_rows.append(
                [
                    f"#{item['id']}",
                    str(item.get("location", "DWMH")),
                    str(item.get("hemisphere", "Midline")),
                    str(item["voxels"]),
                    f"{item['volume_mm3']:.2f}",
                    f"{share:.1f}%",
                    f"({cx:.2f}, {cy:.2f}, {cz:.2f})",
                ]
            )
    else:
        lesion_rows.append(["—", "—", "—", "0", "0.00", "0.0%", "No approved WMH lesions"])

    lesion_table = Table(
        lesion_rows,
        colWidths=[
            content_width * 0.08,
            content_width * 0.12,
            content_width * 0.14,
            content_width * 0.10,
            content_width * 0.15,
            content_width * 0.11,
            content_width * 0.30,
        ],
        repeatRows=1,
    )
    lesion_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#18181b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.9),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f4f5")]),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d4d4d8")),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    story.append(lesion_table)
    story.append(Spacer(1, 9))

    # ---- FAIR Provenance Footer & Disclaimer -------------------------------
    ckpt_name = xml_escape(str(provenance.get("checkpoint_path", "best_model.pth")))
    ckpt_sha = xml_escape(str(provenance.get("checkpoint_sha256", "unknown")))
    model_arch = xml_escape(str(provenance.get("model_architecture", "unet")))
    strip_method_esc = xml_escape(strip_method)
    tta_flag = bool(provenance.get("tta", params.get("tta", False)))
    qc_flag = bool(provenance.get("qc_filtered", False))
    story.append(
        Paragraph(
            f"<b>FAIR Reproducibility &amp; Provenance:</b> "
            f"Checkpoint={ckpt_name} | "
            f"SHA-256=<font name='Courier'>{ckpt_sha}</font> | "
            f"Model={model_arch} | "
            f"prob_threshold={float(prob_thr):.2f} | min_lesion_voxels={int(min_vox)} | "
            f"voxel_spacing_mm={summary['voxel_spacing_mm']} | skull_strip={bool(strip_flag)} ({strip_method_esc}) | "
            f"tta={tta_flag} | qc_filtered={qc_flag}",
            provenance_style,
        )
    )
    story.append(Spacer(1, 5))
    story.append(
        Paragraph(
            "<b>*Research Disclaimer:</b> Indicative burden thresholds (Low &lt; 1,000 mm³, Moderate 1,000–5,000 mm³, "
            "High ≥ 5,000 mm³) are non-validated research strata and do not replace the Fazekas scale. "
            "This software is a research prototype, NOT a certified medical device, and must not be used for standalone diagnosis.",
            disclaimer_style,
        )
    )

    doc.build(story)
    return out_path
