"""Streamlit dashboard for WMH segmentation and biomarker reporting.

Run with:
    streamlit run app/app.py
or (backward compatible):
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import cc3d
import nibabel as nib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit import runtime

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference_engine import WMHInferenceEngine  # noqa: E402

DATA_DIR = ROOT / "data"
DEFAULT_CKPT = (
    ROOT / "checkpoints" / "best_model_segresnet.pth"
    if (ROOT / "checkpoints" / "best_model_segresnet.pth").exists()
    else ROOT / "checkpoints" / "best_model.pth"
)
LABEL_HINTS = ("label", "labels", "mask", "masks", "wmh", "seg", "segmentation", "pred", "prob", "3dt1", "t1", "t1w")
_LABEL_TOKEN_SET = frozenset(LABEL_HINTS)
CATEGORY_COLORS = {"Low": "#689f38", "Moderate": "#f9a825", "High": "#c62828"}


def _is_excluded_nifti(filename: str) -> bool:
    low = filename.lower()
    stem = low[:-7] if low.endswith(".nii.gz") else (low[:-4] if low.endswith(".nii") else low)
    tokens = {tok for tok in re.split(r"[_\-\s.]+", stem) if tok}
    if tokens & (_LABEL_TOKEN_SET - {"wmh"}):
        return True
    if "wmh" in tokens and "flair" not in tokens:
        return True
    return False


@st.cache_resource(show_spinner="Loading model...")
def load_engine(checkpoint: str, device: str, mtime: float) -> WMHInferenceEngine:
    """Load the inference engine once per (checkpoint, device, file modification time)."""
    del mtime  # used only as cache key
    return WMHInferenceEngine(checkpoint_path=checkpoint, device=device)


# Backward-compatible alias
load_segmenter = load_engine


def list_local_scans() -> list[Path]:
    """FLAIR volumes available under data/ (label, mask, test, and duplicate orig files excluded)."""
    if not DATA_DIR.exists():
        return []
    candidates = [
        p
        for p in sorted(DATA_DIR.rglob("*.nii*"))
        if p.name.endswith((".nii", ".nii.gz"))
        and not _is_excluded_nifti(p.name)
        and (p.name.lower() in ("flair.nii.gz", "flair.nii") or "flair" in p.name.lower())
        and "additional_annotations" not in p.relative_to(DATA_DIR).parts
        and "test" not in p.relative_to(DATA_DIR).parts
    ]
    filtered: list[Path] = []
    for p in candidates:
        if p.parent.name.lower() == "orig" and (p.parent.parent / "pre" / p.name).exists():
            continue
        filtered.append(p)
    return filtered


def find_ground_truth(scan: Path) -> Path | None:
    """Look for a reference label next to the scan (synthetic / WMH Challenge layouts)."""
    for folder in (scan.parent, scan.parent.parent):
        for name in ("label.nii.gz", "wmh.nii.gz"):
            if (folder / name).exists():
                return folder / name
    return None


def to_canonical(volume: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reorient a volume to RAS+ for display and return it with its voxel sizes."""
    img = nib.as_closest_canonical(nib.Nifti1Image(volume, affine))
    return np.asarray(img.dataobj), np.asarray(img.header.get_zooms()[:3], dtype=float)


def dice(a: np.ndarray, b: np.ndarray, valid_mask: np.ndarray | None = None) -> float:
    a_bin = a > 0
    b_bin = (b == 1) if np.any((b != 0) & (b != 1)) else (b > 0)
    if valid_mask is not None:
        a_bin = a_bin & valid_mask
        b_bin = b_bin & valid_mask
    denom = a_bin.sum() + b_bin.sum()
    return float(2 * np.logical_and(a_bin, b_bin).sum() / denom) if denom else 1.0


def nifti_bytes(
    array: np.ndarray,
    affine: np.ndarray,
    reference: nib.Nifti1Image | None = None,
) -> bytes:
    """Serialise a mask to .nii.gz bytes for download, preserving qform/sform spatial headers."""
    if reference is not None:
        header = reference.header.copy()
        header.set_data_dtype(np.uint8)
        img = nib.Nifti1Image(array.astype(np.uint8), reference.affine, header=header)
        img.header.set_slope_inter(1.0, 0.0)
        qform, qcode = reference.get_qform(coded=True)
        sform, scode = reference.get_sform(coded=True)
        if qform is not None:
            img.set_qform(qform, code=int(qcode))
        if sform is not None:
            img.set_sform(sform, code=int(scode))
    else:
        img = nib.Nifti1Image(array.astype(np.uint8), affine)
        img.header.set_xyzt_units(xyz="mm")
        img.set_qform(affine, code=1)
        img.set_sform(affine, code=1)
    with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=True) as tmp:
        nib.save(img, tmp.name)
        return Path(tmp.name).read_bytes()


def slice_figure(
    img2d: np.ndarray,
    mask2d: np.ndarray,
    gt2d: np.ndarray | None,
    spacing: tuple[float, float],
    opacity: float,
    title: str,
    vmin: float,
    vmax: float,
) -> go.Figure:
    """Grayscale MRI slice with semi-transparent lesion overlays (red = prediction, cyan = GT)."""
    base = img2d.T
    fig = go.Figure(
        go.Heatmap(
            z=base,
            colorscale="gray",
            zmin=vmin,
            zmax=vmax,
            showscale=False,
            dx=spacing[0],
            dy=spacing[1],
            hoverinfo="skip",
        )
    )
    if gt2d is not None:
        gt = np.where(gt2d.T > 0, 1.0, np.nan)
        fig.add_trace(
            go.Heatmap(
                z=gt,
                colorscale=[[0, "#00e5ff"], [1, "#00e5ff"]],
                showscale=False,
                opacity=opacity * 0.7,
                dx=spacing[0],
                dy=spacing[1],
                hoverinfo="skip",
            )
        )
    overlay = np.where(mask2d.T > 0, 1.0, np.nan)
    fig.add_trace(
        go.Heatmap(
            z=overlay,
            colorscale=[[0, "#ff1744"], [1, "#ff1744"]],
            showscale=False,
            opacity=opacity,
            dx=spacing[0],
            dy=spacing[1],
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=14)),
        margin=dict(l=0, r=0, t=30, b=0),
        height=380,
        plot_bgcolor="black",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False, constrain="domain"),
        yaxis=dict(visible=False, scaleanchor="x", scaleratio=1),
    )
    return fig


def _run_sidebar() -> tuple[str, str, str, Path | None, int, float, float, bool]:
    st.sidebar.title("🧠 WMH Analyzer")
    st.sidebar.caption("3D T2-FLAIR White Matter Hyperintensity segmentation")

    checkpoint = st.sidebar.text_input("Model checkpoint", value=str(DEFAULT_CKPT))
    device = st.sidebar.selectbox("Device", ["auto", "cuda", "cpu"], index=0)
    source = st.sidebar.radio("Scan source", ["Choose from data/", "Upload .nii.gz"])

    scan_path: Path | None = None
    if source == "Upload .nii.gz":
        uploaded = st.sidebar.file_uploader("FLAIR volume", type=["gz", "nii"])
        if uploaded is not None:
            suffix = ".nii.gz" if uploaded.name.endswith(".gz") else ".nii"
            upload_dir = Path(tempfile.gettempdir()) / "wmh_uploads"
            upload_dir.mkdir(exist_ok=True)
            scan_path = upload_dir / f"upload_{abs(hash(uploaded.name + str(uploaded.size)))}{suffix}"
            scan_path.write_bytes(uploaded.getvalue())
    else:
        scans = list_local_scans()
        if scans:
            choice = st.sidebar.selectbox(
                "Scan", scans, format_func=lambda p: str(p.relative_to(DATA_DIR))
            )
            scan_path = Path(choice)
        else:
            st.sidebar.warning("No scans in data/. Run `python src/generate_dummy_data.py` first.")

    st.sidebar.markdown("---")
    st.sidebar.subheader("Post-processing")
    min_voxels = st.sidebar.slider("Min lesion size (voxels)", 1, 50, 3)
    threshold = st.sidebar.slider("Probability threshold", 0.05, 0.95, 0.45, 0.05)
    opacity = st.sidebar.slider("Overlay opacity", 0.0, 1.0, 0.55, 0.05)
    run = st.sidebar.button(
        "▶ Run analysis", type="primary", width="stretch", disabled=scan_path is None
    )
    return checkpoint, device, source, scan_path, min_voxels, threshold, opacity, run


def _render_results(analysis: dict[str, Any], opacity: float) -> None:
    result = analysis["result"]
    summary = result["summary"]
    lesions = result["lesions"]

    st.caption(
        f"Scan: `{analysis['scan']}` · orientation {analysis['orientation']} · "
        f"voxel {summary['voxel_spacing_mm']} mm · inference {summary['inference_time_sec']} s"
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Lesions", summary["lesion_count"])
    c2.metric(
        "Lesion load",
        f"{summary['total_volume_mm3']:.0f} mm³",
        f"{summary['total_volume_ml']:.2f} mL",
        delta_color="off",
    )
    c3.metric("Mean lesion volume", f"{summary['mean_volume_mm3']:.1f} mm³")
    c4.metric("Largest lesion", f"{summary['largest_lesion_mm3']:.1f} mm³")
    color = CATEGORY_COLORS.get(summary["burden_level"], "#555")
    c5.markdown(
        f"<div style='padding:6px 0'><div style='font-size:0.85rem;opacity:0.7'>Lesion load (indicative)</div>"
        f"<div style='background:{color};color:white;border-radius:8px;padding:8px 12px;font-size:1.4rem;"
        f"font-weight:600;text-align:center;margin-top:4px'>{summary['burden_level']}</div></div>",
        unsafe_allow_html=True,
    )

    a1, a2, a3, a4 = st.columns(4)
    a1.metric(
        "Brain Volume",
        f"{summary.get('brain_volume_ml', 0.0):.1f} mL",
        f"Normalized: {summary.get('normalized_wmh_pct', 0.0):.3f}%",
        delta_color="off",
    )
    a2.metric("Periventricular (PWMH)", f"{summary.get('pwmh_ml', 0.0):.3f} mL")
    a3.metric("Deep (DWMH)", f"{summary.get('dwmh_ml', 0.0):.3f} mL")
    a4.metric(
        "Laterality (L / R)",
        f"{summary.get('left_wmh_ml', 0.0):.2f} / {summary.get('right_wmh_ml', 0.0):.2f} mL",
        f"Asymmetry Index: {summary.get('asymmetry_index', 0.0):+.2f}",
        delta_color="off",
    )

    if analysis["gt"] is not None:
        gt_raw = analysis.get("gt_raw")
        valid_mask = (gt_raw != 2) if gt_raw is not None else None
        st.success(
            f"Reference label found → Dice vs ground truth: **{dice(analysis['mask'], analysis['gt'], valid_mask=valid_mask):.3f}**"
        )

    st.subheader("Multiplanar viewer")
    img_c, zooms = to_canonical(analysis["image"], analysis["affine"])
    mask_c, _ = to_canonical(analysis["mask"].astype(np.uint8), analysis["affine"])
    gt_c = None
    show_gt = False
    if analysis["gt"] is not None:
        show_gt = st.checkbox("Show ground truth (cyan)", value=False)
        if show_gt:
            gt_c, _ = to_canonical(analysis["gt"].astype(np.uint8), analysis["affine"])

    brain = img_c[img_c > 0]
    vmin, vmax = (
        (float(np.percentile(brain, 0.5)), float(np.percentile(brain, 99.5)))
        if brain.size
        else (0.0, 1.0)
    )

    if mask_c.any():
        lbl_c, n_c = cc3d.connected_components(
            np.ascontiguousarray(mask_c > 0, dtype=np.uint8),
            connectivity=26,
            return_N=True,
        )
        if n_c > 0:
            cnts = np.bincount(lbl_c.ravel(), minlength=n_c + 1)[1:]
            coords = np.argwhere(lbl_c == (int(np.argmax(cnts)) + 1))
        else:
            coords = np.argwhere(mask_c > 0)
        mean_c = coords.mean(axis=0)
        diff = (coords - mean_c) * zooms
        nearest = coords[int(np.argmin(np.sum(diff ** 2, axis=1)))]
        centre = nearest.astype(int)
    else:
        centre = np.array(img_c.shape) // 2
    x_dim, y_dim, z_dim = img_c.shape

    col_ax, col_cor, col_sag = st.columns(3)
    with col_ax:
        k = st.slider("Axial slice (I → S)", 0, z_dim - 1, int(centre[2]))
        st.plotly_chart(
            slice_figure(
                img_c[:, :, k],
                mask_c[:, :, k],
                gt_c[:, :, k] if show_gt and gt_c is not None else None,
                (zooms[0], zooms[1]),
                opacity,
                f"Axial {k}",
                vmin,
                vmax,
            ),
            width="stretch",
        )
    with col_cor:
        j = st.slider("Coronal slice (P → A)", 0, y_dim - 1, int(centre[1]))
        st.plotly_chart(
            slice_figure(
                img_c[:, j, :],
                mask_c[:, j, :],
                gt_c[:, j, :] if show_gt and gt_c is not None else None,
                (zooms[0], zooms[2]),
                opacity,
                f"Coronal {j}",
                vmin,
                vmax,
            ),
            width="stretch",
        )
    with col_sag:
        i = st.slider("Sagittal slice (L → R)", 0, x_dim - 1, int(centre[0]))
        st.plotly_chart(
            slice_figure(
                img_c[i, :, :],
                mask_c[i, :, :],
                gt_c[i, :, :] if show_gt and gt_c is not None else None,
                (zooms[1], zooms[2]),
                opacity,
                f"Sagittal {i}",
                vmin,
                vmax,
            ),
            width="stretch",
        )
    st.caption(
        "Display in RAS+ (neurological convention: patient's left on the left of the axial/coronal views). "
        "Red = predicted WMH" + (", cyan = ground truth." if show_gt else ".")
    )

    st.subheader("Lesion inventory")
    if lesions:
        cols = [
            c
            for c in ["id", "location", "hemisphere", "voxels", "volume_mm3", "ventricle_dist_mm", "centroid_mm"]
            if c in lesions[0]
        ]
        df = pd.DataFrame(lesions)[cols]
        t1, t2 = st.columns([3, 2])
        t1.dataframe(df, width="stretch", hide_index=True, height=300)
        fig = px.histogram(
            df,
            x="volume_mm3",
            nbins=min(30, max(5, len(df))),
            title="Lesion volume distribution",
            labels={"volume_mm3": "Volume (mm³)"},
            color_discrete_sequence=["#ff1744"],
        )
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=40, b=0), bargap=0.05)
        t2.plotly_chart(fig, width="stretch")
    else:
        st.write("No lesions detected above the size threshold.")

    d1, d2 = st.columns(2)
    d1.download_button(
        "⬇ Biomarkers (JSON)",
        json.dumps(result, indent=2),
        file_name="wmh_biomarkers.json",
        mime="application/json",
        width="stretch",
    )
    scan_ref = Path(analysis["scan"]) if analysis.get("scan") else None
    ref_nii = nib.load(str(scan_ref)) if (scan_ref is not None and scan_ref.exists()) else None
    d2.download_button(
        "⬇ Lesion mask (.nii.gz)",
        nifti_bytes(analysis["mask"], analysis["affine"], reference=ref_nii),
        file_name="wmh_mask.nii.gz",
        mime="application/gzip",
        width="stretch",
    )


def main() -> None:
    """Render the Streamlit WMH inspection dashboard."""
    st.set_page_config(page_title="WMH Analyzer", page_icon="🧠", layout="wide")

    checkpoint, device, source, scan_path, min_voxels, threshold, opacity, run = _run_sidebar()

    st.title("White Matter Hyperintensity Analysis")
    st.markdown(
        "Automatic **3D segmentation of WMH** on T2-FLAIR MRI and extraction of quantitative "
        "biomarkers (lesion count, lesion load in mm³). WMH are a frequent incidental finding in "
        "patients with **migraine**, particularly migraine with aura."
    )

    if run and scan_path is not None:
        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            st.error(
                f"Checkpoint not found: `{ckpt_path}`. Train a model first with `python src/train.py`."
            )
            st.stop()
        try:
            engine = load_engine(str(ckpt_path), device, ckpt_path.stat().st_mtime)
            with st.spinner("Running sliding-window inference..."):
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_mask = Path(tmpdir) / "mask.nii.gz"
                    result = engine.predict(
                        input_path=scan_path,
                        output_mask_path=tmp_mask,
                        prob_threshold=threshold,
                        min_lesion_voxels=min_voxels,
                    )
                    mask_arr = np.asarray(nib.load(str(tmp_mask)).dataobj, dtype=np.uint8)
        except Exception as exc:  # surface any I/O or model error to the user
            st.exception(exc)
            st.stop()

        nii = nib.load(str(scan_path))
        gt_path = find_ground_truth(scan_path) if source == "Choose from data/" else None
        gt_raw = np.asarray(nib.load(str(gt_path)).dataobj) if gt_path else None
        st.session_state["analysis"] = {
            "scan": str(scan_path),
            "image": np.asarray(nii.get_fdata(dtype=np.float32)),
            "affine": nii.affine,
            "orientation": "".join(nib.aff2axcodes(nii.affine)),
            "mask": mask_arr,
            "result": result,
            "gt_raw": gt_raw,
            "gt": (gt_raw == 1) if gt_raw is not None else None,
        }

    analysis = st.session_state.get("analysis")
    if analysis is None:
        st.info("Select a scan in the sidebar and press **Run analysis**.")
    else:
        _render_results(analysis, opacity)

    with st.expander("Lesion-load stratification & disclaimer"):
        st.markdown(
            "- **Low**: < 1,000 mm³ · **Moderate**: 1,000–5,000 mm³ · **High**: ≥ 5,000 mm³\n\n"
            "These thresholds are **indicative only** and are *not* a validated clinical scale (e.g. they do not "
            "replace the visual Fazekas score).\n\n"
            "⚠️ **Research prototype — not a medical device.** Results must not be used for diagnosis or treatment "
            "decisions and must always be reviewed by a qualified radiologist/neurologist."
        )


render_dashboard = main

if __name__ == "__main__" or runtime.exists():
    main()
