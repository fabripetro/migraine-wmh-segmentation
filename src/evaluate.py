"""Official MICCAI 2017 WMH Segmentation Challenge multi-scanner evaluation suite.

Computes the five standard WMH Challenge metrics (Kuijf et al., IEEE TMI 2019)
per scanner / hospital site and overall:
  1. DSC (Dice Similarity Coefficient)
  2. HD95 (95th-percentile surface Hausdorff distance in mm)
  3. AVD (Absolute Volume Difference in %)
  4. Lesion Recall (% of 3D 26-connected ground-truth lesions detected)
  5. Lesion F1 (harmonic mean of lesion-wise precision and recall)

Per the official Challenge protocol, ground-truth voxels with label ``2``
("other pathology", e.g. stroke/infarcts) are masked out from evaluation.

Usage:
    python src/evaluate.py --data_dir data/real/doi-10.34894-aecrsd/test \
        --checkpoint checkpoints/best_model.pth
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cc3d
import nibabel as nib
import numpy as np
import scipy.ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import find_subjects  # noqa: E402
from src.inference_engine import (  # noqa: E402
    WMHInferenceEngine,
    extract_brain_mask,
    filter_wmh_clusters,
    voxel_volume_from_affine,
)
from src.utils import resolve_path  # noqa: E402


def infer_scanner_group(image_path: str | Path, data_dir: str | Path) -> str:
    """Derive the hospital site / scanner cohort label from a subject's path."""
    img_p = Path(image_path).resolve()
    root_p = Path(data_dir).resolve()
    subject_dir = img_p.parent.parent if img_p.parent.name.lower() in ("pre", "orig", "anat") else img_p.parent
    try:
        rel_parts = [p for p in subject_dir.relative_to(root_p).parts if p not in ("training", "test")]
    except ValueError:
        return "default"
    scanner_parts = rel_parts[:-1]
    return "/".join(scanner_parts) if scanner_parts else "default"


def infer_subject_label(image_path: str | Path) -> str:
    """Return a clean subject identifier from the scan path."""
    img_p = Path(image_path)
    if img_p.parent.name.lower() in ("pre", "orig", "anat"):
        return img_p.parent.parent.name
    return img_p.parent.name


def compute_challenge_metrics(
    gt_raw: np.ndarray,
    pred_bin: np.ndarray,
    zooms: tuple[float, float, float] | list[float] | np.ndarray,
) -> dict[str, float | int]:
    """Compute DSC, HD95 (mm), AVD (%), Lesion Recall (%), and Lesion F1 with label-2 masking."""
    gt_arr = np.asarray(gt_raw)
    pred_arr = np.asarray(pred_bin) > 0
    spacing = tuple(float(z) for z in zooms[:3])

    # Mask out label 2 ("other pathology") per MICCAI 2017 WMH Challenge protocol
    gt = gt_arr == 1
    pred = pred_arr & (gt_arr != 2)

    gt_count = int(gt.sum())
    pred_count = int(pred.sum())

    if gt_count == 0 and pred_count == 0:
        dsc = 1.0
        hd95 = 0.0
        avd_pct = 0.0
    elif gt_count == 0 or pred_count == 0:
        dsc = 0.0
        hd95 = float("nan")
        avd_pct = float("nan") if gt_count == 0 else 100.0
    else:
        inter = int(np.logical_and(gt, pred).sum())
        dsc = float((2.0 * inter) / (gt_count + pred_count))
        avd_pct = float(abs(pred_count - gt_count) / gt_count * 100.0)

        surf_g = gt & ~ndi.binary_erosion(gt)
        surf_p = pred & ~ndi.binary_erosion(pred)
        if not np.any(surf_g):
            surf_g = gt
        if not np.any(surf_p):
            surf_p = pred
        d_gp = ndi.distance_transform_edt(~pred, sampling=spacing)[surf_g]
        d_pg = ndi.distance_transform_edt(~gt, sampling=spacing)[surf_p]
        hd95 = float(max(np.percentile(d_gp, 95), np.percentile(d_pg, 95)))

    lg, ng = cc3d.connected_components(np.ascontiguousarray(gt, dtype=np.uint8), connectivity=26, return_N=True)
    lp, np_c = cc3d.connected_components(np.ascontiguousarray(pred, dtype=np.uint8), connectivity=26, return_N=True)

    if ng == 0 and np_c == 0:
        lesion_recall = 1.0
        lesion_f1 = 1.0
    elif ng == 0 or np_c == 0:
        lesion_recall = 1.0 if ng == 0 else 0.0
        lesion_f1 = 0.0
    else:
        tp_g = int(len(np.unique(lg[pred & (lg > 0)])))
        tp_p = int(len(np.unique(lp[gt & (lp > 0)])))
        lesion_recall = tp_g / ng
        lesion_precision = tp_p / np_c
        denom = lesion_recall + lesion_precision
        lesion_f1 = (2.0 * lesion_recall * lesion_precision / denom) if denom > 0 else 0.0

    return {
        "dsc": round(dsc, 4),
        "hd95_mm": round(hd95, 3) if math.isfinite(hd95) else float("nan"),
        "avd_pct": round(avd_pct, 2) if math.isfinite(avd_pct) else float("nan"),
        "lesion_recall_pct": round(lesion_recall * 100.0, 2),
        "lesion_f1": round(lesion_f1, 4),
        "gt_voxels": gt_count,
        "pred_voxels": pred_count,
        "gt_lesions": int(ng),
        "pred_lesions": int(np_c),
    }


def _mean_finite(values: list[float]) -> float | None:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return round(float(np.mean(finite)), 4) if finite else None


def aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute mean summary statistics over a list of per-subject evaluation dicts."""
    return {
        "n_subjects": len(records),
        "dsc": _mean_finite([r["dsc"] for r in records]),
        "hd95_mm": _mean_finite([r["hd95_mm"] for r in records]),
        "avd_pct": _mean_finite([r["avd_pct"] for r in records]),
        "lesion_recall_pct": _mean_finite([r["lesion_recall_pct"] for r in records]),
        "lesion_f1": _mean_finite([r["lesion_f1"] for r in records]),
    }


def format_markdown_table(by_scanner: dict[str, dict[str, Any]], overall: dict[str, Any]) -> str:
    """Format per-scanner and overall benchmark metrics as a Markdown table."""
    lines = [
        "| Scanner / Site | n | DSC | HD95 (mm) | AVD (%) | Lesion Recall (%) | Lesion F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt(val: float | None, decimals: int) -> str:
        return f"{val:.{decimals}f}" if val is not None else "—"

    for scanner, agg in by_scanner.items():
        lines.append(
            f"| `{scanner}` | {agg['n_subjects']} | {_fmt(agg['dsc'], 4)} | "
            f"{_fmt(agg['hd95_mm'], 2)} | {_fmt(agg['avd_pct'], 1)} | "
            f"{_fmt(agg['lesion_recall_pct'], 1)} | {_fmt(agg['lesion_f1'], 4)} |"
        )
    lines.append(
        f"| **Overall Mean** | **{overall['n_subjects']}** | **{_fmt(overall['dsc'], 4)}** | "
        f"**{_fmt(overall['hd95_mm'], 2)}** | **{_fmt(overall['avd_pct'], 1)}** | "
        f"**{_fmt(overall['lesion_recall_pct'], 1)}** | **{_fmt(overall['lesion_f1'], 4)}** |"
    )
    return "\n".join(lines)


def format_threshold_sweep_table(threshold_sweep: dict[str, dict[str, Any]]) -> str:
    """Format threshold sensitivity overall metrics as a Markdown table."""
    lines = [
        "| Threshold | n | DSC | HD95 (mm) | AVD (%) | Lesion Recall (%) | Lesion F1 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt(val: float | None, decimals: int) -> str:
        return f"{val:.{decimals}f}" if val is not None else "—"

    for thr_label, entry in threshold_sweep.items():
        agg = entry["overall"]
        lines.append(
            f"| {thr_label} | {agg['n_subjects']} | {_fmt(agg['dsc'], 4)} | "
            f"{_fmt(agg['hd95_mm'], 2)} | {_fmt(agg['avd_pct'], 1)} | "
            f"{_fmt(agg['lesion_recall_pct'], 1)} | {_fmt(agg['lesion_f1'], 4)} |"
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    default_ckpt = (
        "checkpoints/best_model_segresnet.pth"
        if (ROOT / "checkpoints" / "best_model_segresnet.pth").exists()
        else "checkpoints/best_model.pth"
    )
    p = argparse.ArgumentParser(description="Evaluate trained WMH model across multi-scanner test sets.")
    p.add_argument("--data_dir", type=str, default="data/real/doi-10.34894-aecrsd/test")
    p.add_argument("--checkpoint", type=str, nargs="+", default=[default_ckpt])
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--threshold", type=float, default=0.45)
    p.add_argument(
        "--sweep_thresholds",
        type=float,
        nargs="+",
        default=None,
        help="Optional list of extra probability thresholds evaluated on the same probability maps (no extra GPU pass).",
    )
    p.add_argument("--min_voxels", type=int, default=3)
    p.add_argument("--skull_strip", action="store_true")
    p.add_argument("--tta", action="store_true", help="Enable sagittal flip Test-Time Augmentation")
    p.add_argument("--sw_batch_size", type=int, default=4)
    p.add_argument("--max_per_scanner", type=int, default=None)
    p.add_argument("--output_json", type=str, default="outputs/evaluation_metrics.json")
    p.add_argument("--output_csv", type=str, default="outputs/evaluation_per_subject.csv")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = resolve_path(args.data_dir)
    pairs = find_subjects(data_dir)

    grouped_pairs: dict[str, list[dict[str, str]]] = defaultdict(list)
    for pair in pairs:
        scanner = infer_scanner_group(pair["image"], data_dir)
        grouped_pairs[scanner].append(pair)

    selected_pairs: list[tuple[str, dict[str, str]]] = []
    for scanner in sorted(grouped_pairs):
        items = grouped_pairs[scanner]
        if args.max_per_scanner is not None:
            items = items[: max(1, int(args.max_per_scanner))]
        for item in items:
            selected_pairs.append((scanner, item))

    ckpt_arg = args.checkpoint[0] if len(args.checkpoint) == 1 else args.checkpoint
    engine = WMHInferenceEngine(checkpoint_path=ckpt_arg, device=args.device)
    if args.sw_batch_size is not None:
        sw_bs = max(1, int(args.sw_batch_size))
        for member in engine.members:
            member["cfg"]["run"]["sw_batch_size"] = sw_bs

    connectivity = int(engine.cfg["inference"].get("connectivity", 26))
    raw_min_vox = max(1, int(args.min_voxels))

    sweep_vals: list[float] = []
    sweep_records: dict[float, list[dict[str, Any]]] = {}
    if args.sweep_thresholds:
        sweep_vals = sorted({round(float(t), 4) for t in args.sweep_thresholds if 0.0 < float(t) < 1.0})
        sweep_records = {t: [] for t in sweep_vals}

    records: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    for idx, (scanner, pair) in enumerate(selected_pairs, start=1):
        img_path = Path(pair["image"])
        lbl_path = Path(pair["label"])
        subj_id = infer_subject_label(img_path)

        t0 = time.perf_counter()
        nii = nib.load(str(img_path))
        gt_raw = np.asarray(nib.load(str(lbl_path)).dataobj)
        zooms = nii.header.get_zooms()[:3]
        voxel_vol = voxel_volume_from_affine(nii.affine)

        brain_mask, _ = extract_brain_mask(
            nii=nii,
            input_path=img_path,
            use_hdbet=bool(args.skull_strip),
            device=str(engine.device),
        )
        prob = engine.predict_probability(
            img_path,
            tta=bool(args.tta),
            brain_mask=brain_mask,
            apply_brain_mask=bool(args.skull_strip),
        )
        pred_bin = filter_wmh_clusters(
            prob=prob,
            brain_mask=brain_mask,
            prob_threshold=float(args.threshold),
            min_lesion_voxels=raw_min_vox,
            voxel_vol=voxel_vol,
            connectivity=connectivity,
        ) > 0

        metrics = compute_challenge_metrics(gt_raw=gt_raw, pred_bin=pred_bin, zooms=zooms)
        dt = time.perf_counter() - t0
        record = {
            "scanner": scanner,
            "subject_id": subj_id,
            "image_path": str(img_path),
            "runtime_sec": round(dt, 2),
            **metrics,
        }
        records.append(record)
        for thr in sweep_vals:
            if abs(thr - float(args.threshold)) < 1e-6:
                sw_metrics = metrics
            else:
                sw_pred = (
                    filter_wmh_clusters(
                        prob=prob,
                        brain_mask=brain_mask,
                        prob_threshold=thr,
                        min_lesion_voxels=raw_min_vox,
                        voxel_vol=voxel_vol,
                        connectivity=connectivity,
                    )
                    > 0
                )
                sw_metrics = compute_challenge_metrics(gt_raw=gt_raw, pred_bin=sw_pred, zooms=zooms)
            sweep_records[thr].append({"scanner": scanner, "subject_id": subj_id, **sw_metrics})
        print(
            f"[{idx:3d}/{len(selected_pairs)}] {scanner}/{subj_id} | "
            f"DSC={record['dsc']:.4f} | HD95={record['hd95_mm']:.2f}mm | "
            f"AVD={record['avd_pct']:.1f}% | Recall={record['lesion_recall_pct']:.1f}% | "
            f"F1={record['lesion_f1']:.4f} ({dt:.1f}s)"
        )

    by_scanner: dict[str, dict[str, Any]] = {}
    for scanner in sorted({r["scanner"] for r in records}):
        by_scanner[scanner] = aggregate_records([r for r in records if r["scanner"] == scanner])
    overall = aggregate_records(records)

    print("\n" + format_markdown_table(by_scanner, overall) + "\n")

    threshold_sweep: dict[str, dict[str, Any]] = {}
    if sweep_vals:
        for thr in sweep_vals:
            recs = sweep_records[thr]
            sw_by_scanner = {
                sc: aggregate_records([r for r in recs if r["scanner"] == sc])
                for sc in sorted({r["scanner"] for r in recs})
            }
            threshold_sweep[f"{thr:.2f}"] = {
                "overall": aggregate_records(recs),
                "by_scanner": sw_by_scanner,
            }
        print("Threshold Sensitivity Analysis (same probability maps):\n")
        print(format_threshold_sweep_table(threshold_sweep) + "\n")

    out_csv = resolve_path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "scanner",
        "subject_id",
        "dsc",
        "hd95_mm",
        "avd_pct",
        "lesion_recall_pct",
        "lesion_f1",
        "gt_voxels",
        "pred_voxels",
        "gt_lesions",
        "pred_lesions",
        "runtime_sec",
        "image_path",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(rec)

    out_json = resolve_path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "data_dir": str(data_dir),
        "checkpoint": {
            "path": ", ".join(m["path"].name for m in engine.members),
            "sha256": engine.checkpoint_sha256,
            "model": engine.checkpoint_info["model"],
            "epoch": engine.checkpoint_info["epoch"],
        },
        "params": {
            "prob_threshold": float(args.threshold),
            "min_lesion_voxels": int(args.min_voxels),
            "skull_strip": bool(args.skull_strip),
            "tta": bool(args.tta),
            "max_per_scanner": args.max_per_scanner,
            "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        },
        "overall": overall,
        "by_scanner": by_scanner,
        "per_subject": [
            {
                k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                for k, v in rec.items()
            }
            for rec in records
        ],
    }
    if sweep_vals:
        payload["threshold_sweep"] = threshold_sweep
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved JSON: {out_json}\nSaved CSV : {out_csv}")


if __name__ == "__main__":
    main()
