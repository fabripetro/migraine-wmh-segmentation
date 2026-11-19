"""Train a 3D WMH segmentation network on T2-FLAIR volumes.

Examples:
    # Local GPU with 4 GB VRAM (GTX 1050): 64^3 patches + AMP
    python src/train.py --data_dir data/synthetic --mode debug

    # Quick smoke test
    python src/train.py --data_dir data/synthetic --epochs 2 --mode debug

    # Google Colab: 96^3 patches on the WMH Segmentation Challenge data
    python src/train.py --mode full --data_dir /content/WMH \
        --image_glob "**/pre/FLAIR.nii.gz" --label_name wmh.nii.gz
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch
from monai.data import decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceFocalLoss
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import get_dataloaders  # noqa: E402
from src.model import build_model, count_parameters  # noqa: E402
from src.utils import get_device, load_config, resolve_path, set_seed, setup_logging  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a 3D UNet/SegResNet for WMH segmentation.")
    p.add_argument("--config", type=str, default=str(ROOT / "configs" / "config.yaml"))
    p.add_argument("--mode", type=str, choices=["debug", "full"], default="debug")
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--image_glob", type=str, default=None)
    p.add_argument("--label_name", type=str, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--model", type=str, choices=["unet", "segresnet"], default=None)
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--cache_rate", type=float, default=None)
    p.add_argument("--val_interval", type=int, default=None)
    p.add_argument("--device", type=str, default="auto", help="'auto', 'cuda', 'cuda:0' or 'cpu'")
    p.add_argument("--no_amp", action="store_true", help="Disable mixed precision")
    p.add_argument("--resume", type=str, default=None, help="Checkpoint to resume from")
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def apply_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    """Merge CLI overrides into the configuration dictionary."""
    overrides = {
        ("data", "data_dir"): args.data_dir,
        ("data", "image_glob"): args.image_glob,
        ("data", "label_name"): args.label_name,
        ("data", "num_workers"): args.num_workers,
        ("data", "cache_rate"): args.cache_rate,
        ("training", "epochs"): args.epochs,
        ("training", "learning_rate"): args.lr,
        ("training", "output_dir"): args.output_dir,
        ("training", "val_interval"): args.val_interval,
        ("run", "batch_size"): args.batch_size,
        ("model", "name"): args.model,
    }
    for (section, key), value in overrides.items():
        if value is not None:
            cfg[section][key] = value
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.no_amp:
        cfg["training"]["amp"] = False
    cfg["data"]["data_dir"] = str(resolve_path(cfg["data"]["data_dir"]))
    cfg["training"]["output_dir"] = str(resolve_path(cfg["training"]["output_dir"]))
    return cfg


def train_one_epoch(
    model, loader, optimizer, loss_fn, scaler, device, use_amp, epoch, n_epochs,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> float:
    """Run one training epoch and return the mean loss."""
    model.train()
    epoch_loss, steps = 0.0, 0
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{n_epochs} [train]", leave=False, dynamic_ncols=True)
    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        ignore_mask = batch.get("ignore_mask")
        if ignore_mask is not None:
            ignore_mask = ignore_mask.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(images)
        # Compute ignore-mask clamping and DiceFocalLoss in float32 outside autocast.
        logits_fp32 = logits.float()
        if ignore_mask is not None and bool((ignore_mask > 0).any()):
            valid = (ignore_mask <= 0)
            clamp_vals = torch.full_like(logits_fp32, -12.0)
            clamp_vals[:, 0] = 12.0
            logits_for_loss = torch.where(valid.expand_as(logits_fp32), logits_fp32, clamp_vals)
        else:
            logits_for_loss = logits_fp32
        loss = loss_fn(logits_for_loss, labels)
        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            continue
        # GradScaler is enabled only when float16 is used; no-op for bfloat16/float32.
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        scaler.step(optimizer)
        scaler.update()
        epoch_loss += loss.item()
        steps += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    return epoch_loss / max(steps, 1)


@torch.no_grad()
def validate(
    model, loader, device, use_amp, roi_size, sw_batch_size, overlap, sw_mode, n_classes,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> float:
    """Whole-volume validation with sliding-window inference; returns the mean lesion Dice."""
    model.eval()
    dice_metric = DiceMetric(include_background=False, reduction="mean", ignore_empty=False)
    post_pred = AsDiscrete(argmax=True, to_onehot=n_classes)
    post_label = AsDiscrete(to_onehot=n_classes)
    for batch in tqdm(loader, desc="          [val]", leave=False, dynamic_ncols=True):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = sliding_window_inference(
                images, roi_size, sw_batch_size, model, overlap=overlap, mode=sw_mode
            )
        preds = [post_pred(p) for p in decollate_batch(logits.float())]
        gts = [post_label(g) for g in decollate_batch(labels)]
        ignore_mask = batch.get("ignore_mask")
        if ignore_mask is not None:
            valid_list = [(im <= 0).to(logits.device) for im in decollate_batch(ignore_mask)]
            preds = [p * v for p, v in zip(preds, valid_list)]
            gts = [g * v for g, v in zip(gts, valid_list)]
        dice_metric(y_pred=preds, y=gts)
    score = dice_metric.aggregate().item()
    dice_metric.reset()
    return score


def main() -> None:
    args = parse_args()
    cfg = apply_overrides(load_config(args.config, mode=args.mode), args)
    out_dir = Path(cfg["training"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(out_dir / "train.log")
    set_seed(cfg["seed"])

    device = get_device(args.device)
    amp_requested = bool(cfg["training"]["amp"]) and device.type == "cuda"
    if amp_requested and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        use_amp = True
    else:
        # Avoid float16 overflow in wide 3D InstanceNorm layers; use full float32 when bf16 is unavailable.
        amp_dtype = torch.float32
        use_amp = False
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        logger.info("GPU: %s (%.1f GB)", torch.cuda.get_device_name(device),
                    torch.cuda.get_device_properties(device).total_memory / 1024**3)
    logger.info("Mode=%s | device=%s | AMP=%s (%s) | patch=%s | batch=%d x %d patches",
                cfg["run"]["mode"], device, use_amp, amp_dtype, cfg["run"]["patch_size"],
                cfg["run"]["batch_size"], cfg["run"]["num_samples"])

    # ---- Data ----------------------------------------------------------------
    train_loader, val_loader, train_items, val_items = get_dataloaders(cfg)

    # ---- Model / loss / optimiser -------------------------------------------
    model = build_model(cfg["model"]).to(device)
    logger.info("Model: %s with %s trainable parameters", cfg["model"]["name"], f"{count_parameters(model):,}")

    tcfg = cfg["training"]
    loss_fn = DiceFocalLoss(
        to_onehot_y=True,
        softmax=True,
        include_background=tcfg["include_background"],
        squared_pred=bool(tcfg.get("squared_pred", True)),
        lambda_dice=tcfg["lambda_dice"],
        lambda_focal=tcfg["lambda_focal"],
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"])
    n_epochs = int(tcfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(device.type, enabled=False)

    start_epoch, best_dice, best_epoch = 1, -1.0, 0
    if args.resume:
        ckpt = torch.load(resolve_path(args.resume), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if scheduler.T_max != n_epochs:
                scheduler.T_max = n_epochs
                t = min(max(scheduler.last_epoch, 0), n_epochs)
                for pg, base_lr in zip(optimizer.param_groups, scheduler.base_lrs):
                    pg["lr"] = scheduler.eta_min + (base_lr - scheduler.eta_min) * (
                        1.0 + math.cos(math.pi * t / max(n_epochs, 1))
                    ) / 2.0
                scheduler._last_lr = [pg["lr"] for pg in optimizer.param_groups]
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_dice = float(ckpt.get("best_dice", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        logger.info("Resumed from %s (epoch %d, best Dice %.4f)", args.resume, start_epoch - 1, best_dice)
        if start_epoch > n_epochs:
            logger.warning("Checkpoint already reached epoch %d >= target epochs (%d).", start_epoch - 1, n_epochs)

    # ---- Bookkeeping ---------------------------------------------------------
    with open(out_dir / "split.json", "w", encoding="utf-8") as fh:
        json.dump({"train": train_items, "val": val_items}, fh, indent=2)
    log_csv = out_dir / "training_log.csv"
    write_header = not log_csv.exists() or start_epoch == 1
    csv_fh = open(log_csv, "w" if start_epoch == 1 else "a", newline="", encoding="utf-8")
    writer = csv.writer(csv_fh)
    if write_header:
        writer.writerow(["epoch", "train_loss", "val_dice", "lr", "epoch_time_s", "peak_vram_mb"])

    def checkpoint_payload(epoch: int, val_dice: float) -> dict:
        return {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_dice": best_dice,
            "best_epoch": best_epoch,
            "val_dice": val_dice,
            "config": cfg,  # everything needed to rebuild the model at inference time
        }

    # ---- Training loop -------------------------------------------------------
    roi = tuple(cfg["run"]["patch_size"])
    icfg = cfg["inference"]
    history = []
    t_total = time.time()
    for epoch in range(start_epoch, n_epochs + 1):
        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_loss = train_one_epoch(
            model, train_loader, optimizer, loss_fn, scaler, device, use_amp, epoch, n_epochs, amp_dtype=amp_dtype
        )
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        val_dice = float("nan")
        if epoch % int(tcfg["val_interval"]) == 0 or epoch == n_epochs:
            val_dice = validate(
                model, val_loader, device, use_amp, roi, cfg["run"]["sw_batch_size"],
                icfg["sw_overlap"], icfg["sw_mode"], cfg["model"]["out_channels"], amp_dtype=amp_dtype
            )
            if val_dice > best_dice:
                best_dice, best_epoch = val_dice, epoch
                torch.save(checkpoint_payload(epoch, val_dice), out_dir / "best_model.pth")
                logger.info("  New best model saved (Dice %.4f) -> %s", best_dice, out_dir / "best_model.pth")

        torch.save(checkpoint_payload(epoch, val_dice), out_dir / "last_model.pth")
        peak_mb = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0
        dt = time.time() - t0
        writer.writerow([epoch, f"{train_loss:.5f}", f"{val_dice:.5f}", f"{lr:.2e}", f"{dt:.1f}", f"{peak_mb:.0f}"])
        csv_fh.flush()
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_dice": None if math.isnan(val_dice) else val_dice, "lr": lr})
        logger.info("Epoch %3d/%d | loss %.4f | val Dice %.4f | best %.4f (ep %d) | lr %.2e | %.1fs | VRAM %.0f MB",
                    epoch, n_epochs, train_loss, val_dice, best_dice, best_epoch, lr, dt, peak_mb)

    csv_fh.close()
    summary = {
        "best_val_dice": best_dice,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "total_time_min": round((time.time() - t_total) / 60, 2),
        "mode": cfg["run"]["mode"],
        "device": str(device),
        "amp": use_amp,
        "history": history,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("Training finished in %.1f min. Best val Dice %.4f at epoch %d.",
                summary["total_time_min"], best_dice, best_epoch)


if __name__ == "__main__":
    main()
