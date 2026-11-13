"""3D segmentation networks built from ``monai.networks.nets`` and configured via YAML."""

from __future__ import annotations

import torch
import torch.nn as nn
from monai.networks.nets import SegResNet, UNet


def build_model(model_cfg: dict) -> torch.nn.Module:
    """Instantiate the segmentation network described by ``cfg["model"]``.

    Supported architectures:
      * ``unet``      - residual 3D U-Net (Kerfoot et al., 2018) as implemented in MONAI,
                        followed by a 1x1x1 classification head so the final norm does
                        not bottleneck or zero-centre class logits.
      * ``segresnet`` - encoder/decoder ResNet (Myronenko, 2018), BraTS-winning design.
    """
    name = model_cfg.get("name", "unet").lower()
    in_ch = int(model_cfg.get("in_channels", 1))
    out_ch = int(model_cfg.get("out_channels", 2))

    if name == "unet":
        channels = tuple(model_cfg["channels"])
        norm = ("instance", {"affine": True}) if model_cfg.get("norm", "instance") == "instance" else model_cfg.get("norm", "instance")
        backbone = UNet(
            spatial_dims=3,
            in_channels=in_ch,
            out_channels=channels[0],
            channels=channels,
            strides=tuple(model_cfg["strides"]),
            num_res_units=int(model_cfg.get("num_res_units", 2)),
            norm=norm,
            dropout=float(model_cfg.get("dropout", 0.0)),
        )
        return nn.Sequential(backbone, nn.Conv3d(channels[0], out_ch, kernel_size=1))
    if name == "segresnet":
        return SegResNet(
            spatial_dims=3,
            in_channels=in_ch,
            out_channels=out_ch,
            init_filters=int(model_cfg.get("init_filters", 16)),
            blocks_down=tuple(model_cfg.get("blocks_down", (1, 2, 2, 4))),
            blocks_up=tuple(model_cfg.get("blocks_up", (1, 1, 1))),
            norm=model_cfg.get("norm", "instance"),
            dropout_prob=float(model_cfg.get("dropout", 0.0)),
        )
    raise ValueError(f"Unsupported model '{name}'. Choose 'unet' or 'segresnet'.")


def count_parameters(model: torch.nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick sanity check: python src/model.py
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.utils import load_config

    cfg = load_config(mode="debug")
    net = build_model(cfg["model"])
    x = torch.randn(1, 1, *cfg["run"]["patch_size"])
    with torch.no_grad():
        y = net(x)
    print(f"{cfg['model']['name']}: {count_parameters(net):,} params | input {tuple(x.shape)} -> output {tuple(y.shape)}")
