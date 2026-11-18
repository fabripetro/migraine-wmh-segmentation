"""Shared helpers: configuration loading, reproducibility, device selection, logging."""

from __future__ import annotations

import copy
import logging
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(config_path: str | Path | None = None, mode: str | None = None) -> dict[str, Any]:
    """Load the YAML configuration and (optionally) merge an execution mode.

    The selected mode (``debug`` / ``full``) is flattened into ``cfg["run"]`` so
    that downstream code can read ``cfg["run"]["patch_size"]`` regardless of the
    profile in use. ``training.epochs`` is overridden by the mode value.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    cfg = copy.deepcopy(cfg)
    if mode is not None:
        if mode not in cfg.get("modes", {}):
            raise ValueError(f"Unknown mode '{mode}'. Available: {list(cfg.get('modes', {}))}")
        run_cfg = dict(cfg["modes"][mode])
        run_cfg["mode"] = mode
        cfg["run"] = run_cfg
        if "epochs" in run_cfg:
            cfg["training"]["epochs"] = run_cfg["epochs"]
        for model_key in ("channels", "init_filters"):
            if model_key in run_cfg:
                cfg["model"][model_key] = run_cfg[model_key]
    return cfg


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the project root when it is not absolute."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, PyTorch and MONAI for reproducible experiments."""
    from monai.utils import set_determinism

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_determinism(seed=seed)


def get_device(preferred: str | None = None) -> torch.device:
    """Return the requested device, falling back to CPU when CUDA is unavailable."""
    if preferred and preferred != "auto":
        if preferred.startswith("cuda") and not torch.cuda.is_available():
            logging.getLogger(__name__).warning("CUDA requested but not available: using CPU.")
            return torch.device("cpu")
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_logging(log_file: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Configure root logging to stdout and, optionally, to a file."""
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, mode="a", encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )
    return logging.getLogger("wmh")
