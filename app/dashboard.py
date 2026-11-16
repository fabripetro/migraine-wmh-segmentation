"""Backward-compatible Streamlit entrypoint delegating to ``app.app``."""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit import runtime

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.app import (  # noqa: E402, F401
    CATEGORY_COLORS,
    DATA_DIR,
    DEFAULT_CKPT,
    LABEL_HINTS,
    dice,
    find_ground_truth,
    list_local_scans,
    load_engine,
    load_segmenter,
    main,
    nifti_bytes,
    render_dashboard,
    slice_figure,
    to_canonical,
)

if __name__ == "__main__" or runtime.exists():
    main()
