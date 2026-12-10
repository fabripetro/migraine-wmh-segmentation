"""Download and verify pre-trained NeuroWMH 3D SegResNet weights.

Usage:
    python src/download_weights.py
    python src/download_weights.py --verify-only
    python src/download_weights.py --url https://example.org/best_model_segresnet.pth --no-verify
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_FILENAME = "best_model_segresnet.pth"
DEFAULT_DEST = ROOT / "checkpoints" / DEFAULT_FILENAME
DEFAULT_URL = os.environ.get(
    "WMH_WEIGHTS_URL",
    "https://github.com/fabripetro/migraine-wmh-segmentation/releases/latest/download/best_model_segresnet.pth",
)
EXPECTED_SHA256 = "b65b04b63def7dd93d39911d43aa15521a382cc83d3e4d5e71e6848722e806e4"


def compute_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint(path: Path, expected_sha256: str) -> bool:
    """Verify that ``path`` exists and matches ``expected_sha256``."""
    if not path.is_file():
        print(f"[ERROR] Checkpoint not found: {path}", file=sys.stderr)
        return False
    actual = compute_sha256(path)
    if actual.lower() != expected_sha256.lower():
        print(
            f"[ERROR] SHA-256 mismatch for {path}\n"
            f"  expected: {expected_sha256}\n"
            f"  actual  : {actual}",
            file=sys.stderr,
        )
        return False
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"[OK] Verified {path} ({size_mb:.1f} MB) · SHA-256: {actual}")
    return True


def download_file(url: str, dest: Path, timeout: int = 60) -> None:
    """Stream ``url`` atomically to ``dest`` via a temporary ``.part`` file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "NeuroWMH-Downloader/1.0"})

    print(f"Downloading {url}")
    print(f"Target path: {dest}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as out:
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else None
            downloaded = 0
            chunk_size = 1024 * 256
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total_bytes:
                    pct = (downloaded / total_bytes) * 100.0
                    mb_done = downloaded / (1024 * 1024)
                    mb_tot = total_bytes / (1024 * 1024)
                    print(f"\r  Progress: {pct:5.1f}% ({mb_done:.1f} / {mb_tot:.1f} MB)", end="", flush=True)
                else:
                    mb_done = downloaded / (1024 * 1024)
                    print(f"\r  Downloaded: {mb_done:.1f} MB", end="", flush=True)
        print()
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify pre-trained NeuroWMH 3D SegResNet weights."
    )
    parser.add_argument("--url", type=str, default=DEFAULT_URL, help="Download URL (or set WMH_WEIGHTS_URL)")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="Destination checkpoint path")
    parser.add_argument("--sha256", type=str, default=EXPECTED_SHA256, help="Expected SHA-256 checksum")
    parser.add_argument("--force", action="store_true", help="Re-download even if destination exists")
    parser.add_argument("--verify-only", action="store_true", help="Only verify an existing local checkpoint")
    parser.add_argument("--no-verify", action="store_true", help="Skip SHA-256 verification (for custom weights)")
    args = parser.parse_args(argv)

    dest = args.dest.resolve()

    if args.verify_only:
        return 0 if verify_checkpoint(dest, args.sha256) else 1

    if dest.exists() and not args.force:
        if args.no_verify:
            print(f"[OK] Checkpoint already exists at {dest} (use --force to overwrite).")
            return 0
        if verify_checkpoint(dest, args.sha256):
            print("Checkpoint is already present and verified. Use --force to re-download.")
            return 0
        print("Existing checkpoint failed checksum; re-downloading...", file=sys.stderr)

    try:
        download_file(args.url, dest)
    except urllib.error.HTTPError as exc:
        print(
            f"[ERROR] HTTP {exc.code} downloading weights from {args.url}\n"
            "If the GitHub Release asset has not been published yet, pass a mirror with --url <URL> "
            "or train weights locally with `python src/train.py`.",
            file=sys.stderr,
        )
        return 1
    except urllib.error.URLError as exc:
        print(f"[ERROR] Network error downloading weights: {exc.reason}", file=sys.stderr)
        return 1

    if args.no_verify:
        actual = compute_sha256(dest)
        print(f"[OK] Saved to {dest} · SHA-256: {actual}")
        return 0

    if not verify_checkpoint(dest, args.sha256):
        dest.unlink(missing_ok=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
