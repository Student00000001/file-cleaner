"""Image discovery, EXIF normalization, timestamp parsing, and safe decoding."""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

from PIL import Image, ImageOps

from .config import SUPPORTED_EXTENSIONS

logger = logging.getLogger(__name__)

_HEIF_REGISTERED = False
_EXIF_IFD_TAG = 0x8769
_TAG_DATETIME_ORIGINAL = 36867
_TAG_DATETIME_DIGITIZED = 36868
_TAG_DATETIME = 306
_TAG_SUBSEC_ORIGINAL = 37521
_TAG_SUBSEC_DIGITIZED = 37522
_IGNORED_DIR_NAMES = frozenset({".file_cleaner", "__pycache__", ".git"})
BACKUP_FOLDER_NAME = "backup"


def find_existing_backup_dir(root_dir: Path) -> Path | None:
    """Return ``<root_dir>/backup`` if a backup folder already exists inside target."""
    candidate = root_dir.resolve() / BACKUP_FOLDER_NAME
    return candidate if candidate.is_dir() else None


def _is_backup_top_dir(part: str) -> bool:
    low = part.lower()
    return low == BACKUP_FOLDER_NAME or low.startswith(f"{BACKUP_FOLDER_NAME}_")


def ensure_heif_support() -> None:
    """Register pillow-heif opener once so .heic files decode via Pillow."""
    global _HEIF_REGISTERED
    if _HEIF_REGISTERED:
        return
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
        _HEIF_REGISTERED = True
    except ImportError as exc:
        raise RuntimeError(
            "HEIC support requires 'pillow-heif'. Install dependencies with "
            "`pip install -e .` or run setup."
        ) from exc


@dataclass(frozen=True)
class ImageMetadata:
    """Normalized metadata for a discovered image file."""

    path: str
    rel_path: str
    ext: str
    size_bytes: int
    mtime_ns: int
    width: int
    height: int
    exif_timestamp: float | None

    @property
    def pixel_count(self) -> int:
        return self.width * self.height


def _parse_exif_datetime(dt_str: str | None, subsec_str: str | None = None) -> float | None:
    """Parse EXIF datetime string into a naive-UTC epoch float for stable delta math."""
    if not dt_str:
        return None
    cleaned = str(dt_str).strip().rstrip("\x00")
    if not cleaned or cleaned == "0000:00:00 00:00:00":
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = datetime.strptime(cleaned, fmt).replace(tzinfo=timezone.utc)
            ts = dt.timestamp()
            if subsec_str:
                digits = "".join(ch for ch in str(subsec_str) if ch.isdigit())
                if digits:
                    ts += float(f"0.{digits[:6]}")
            return ts
        except ValueError:
            continue
    return None


def _extract_exif_timestamp(img: Image.Image) -> float | None:
    """Extract capture timestamp from EXIF IFD (prefers DateTimeOriginal + SubSec)."""
    try:
        exif = img.getexif()
    except Exception:
        return None
    if not exif:
        return None

    exif_ifd = {}
    try:
        exif_ifd = exif.get_ifd(_EXIF_IFD_TAG) or {}
    except Exception:
        exif_ifd = {}

    dt_orig = exif_ifd.get(_TAG_DATETIME_ORIGINAL) or exif.get(_TAG_DATETIME_ORIGINAL)
    sub_orig = exif_ifd.get(_TAG_SUBSEC_ORIGINAL)
    ts = _parse_exif_datetime(dt_orig, sub_orig)
    if ts is not None:
        return ts

    dt_dig = exif_ifd.get(_TAG_DATETIME_DIGITIZED) or exif.get(_TAG_DATETIME_DIGITIZED)
    sub_dig = exif_ifd.get(_TAG_SUBSEC_DIGITIZED)
    ts = _parse_exif_datetime(dt_dig, sub_dig)
    if ts is not None:
        return ts

    return _parse_exif_datetime(exif.get(_TAG_DATETIME))


def _transposed_dimensions(img: Image.Image) -> tuple[int, int]:
    """Return (width, height) after applying EXIF orientation without decoding pixels."""
    width, height = img.size
    try:
        orientation = img.getexif().get(274, 1)
    except Exception:
        orientation = 1
    if orientation in (5, 6, 7, 8):
        return height, width
    return width, height


def discover_image_paths(
    root_dir: Path,
    exclude_dirs: Iterable[Path] = (),
) -> list[Path]:
    """Recursively find supported images (.jpg, .jpeg, .png, .heic) under root_dir."""
    root = root_dir.resolve()
    excluded = {p.resolve() for p in exclude_dirs}
    found: list[Path] = []

    for current in sorted(root.rglob("*")):
        if not current.is_file():
            continue
        if current.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        resolved = current.resolve()
        try:
            rel_parts = resolved.relative_to(root).parts
        except ValueError:
            continue
        if any(part in _IGNORED_DIR_NAMES for part in rel_parts[:-1]):
            continue
        if len(rel_parts) >= 2 and _is_backup_top_dir(rel_parts[0]):
            continue
        if any(ex in resolved.parents or resolved == ex for ex in excluded):
            continue
        found.append(resolved)

    return sorted(found, key=lambda p: p.relative_to(root).as_posix().lower())


def read_image_metadata(path: Path, root_dir: Path) -> ImageMetadata | None:
    """Read dimensions, EXIF timestamp, and file stat without full pixel decode."""
    ensure_heif_support()
    resolved = path.resolve()
    root = root_dir.resolve()
    stat = resolved.stat()
    try:
        with Image.open(resolved) as img:
            width, height = _transposed_dimensions(img)
            exif_ts = _extract_exif_timestamp(img)
    except Exception as exc:
        logger.warning("Skipping unreadable image %s: %s", resolved, exc)
        return None

    return ImageMetadata(
        path=str(resolved),
        rel_path=resolved.relative_to(root).as_posix(),
        ext=resolved.suffix.lower(),
        size_bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        width=width,
        height=height,
        exif_timestamp=exif_ts,
    )


def read_images_metadata_parallel(
    paths: list[Path],
    root_dir: Path,
    *,
    max_workers: int | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> list[ImageMetadata]:
    """Read image metadata concurrently across CPU threads while preserving order."""
    total = len(paths)
    if total == 0:
        return []
    workers = max_workers if max_workers is not None else min(12, max(2, os.cpu_count() or 4))
    if total == 1 or workers <= 1:
        out: list[ImageMetadata] = []
        for idx, p in enumerate(paths, start=1):
            meta = read_image_metadata(p, root_dir)
            if meta is not None:
                out.append(meta)
            if progress is not None:
                progress(idx, total, p.name)
        return out

    results: list[ImageMetadata | None] = [None] * total
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(read_image_metadata, p, root_dir): (idx, p)
            for idx, p in enumerate(paths)
        }
        for fut in as_completed(future_map):
            idx, p = future_map[fut]
            results[idx] = fut.result()
            done += 1
            if progress is not None:
                progress(done, total, p.name)

    return [meta for meta in results if meta is not None]


def load_rgb_image(path: str | Path, max_side: int | None = None) -> Image.Image:
    """Open an image, apply EXIF orientation transpose, convert to RGB, optionally resize."""
    ensure_heif_support()
    with Image.open(path) as img:
        transposed = ImageOps.exif_transpose(img)
        rgb = transposed.convert("RGB")
        if max_side is not None and max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        else:
            rgb.load()
        return rgb
