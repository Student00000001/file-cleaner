"""Full target-folder backup inside ``<target>/backup`` with verification."""

from __future__ import annotations

import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

_IGNORED_BACKUP_DIRS = frozenset({".file_cleaner"})
BACKUP_FOLDER_NAME = "backup"


@dataclass(frozen=True)
class BackupResult:
    """Summary of a completed and verified folder backup."""

    backup_dir: Path
    file_count: int
    total_bytes: int
    created_at: str
    used_alternate_name: bool = False


def _is_auto_backup_top_dir(name: str) -> bool:
    low = name.lower()
    return low == BACKUP_FOLDER_NAME or low.startswith(f"{BACKUP_FOLDER_NAME}_")


def _should_skip(rel: Path, is_dir: bool, extra_skip_top: set[str]) -> bool:
    parts = rel.parts if is_dir else rel.parts[:-1]
    if any(part in _IGNORED_BACKUP_DIRS for part in parts):
        return True
    if parts and (_is_auto_backup_top_dir(parts[0]) or parts[0].lower() in extra_skip_top):
        return True
    return False


def estimate_folder_size(
    root_dir: Path,
    extra_skip_top: set[str] | None = None,
) -> tuple[int, int]:
    """Return ``(file_count, total_bytes)`` for all user files under ``root_dir``."""
    root = root_dir.resolve()
    skip_top = {s.lower() for s in (extra_skip_top or set())}
    file_count = 0
    total_bytes = 0
    for item in root.rglob("*"):
        if not item.is_file():
            continue
        rel = item.relative_to(root)
        if _should_skip(rel, False, skip_top):
            continue
        file_count += 1
        total_bytes += item.stat().st_size
    return file_count, total_bytes


def default_backup_dir(root_dir: Path) -> tuple[Path, bool]:
    """Return ``(<root>/backup, False)``, or ``(<root>/backup_<ts>, True)`` if ``backup`` exists."""
    root = root_dir.resolve()
    primary = root / BACKUP_FOLDER_NAME
    if not primary.exists():
        return primary, False
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    alt = root / f"{BACKUP_FOLDER_NAME}_{stamp}"
    counter = 1
    while alt.exists():
        alt = root / f"{BACKUP_FOLDER_NAME}_{stamp}_{counter}"
        counter += 1
    return alt, True


def _unique_dir(path: Path) -> Path:
    if not path.exists():
        return path
    counter = 1
    while True:
        cand = path.with_name(f"{path.name}_{counter}")
        if not cand.exists():
            return cand
        counter += 1


def backup_entire_folder(
    root_dir: Path,
    backup_dir: Path | None = None,
) -> BackupResult:
    """Create and verify a full copy of ``root_dir`` (including all subfolders).

    By default, creates ``<root_dir>/backup`` (or ``<root_dir>/backup_<timestamp>``
    if ``backup`` already exists so an existing backup is never overwritten).
    Skips ``backup``/``backup_*`` itself and ``.file_cleaner`` to avoid recursion.
    """
    root = root_dir.resolve()
    if not root.is_dir():
        raise ValueError(f"Target folder does not exist: {root}")

    used_alt = False
    if backup_dir is None:
        dest, used_alt = default_backup_dir(root)
    else:
        dest_raw = backup_dir.resolve()
        if dest_raw == root:
            raise ValueError("Backup folder cannot be the target folder itself.")
        dest = _unique_dir(dest_raw)

    # If the backup destination sits inside root, skip its top-level folder during copy.
    extra_skip_top: set[str] = set()
    try:
        rel_dest = dest.relative_to(root)
        if rel_dest.parts:
            extra_skip_top.add(rel_dest.parts[0].lower())
    except ValueError:
        pass

    src_count, src_bytes = estimate_folder_size(root, extra_skip_top=extra_skip_top)
    dest.parent.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(dest.parent).free
    required = int(src_bytes * 1.05)
    if free_bytes < required:
        raise RuntimeError(
            f"Not enough free disk space for backup at {dest.parent}. "
            f"Need ~{required / (1024 * 1024):.1f} MB, available {free_bytes / (1024 * 1024):.1f} MB."
        )

    dirs_to_create: list[Path] = []
    files_to_copy: list[tuple[Path, Path]] = []

    for item in sorted(root.rglob("*")):
        rel = item.relative_to(root)
        if _should_skip(rel, item.is_dir(), extra_skip_top):
            continue
        target = dest / rel
        if item.is_dir():
            dirs_to_create.append(target)
        elif item.is_file():
            files_to_copy.append((item, target))

    dest.mkdir(parents=True, exist_ok=False)
    for d in dirs_to_create:
        d.mkdir(parents=True, exist_ok=True)
    for _, target in files_to_copy:
        target.parent.mkdir(parents=True, exist_ok=True)

    def _copy_one(pair: tuple[Path, Path]) -> int:
        src_file, dst_file = pair
        shutil.copy2(str(src_file), str(dst_file))
        return dst_file.stat().st_size

    workers = min(8, max(2, os.cpu_count() or 4))
    copied_count = 0
    copied_bytes = 0
    if len(files_to_copy) <= 1 or workers <= 1:
        for pair in files_to_copy:
            copied_bytes += _copy_one(pair)
            copied_count += 1
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for size in pool.map(_copy_one, files_to_copy):
                copied_bytes += size
                copied_count += 1

    if copied_count != src_count or copied_bytes != src_bytes:
        raise RuntimeError(
            f"Backup verification mismatch: expected {src_count} files ({src_bytes} bytes), "
            f"copied {copied_count} files ({copied_bytes} bytes)."
        )

    return BackupResult(
        backup_dir=dest,
        file_count=copied_count,
        total_bytes=copied_bytes,
        created_at=datetime.now(timezone.utc).isoformat(),
        used_alternate_name=used_alt,
    )
