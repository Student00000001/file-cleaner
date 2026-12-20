"""Large videos remover and old IDs/documents/screenshots scanner with safe undo."""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal

from .backup import BackupResult, backup_entire_folder
from .executor import ExecutionResult, _is_within_root, _unique_destination
from .paths import session_dir_for, undo_dir_for
from .scanner import _IGNORED_DIR_NAMES, _is_backup_top_dir

VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mov", ".mkv", ".avi", ".wmv", ".webm", ".m4v", ".3gp", ".flv", ".ts", ".mts"}
)
DOCUMENT_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".odt", ".ods", ".rtf", ".txt", ".csv", ".epub"}
)
IMAGE_SCAN_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".heic", ".webp", ".bmp"})

OldFileCategory = Literal["id", "screenshot", "document"]

_ID_NAME_RE = re.compile(
    r"(?i)(?:^|[\s_\-.])("
    r"aadhaar|aadhar|pan[\s_\-]?card|passport|driver'?s?[\s_\-]?licen[cs]e|"
    r"driving[\s_\-]?licen[cs]e|voter[\s_\-]?id|national[\s_\-]?id|"
    r"identity[\s_\-]?card|id[\s_\-]?card|id[\s_\-]?proof|ssn|"
    r"visa|residence[\s_\-]?permit|kyc|govt[\s_\-]?id|gov[\s_\-]?id|"
    r"ration[\s_\-]?card|admit[\s_\-]?card|student[\s_\-]?id|employee[\s_\-]?id|id"
    r")(?:$|[\s_\-.0-9])"
)
_SCREENSHOT_NAME_RE = re.compile(
    r"(?i)(screenshot|screen[\s_\-]?shot|screen[\s_\-]?cap|screencapture|snipping|capture|scrn)"
)
_DOC_IMAGE_NAME_RE = re.compile(
    r"(?i)(?:^|[\s_\-.])("
    r"scan|scanned|receipt|invoice|bill|ticket|boarding|itinerary|statement|"
    r"certificate|resume|cv|contract|agreement|marksheet|transcript|tax|form|"
    r"challan|prescription|report|document|doc|pdf"
    r")(?:$|[\s_\-.0-9])"
)
_ID_DIR_RE = re.compile(r"(?i)(?:^|[\s_\-])(ids?|identity|passport|aadhaar|aadhar|kyc|licenses?|licences?)(?:$|[\s_\-])")
_SCREENSHOT_DIR_RE = re.compile(r"(?i)(screenshots?|screen[\s_\-]?captures?|snips?)")
_DOC_DIR_RE = re.compile(r"(?i)(documents?|docs?|receipts?|invoices?|bills?|scans?|tickets?)")


@dataclass(frozen=True)
class LargeVideoItem:
    path: str
    rel_path: str
    size_bytes: int
    mtime: float
    age_days: int
    duration_seconds: float | None
    width: int | None
    height: int | None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class OldFileItem:
    path: str
    rel_path: str
    ext: str
    category: OldFileCategory
    size_bytes: int
    mtime: float
    age_days: int
    reason: str
    is_image: bool

    def to_dict(self) -> dict:
        return asdict(self)


def _should_skip_rel(rel: Path) -> bool:
    parts = rel.parts[:-1]
    if any(part in _IGNORED_DIR_NAMES for part in parts):
        return True
    if parts and _is_backup_top_dir(parts[0]):
        return True
    return False


def _probe_video_meta(path: Path) -> tuple[float | None, int | None, int | None]:
    """Read (duration_seconds, width, height) via OpenCV if readable."""
    try:
        import cv2

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            return None, None, None
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            duration = (frames / fps) if (fps > 0.1 and frames > 0) else None
            return (
                round(duration, 1) if duration is not None else None,
                width if width > 0 else None,
                height if height > 0 else None,
            )
        finally:
            cap.release()
    except Exception:
        return None, None, None


def scan_large_videos(
    root_dir: Path,
    *,
    min_size_mb: float = 50.0,
    max_workers: int | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> tuple[list[LargeVideoItem], int]:
    """Recursively find video files >= ``min_size_mb``, sorted largest first.

    Returns ``(matched_items, total_videos_scanned)``.
    """
    root = root_dir.resolve()
    if not root.is_dir():
        raise ValueError(f"Folder not found: {root}")
    min_bytes = max(0, int(min_size_mb * 1024 * 1024))
    now = time.time()

    candidates: list[tuple[Path, str, int, float]] = []
    total_videos = 0
    for item in root.rglob("*"):
        if not item.is_file():
            continue
        if item.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        resolved = item.resolve()
        try:
            rel = resolved.relative_to(root)
        except ValueError:
            continue
        if _should_skip_rel(rel):
            continue
        total_videos += 1
        st = resolved.stat()
        if st.st_size >= min_bytes:
            candidates.append((resolved, rel.as_posix(), st.st_size, st.st_mtime))

    if not candidates:
        return [], total_videos

    def _build(entry: tuple[Path, str, int, float]) -> LargeVideoItem:
        resolved, rel_str, size_b, mtime = entry
        dur, w, h = _probe_video_meta(resolved)
        age = max(0, int((now - mtime) // 86400))
        return LargeVideoItem(
            path=str(resolved),
            rel_path=rel_str,
            size_bytes=size_b,
            mtime=mtime,
            age_days=age,
            duration_seconds=dur,
            width=w,
            height=h,
        )

    workers = max_workers if max_workers is not None else min(8, max(2, os.cpu_count() or 4))
    items: list[LargeVideoItem] = []
    if len(candidates) <= 1 or workers <= 1:
        for idx, entry in enumerate(candidates, start=1):
            items.append(_build(entry))
            if progress is not None:
                progress(idx, len(candidates), entry[1])
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, built in enumerate(pool.map(_build, candidates), start=1):
                items.append(built)
                if progress is not None:
                    progress(idx, len(candidates), built.rel_path)

    items.sort(key=lambda it: (-it.size_bytes, it.rel_path.lower()))
    return items, total_videos


def classify_old_file(rel: Path) -> tuple[OldFileCategory, str] | None:
    """Classify a file as an ID scan, screenshot, or document (or None if ordinary photo/file)."""
    ext = rel.suffix.lower()
    stem = rel.stem
    dir_parts = rel.parts[:-1]

    is_doc_ext = ext in DOCUMENT_EXTENSIONS
    is_img_ext = ext in IMAGE_SCAN_EXTENSIONS
    if not (is_doc_ext or is_img_ext):
        return None

    # IDs take highest priority so sensitive ID scans are always clearly flagged.
    if _ID_NAME_RE.search(stem):
        return "id", f"filename matches ID/sensitive pattern ({stem})"
    if any(_ID_DIR_RE.search(p) for p in dir_parts):
        return "id", "inside an ID/identity folder"

    # Screenshots (typically PNG/JPG/WEBP matching screenshot naming or folder).
    if is_img_ext:
        if _SCREENSHOT_NAME_RE.search(stem):
            return "screenshot", "filename matches screenshot pattern"
        if any(_SCREENSHOT_DIR_RE.search(p) for p in dir_parts):
            return "screenshot", "inside a Screenshots folder"
        if _DOC_IMAGE_NAME_RE.search(stem):
            return "document", "scanned document/receipt naming"
        if any(_DOC_DIR_RE.search(p) for p in dir_parts):
            return "document", "inside a Documents/Scans folder"
        return None

    # Standard document extensions (.pdf, .docx, .xlsx, .txt, etc.)
    return "document", f"document file ({ext})"


def scan_old_files(
    root_dir: Path,
    *,
    min_age_days: int = 180,
    include_categories: tuple[OldFileCategory, ...] = ("screenshot", "document", "id"),
    progress: Callable[[int, int, str], None] | None = None,
) -> tuple[list[OldFileItem], int]:
    """Recursively find old IDs, documents, and screenshots older than ``min_age_days``.

    Returns ``(matched_items, total_files_scanned)`` sorted oldest first.
    """
    root = root_dir.resolve()
    if not root.is_dir():
        raise ValueError(f"Folder not found: {root}")
    allowed = set(include_categories)
    now = time.time()
    cutoff = now - max(0, min_age_days) * 86400.0

    all_files: list[tuple[Path, Path]] = []
    for item in root.rglob("*"):
        if not item.is_file():
            continue
        resolved = item.resolve()
        try:
            rel = resolved.relative_to(root)
        except ValueError:
            continue
        if _should_skip_rel(rel):
            continue
        all_files.append((resolved, rel))

    total = len(all_files)
    matched: list[OldFileItem] = []
    for idx, (resolved, rel) in enumerate(all_files, start=1):
        if progress is not None and (idx == 1 or idx == total or idx % 25 == 0):
            progress(idx, total, rel.as_posix())
        cls_res = classify_old_file(rel)
        if cls_res is None:
            continue
        category, reason = cls_res
        if category not in allowed:
            continue
        st = resolved.stat()
        if st.st_mtime > cutoff:
            continue
        age_days = max(0, int((now - st.st_mtime) // 86400))
        ext = rel.suffix.lower()
        matched.append(
            OldFileItem(
                path=str(resolved),
                rel_path=rel.as_posix(),
                ext=ext,
                category=category,
                size_bytes=st.st_size,
                mtime=st.st_mtime,
                age_days=age_days,
                reason=reason,
                is_image=ext in IMAGE_SCAN_EXTENSIONS,
            )
        )

    matched.sort(key=lambda it: (-it.age_days, -it.size_bytes, it.rel_path.lower()))
    return matched, total


def remove_selected_files(
    root_dir: Path,
    selected_paths: list[str],
    *,
    tool_tag: str,
    backup_before_apply: bool = True,
    backup_dir: Path | None = None,
) -> ExecutionResult:
    """Safely move selected files to per-user undo quarantine (with optional full backup)."""
    root = root_dir.resolve()
    unique_targets: list[Path] = []
    seen: set[str] = set()
    for raw in selected_paths:
        p = Path(raw).resolve()
        if not _is_within_root(p, root):
            raise ValueError(f"Refusing to touch path outside target folder ({root}): {p}")
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            unique_targets.append(p)

    existing_targets = [p for p in unique_targets if p.exists() and p.is_file()]
    missing = len(unique_targets) - len(existing_targets)

    backup_result: BackupResult | None = None
    if backup_before_apply and existing_targets:
        backup_result = backup_entire_folder(root, backup_dir=backup_dir)

    run_id = f"{tool_tag}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    q_root = undo_dir_for(run_id)
    manifest_path = session_dir_for(run_id) / "manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    processed = 0
    bytes_reclaimed = 0
    moved_map: dict[str, str] = {}

    with manifest_path.open("a", encoding="utf-8") as log_file:
        for src in existing_targets:
            size_b = src.stat().st_size
            rel = src.relative_to(root)
            dest = _unique_destination(q_root / rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
            dest_str = str(dest.resolve())
            moved_map[str(src)] = dest_str

            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "mode": "quarantine",
                "cluster_id": tool_tag,
                "original_path": str(src),
                "destination_path": dest_str,
                "backup_dir": str(backup_result.backup_dir) if backup_result else None,
                "size_bytes": size_b,
                "score": 0.0,
                "reasons": [tool_tag],
            }
            log_file.write(json.dumps(entry) + "\n")
            processed += 1
            bytes_reclaimed += size_b

    return ExecutionResult(
        mode="quarantine",
        dry_run=False,
        processed_count=processed,
        skipped_missing_count=missing,
        bytes_reclaimed=bytes_reclaimed,
        manifest_path=manifest_path,
        backup_result=backup_result,
        moved_map=moved_map,
    )
