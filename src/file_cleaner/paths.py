"""Frozen-safe resource paths and per-user app data directories.

Keeps user photo folders spotless — caches, plans, manifests, and temporary
undo quarantine all live under ``%LOCALAPPDATA%\\FileCleaner`` instead of a
``.file_cleaner`` folder inside the target folder.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def app_resource_dir() -> Path:
    """Return the root directory containing bundled read-only assets (models/)."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def default_model_dir() -> Path:
    return app_resource_dir() / "models"


def user_data_dir() -> Path:
    """Return a writable per-user app data folder for cache, logs, and temp undo."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        root = Path(base) / "FileCleaner"
    else:
        base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
        root = Path(base) / "file-cleaner"
    root.mkdir(parents=True, exist_ok=True)
    return root


def configure_runtime_env() -> None:
    """Redirect writable third-party caches (like Matplotlib) to per-user app data."""
    mpl_dir = user_data_dir() / "mpl"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def folder_key(target_dir: Path) -> str:
    """Stable short hash for mapping a target folder path to app-data storage."""
    normalized = str(target_dir.resolve()).lower().encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()[:16]


def cache_path_for(target_dir: Path) -> Path:
    cache_dir = user_data_dir() / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{folder_key(target_dir)}.sqlite3"


def session_dir_for(run_id: str) -> Path:
    s_dir = user_data_dir() / "sessions" / run_id
    s_dir.mkdir(parents=True, exist_ok=True)
    return s_dir


def undo_dir_for(run_id: str) -> Path:
    u_dir = user_data_dir() / "undo" / run_id
    u_dir.mkdir(parents=True, exist_ok=True)
    return u_dir


def clear_stale_undo_dirs(keep_run_id: str | None = None) -> None:
    """Remove old temporary undo directories from previous runs."""
    import shutil

    undo_root = user_data_dir() / "undo"
    if not undo_root.exists():
        return
    for entry in undo_root.iterdir():
        if keep_run_id and entry.name == keep_run_id:
            continue
        if entry.is_dir():
            shutil.rmtree(entry, ignore_errors=True)
