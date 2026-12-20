"""PyInstaller frozen desktop entrypoint (no console window)."""

from __future__ import annotations

import multiprocessing
import sys
import traceback
from pathlib import Path


def _show_fatal_error(title: str, message: str) -> None:
    """Show a native Windows error box if startup fails with no console attached."""
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(0, message, title, 0x10)
    except Exception:
        print(f"{title}: {message}", file=sys.stderr)


def main() -> int:
    multiprocessing.freeze_support()
    try:
        from file_cleaner.desktop import launch_desktop_app

        launch_desktop_app(embedder_backend="onnx")
        return 0
    except Exception:
        detail = traceback.format_exc()
        log_path = Path.home() / "AppData" / "Local" / "FileCleaner" / "crash.log"
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(detail, encoding="utf-8")
        except Exception:
            pass
        _show_fatal_error(
            "File Cleaner — Startup Error",
            f"File Cleaner could not start.\n\nDetails saved to:\n{log_path}\n\n{detail[-600:]}",
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
