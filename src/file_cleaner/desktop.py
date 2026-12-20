"""Native desktop app window using pywebview (Edge WebView2) — no browser, no cmd."""

from __future__ import annotations

import threading
from pathlib import Path

from .app_ui import create_app_server
from .config import DEFAULT_DINOV2_MODEL, DEFAULT_MODEL_DIR
from .paths import configure_runtime_env


def launch_desktop_app(
    *,
    model_dir: Path = DEFAULT_MODEL_DIR,
    embedding_model: str = DEFAULT_DINOV2_MODEL,
    embedder_backend: str = "auto",
    device: str = "auto",
    face_backend: str = "auto",
) -> None:
    """Open File Cleaner as a standalone Windows desktop app window."""
    configure_runtime_env()
    import webview

    window_holder: list[webview.Window] = []

    def _native_folder_picker() -> str | None:
        if not window_holder:
            return None
        win = window_holder[0]
        try:
            # pywebview 5/6 native Windows folder dialog (falls back cleanly if API differs)
            dialog_type = getattr(getattr(webview, "FileDialog", None), "FOLDER", None)
            if dialog_type is None:
                dialog_type = webview.FOLDER_DIALOG
            result = win.create_file_dialog(dialog_type)
        except Exception:
            return None
        if not result:
            return None
        return str(result[0])

    server, _ = create_app_server(
        port=0,
        model_dir=model_dir,
        embedding_model=embedding_model,
        embedder_backend=embedder_backend,
        device=device,
        face_backend=face_backend,
        folder_picker=_native_folder_picker,
    )
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    url = f"http://127.0.0.1:{server.server_port}"
    win = webview.create_window(
        title="File Cleaner — Local Visual AI",
        url=url,
        width=1180,
        height=820,
        min_size=(760, 560),
        background_color="#0f1115",
    )
    window_holder.append(win)

    try:
        webview.start(gui="edgechromium", private_mode=True)
    except Exception:
        # Fallback to auto-selected backend if edgechromium hint fails
        webview.start(private_mode=True)
    finally:
        server.shutdown()
        server.server_close()
