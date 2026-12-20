# file-cleaner

A **100% local visual AI** desktop app for Windows that finds visually **similar (non-duplicate)** photos — such as burst shots or retakes where someone blinked or the shot was blurry — keeps the best photo in each group, optionally backs up your entire folder into `<target>\backup`, and lets you undo in one click.

## Download & Run (No Python Required)

Download **`FileCleaner-Setup.exe`** from the **Releases** page on GitHub and run it.
- Opens as a **native desktop window** (no browser tabs, no CMD window).
- Runs **100% offline** — your photos never leave your computer.
- Supports **`.jpg`, `.jpeg`, `.png`, and `.heic`** across all nested subfolders.
- Uses **ONNX DirectML GPU acceleration** (works on NVIDIA, AMD, and Intel GPUs with automatic CPU fallback) + multi-core CPU decoding and MediaPipe blink detection.
- Keeps your photo folders clean: **no `.file_cleaner` folder** is ever created inside your target folder (cache and temporary undo files live in `%LOCALAPPDATA%\FileCleaner\`).
- Backups are saved right inside `<target>\backup` (including all subfolders). If a `backup` folder already exists, you will be notified and it will never be overwritten.

> *First launch note:* If the installer is unsigned, Windows SmartScreen will show *"Windows protected your PC"* — click **More info → Run anyway**.

## Visual AI Stack

1. **DINOv2-small (`dinov2_vits14.onnx`)** — fine-grained visual similarity matching via ONNX Runtime DirectML (GPU) / CPU (PyTorch CUDA supported in dev).
2. **MediaPipe Face Landmarker (`face_landmarker.task`)** — detects prominent faces, 3D eye landmarks (EAR), blink blendshapes, smile score, and head pose, including multi-face group photos.

## Development Setup

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\file-cleaner.exe setup
.venv\Scripts\python.exe scripts\export_dinov2_onnx.py
```

Double-click **`launch.bat`** to open the native desktop app with no CMD window.

## Building the Windows Installer

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_release.ps1
```

Outputs `dist\FileCleaner-Setup.exe`.

## License & Notices

Released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) for bundled model and library licenses (DINOv2, MediaPipe, ONNX Runtime, `pillow-heif`/`libheif`, OpenCV, and others).

## Running Tests

```powershell
.venv\Scripts\pytest.exe -v
```
