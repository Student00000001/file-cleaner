# Nebula File Cleaner AI

A **100% local & offline** Windows desktop suite with a clean tool grid:

1. **AI Photo Cleaner** — finds visually **similar (non-duplicate)** photos (closed eyes, blur, retakes) across all subfolders using DINOv2 + MediaPipe Face Landmarker, keeps the best shot.
2. **Large Videos Remover** — finds oversized videos (`.mp4`, `.mov`, `.mkv`, `.avi`, `.wmv`, `.webm`, `.m4v`, etc.) across all subfolders, sorted largest first with size, duration, and resolution.
3. **Old Files Remover** — finds aging **screenshots**, **documents**, and **ID/sensitive scans** past your chosen age (with amber `ID / Sensitive` warnings and preview thumbnails for images; items start unchecked for safety).

Every tool includes:
- A **Confirmation Summary** directly below the review list showing exactly which files are **Being Kept** and which are **Being Lost / Removed**, plus a **`Remove Selection`** button right underneath.
- Optional full-folder backup saved inside `<target>\backup` (all subfolders included; never overwrites an existing `backup` folder).
- **Zero `.file_cleaner` clutter** inside target folders (cache & temporary undo live in `%LOCALAPPDATA%\FileCleaner\`).
- One-click **Undo Action** on the fresh home tool grid after removal.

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
