# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for File Cleaner (ONNX DirectML + MediaPipe + pywebview, NO torch/timm)."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
SRC = ROOT / "src"
MODELS = ROOT / "models"

datas = [
    (str(MODELS / "dinov2_vits14.onnx"), "models"),
    (str(MODELS / "face_landmarker.task"), "models"),
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "THIRD_PARTY_NOTICES.txt"), "."),
]
binaries = []
hiddenimports = [
    "file_cleaner",
    "file_cleaner.app_ui",
    "file_cleaner.backup",
    "file_cleaner.cache",
    "file_cleaner.config",
    "file_cleaner.desktop",
    "file_cleaner.embeddings",
    "file_cleaner.executor",
    "file_cleaner.extra_tools",
    "file_cleaner.faces",
    "file_cleaner.grouping",
    "file_cleaner.paths",
    "file_cleaner.planner",
    "file_cleaner.scanner",
    "file_cleaner.scoring",
    "file_cleaner.web_review",
    "pillow_heif",
    "send2trash",
    "skimage.metrics",
    "scipy.ndimage",
]

for pkg in ("mediapipe", "onnxruntime", "pillow_heif", "webview", "pythonnet", "clr_loader"):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception:
        pass

try:
    datas += collect_data_files("skimage")
except Exception:
    pass

# Exclude heavy dev/PyTorch packages so the app stays ~150-250 MB compressed instead of 5 GB.
excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "timm",
    "huggingface_hub",
    "hf_xet",
    "onnx",
    "sympy",
    "networkx",
    "pytest",
    "IPython",
    "jupyter",
    "notebook",
    "pandas",
    "tkinter",
]

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(SRC)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FileCleaner",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # No CMD window!
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="FileCleaner",
)
