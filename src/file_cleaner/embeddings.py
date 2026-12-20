"""Local DINOv2 visual embedding extractor (ONNX DirectML/CPU and PyTorch CUDA/CPU)."""

from __future__ import annotations

import logging
import os
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from .cache import THUMB_SIZE, ScanCache
from .config import DEFAULT_DINOV2_MODEL, DEFAULT_MODEL_DIR, ONNX_DINOV2_FILENAME
from .paths import is_frozen
from .scanner import ImageMetadata, load_rgb_image

logger = logging.getLogger(__name__)

# Exact timm data_config for vit_small_patch14_dinov2.lvd142m (crop_pct=1.0)
_DINO_SIZE = 518
_DINO_MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32).reshape(3, 1, 1)
_DINO_STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32).reshape(3, 1, 1)


def make_gray_thumbnail(img: Image.Image, size: int = THUMB_SIZE) -> np.ndarray:
    """Create a normalized uint8 grayscale thumbnail for fast SSIM verification."""
    gray = img.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.uint8)


def preprocess_dinov2_rgb(img: Image.Image, size: int = _DINO_SIZE) -> np.ndarray:
    """Pure NumPy/Pillow preprocessing matching timm bicubic center-crop + normalize."""
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions: {img.size}")
    if w < h:
        new_w = size
        new_h = int(round(h * (size / w)))
    else:
        new_h = size
        new_w = int(round(w * (size / h)))
    resized = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    cropped = resized.crop((left, top, left + size, top + size))
    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    return ((chw - _DINO_MEAN) / _DINO_STD).astype(np.float32, copy=False)


def _hf_cache_dir(model_dir: Path) -> Path:
    cache_dir = model_dir / ".hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _configure_hf_env(cache_dir: Path, *, offline: bool) -> Path:
    """Point huggingface_hub at model_dir/.hf_cache before (or after) import."""
    hub_dir = cache_dir / "hub"
    hub_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_HUB_CACHE"] = str(hub_dir)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
    hf_const = sys.modules.get("huggingface_hub.constants")
    if hf_const is not None:
        hf_const.HF_HOME = str(cache_dir)
        hf_const.HF_HUB_CACHE = str(hub_dir)
        hf_const.HF_HUB_OFFLINE = offline
    return hub_dir


def _torch_available() -> bool:
    if is_frozen():
        return False
    try:
        import importlib.util

        return importlib.util.find_spec("torch") is not None
    except Exception:
        return False


def _onnx_available(model_dir: Path) -> bool:
    try:
        import importlib.util

        if importlib.util.find_spec("onnxruntime") is None:
            return False
    except Exception:
        return False
    return (model_dir / ONNX_DINOV2_FILENAME).exists()


def _resolve_backend(requested: str, model_dir: Path) -> str:
    if requested == "onnx":
        return "onnx"
    if requested == "torch":
        return "torch"
    # Auto: prefer ONNX in frozen builds or when torch is absent; prefer CUDA torch in dev if present.
    if is_frozen() or not _torch_available():
        if _onnx_available(model_dir):
            return "onnx"
        raise RuntimeError(
            f"No local embedding model found in {model_dir}. "
            "Expected dinov2_vits14.onnx or PyTorch + timm."
        )
    try:
        import torch

        if torch.cuda.is_available():
            return "torch"
    except Exception:
        pass
    return "onnx" if _onnx_available(model_dir) else "torch"


def resolve_device(requested: str = "auto") -> str:
    """Select CUDA if available when requested='auto', otherwise fall back to CPU."""
    if requested == "cpu":
        return "cpu"
    import torch

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch cannot see a CUDA GPU.")
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def download_dinov2_weights(
    model_name: str = DEFAULT_DINOV2_MODEL,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> Path:
    """Download DINOv2 weights into model_dir/.hf_cache for offline runtime."""
    cache_dir = _hf_cache_dir(model_dir)
    _configure_hf_env(cache_dir, offline=False)
    import timm

    logger.info("Downloading %s weights into %s ...", model_name, cache_dir)
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    del model
    return cache_dir


class DinoEmbedder:
    """Batch DINOv2 embedding extractor with ONNX DirectML/CPU and PyTorch CUDA backends."""

    def __init__(
        self,
        model_name: str = DEFAULT_DINOV2_MODEL,
        model_dir: Path = DEFAULT_MODEL_DIR,
        backend: str = "auto",
        device: str = "auto",
        batch_size: int = 32,
        offline: bool = True,
        num_workers: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.model_dir = model_dir
        self.backend = _resolve_backend(backend, model_dir)
        self.offline = offline
        self.requested_device = device
        self.num_workers = (
            num_workers
            if num_workers is not None
            else min(8, max(2, (os.cpu_count() or 4) - 2))
        )
        self.batch_size = max(1, min(batch_size, 8) if self.backend == "onnx" else batch_size)
        self._model = None
        self._transform = None
        self._ort_session = None
        self._ort_input_name = "pixel_values"
        self.device = self._initial_device_label(device)

    def _initial_device_label(self, requested: str) -> str:
        if self.backend == "torch":
            return resolve_device(requested)
        if requested == "cpu":
            return "cpu"
        try:
            import onnxruntime as ort

            providers = ort.get_available_providers()
            if "DmlExecutionProvider" in providers:
                return "directml"
        except Exception:
            pass
        return "cpu"

    def _ensure_torch_loaded(self) -> None:
        if self._model is not None and self._transform is not None:
            return
        cache_dir = _hf_cache_dir(self.model_dir)
        _configure_hf_env(cache_dir, offline=self.offline)
        import timm
        import torch
        from timm.data import create_transform, resolve_model_data_config

        try:
            model = timm.create_model(self.model_name, pretrained=True, num_classes=0)
        except Exception as exc:
            if self.offline:
                raise RuntimeError(
                    f"Local DINOv2 weights for '{self.model_name}' were not found in "
                    f"{cache_dir}. Run `file-cleaner setup` once while online."
                ) from exc
            raise

        data_cfg = resolve_model_data_config(model)
        self._transform = create_transform(**data_cfg, is_training=False)
        model.eval().to(self.device)
        if self.device == "cuda":
            torch.backends.cudnn.benchmark = True
            model.half()
        self._model = model
        logger.info("Loaded PyTorch %s on %s (offline=%s)", self.model_name, self.device, self.offline)

    def _create_ort_session(self, providers: list[str]):
        import onnxruntime as ort

        model_path = self.model_dir / ONNX_DINOV2_FILENAME
        if not model_path.exists():
            raise RuntimeError(
                f"ONNX model not found at {model_path}. Run scripts/export_dinov2_onnx.py first."
            )
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if "DmlExecutionProvider" in providers:
            # DirectML requires sequential execution and disabled memory pattern.
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.enable_mem_pattern = False
        sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
        return sess

    def _ensure_onnx_loaded(self) -> None:
        if self._ort_session is not None:
            return
        import onnxruntime as ort

        available = ort.get_available_providers()
        if self.requested_device != "cpu" and "DmlExecutionProvider" in available:
            try:
                sess = self._create_ort_session(["DmlExecutionProvider", "CPUExecutionProvider"])
                self._ort_session = sess
                self._ort_input_name = sess.get_inputs()[0].name
                self.device = "directml"
                logger.info("Loaded ONNX DINOv2 on DirectML GPU")
                return
            except Exception as exc:
                logger.warning("DirectML initialization failed (%s); falling back to CPU.", exc)

        sess = self._create_ort_session(["CPUExecutionProvider"])
        self._ort_session = sess
        self._ort_input_name = sess.get_inputs()[0].name
        self.device = "cpu"
        logger.info("Loaded ONNX DINOv2 on CPU")

    def _run_forward_onnx(self, arrays: list[np.ndarray]) -> np.ndarray:
        assert self._ort_session is not None
        batch = np.stack(arrays, axis=0).astype(np.float32, copy=False)
        try:
            raw = self._ort_session.run(None, {self._ort_input_name: batch})[0]
        except Exception as exc:
            if self.device != "directml":
                raise
            logger.warning("DirectML inference failed (%s); falling back to CPU.", exc)
            self._ort_session = self._create_ort_session(["CPUExecutionProvider"])
            self.device = "cpu"
            raw = self._ort_session.run(None, {self._ort_input_name: batch})[0]
        raw_f32 = np.asarray(raw, dtype=np.float32)
        norms = np.linalg.norm(raw_f32, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return (raw_f32 / norms).astype(np.float32, copy=False)

    def _run_forward_torch(self, tensors: list) -> np.ndarray:
        import torch

        assert self._model is not None
        outputs: list[np.ndarray] = []
        sub_batch = len(tensors)
        pos = 0
        while pos < len(tensors):
            chunk = tensors[pos : pos + sub_batch]
            batch = torch.stack(chunk, dim=0)
            if self.device == "cuda":
                batch = batch.pin_memory().to(self.device, non_blocking=True).half()
            else:
                batch = batch.to(self.device)
            try:
                with torch.inference_mode():
                    feats = self._model(batch).float()
                    feats = torch.nn.functional.normalize(feats, p=2, dim=1)
                    outputs.append(feats.cpu().numpy().astype(np.float32, copy=False))
                pos += len(chunk)
            except torch.cuda.OutOfMemoryError:
                if self.device != "cuda" or sub_batch <= 1:
                    raise
                torch.cuda.empty_cache()
                sub_batch = max(1, sub_batch // 2)
                logger.warning("CUDA OOM — retrying with sub-batch size %d", sub_batch)
        return np.concatenate(outputs, axis=0) if len(outputs) > 1 else outputs[0]

    def _decode_one(self, path: str) -> tuple[object, np.ndarray]:
        rgb = load_rgb_image(path, max_side=1024)
        thumb = make_gray_thumbnail(rgb, THUMB_SIZE)
        if self.backend == "onnx":
            return preprocess_dinov2_rgb(rgb), thumb
        assert self._transform is not None
        return self._transform(rgb), thumb

    def embed_images(
        self,
        images: list[ImageMetadata],
        cache: ScanCache | None = None,
        progress: Callable[[int, int, str], None] | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Compute L2-normalized embeddings and grayscale thumbnails for all images."""
        n = len(images)
        if n == 0:
            return np.zeros((0, 0), dtype=np.float32), []

        results_emb: list[np.ndarray | None] = [None] * n
        results_thumb: list[np.ndarray | None] = [None] * n
        missing: list[int] = []

        if cache is not None:
            for idx, meta in enumerate(images):
                cached = cache.get_embedding(meta, self.model_name)
                if cached is not None:
                    results_emb[idx], results_thumb[idx] = cached
                else:
                    missing.append(idx)
        else:
            missing = list(range(n))

        done = n - len(missing)
        if progress is not None and done > 0:
            progress(done, n, "Loaded cached embeddings")

        if missing:
            if self.backend == "onnx":
                self._ensure_onnx_loaded()
                run_batch = self._run_forward_onnx
            else:
                self._ensure_torch_loaded()
                run_batch = self._run_forward_torch

            workers = min(self.num_workers, len(missing))
            if workers <= 1 or len(missing) == 1:
                for start in range(0, len(missing), self.batch_size):
                    batch_indices = missing[start : start + self.batch_size]
                    decoded = [self._decode_one(images[idx].path) for idx in batch_indices]
                    inputs = [t for t, _ in decoded]
                    thumbs = [th for _, th in decoded]
                    feats_np = run_batch(inputs)
                    for offset, idx in enumerate(batch_indices):
                        emb = feats_np[offset]
                        thumb = thumbs[offset]
                        results_emb[idx] = emb
                        results_thumb[idx] = thumb
                        if cache is not None:
                            cache.put_embedding(images[idx], self.model_name, emb, thumb)
                        done += 1
                        if progress is not None:
                            progress(done, n, f"Embedded {images[idx].rel_path}")
            else:
                batches = [
                    missing[start : start + self.batch_size]
                    for start in range(0, len(missing), self.batch_size)
                ]
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    pending_futures: list[list[tuple[int, Future]]] = []

                    def _submit_batch(batch_indices: list[int]) -> list[tuple[int, Future]]:
                        return [
                            (idx, pool.submit(self._decode_one, images[idx].path))
                            for idx in batch_indices
                        ]

                    next_to_submit = 0
                    while next_to_submit < min(2, len(batches)):
                        pending_futures.append(_submit_batch(batches[next_to_submit]))
                        next_to_submit += 1

                    while pending_futures:
                        current = pending_futures.pop(0)
                        if next_to_submit < len(batches):
                            pending_futures.append(_submit_batch(batches[next_to_submit]))
                            next_to_submit += 1

                        batch_indices = [idx for idx, _ in current]
                        decoded = [fut.result() for _, fut in current]
                        inputs = [t for t, _ in decoded]
                        thumbs = [th for _, th in decoded]
                        feats_np = run_batch(inputs)

                        for offset, idx in enumerate(batch_indices):
                            emb = feats_np[offset]
                            thumb = thumbs[offset]
                            results_emb[idx] = emb
                            results_thumb[idx] = thumb
                            if cache is not None:
                                cache.put_embedding(images[idx], self.model_name, emb, thumb)
                            done += 1
                            if progress is not None:
                                progress(done, n, f"Embedded {images[idx].rel_path}")

        stacked = np.stack([e for e in results_emb if e is not None], axis=0)
        thumbs_out = [t for t in results_thumb if t is not None]
        return stacked, thumbs_out
