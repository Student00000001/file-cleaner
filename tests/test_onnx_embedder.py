"""Tests for ONNX DINOv2 embedder preprocessing and inference parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from file_cleaner.config import ONNX_DINOV2_FILENAME
from file_cleaner.embeddings import DinoEmbedder, preprocess_dinov2_rgb
from file_cleaner.paths import default_model_dir
from file_cleaner.scanner import read_image_metadata


def test_onnx_preprocess_shape_and_range() -> None:
    rng = np.random.default_rng(3)
    img = Image.fromarray(rng.integers(0, 255, (640, 480, 3), dtype=np.uint8), mode="RGB")
    arr = preprocess_dinov2_rgb(img)
    assert arr.shape == (3, 518, 518)
    assert arr.dtype == np.float32
    assert np.isfinite(arr).all()


@pytest.mark.skipif(
    not (default_model_dir() / ONNX_DINOV2_FILENAME).exists(),
    reason="ONNX model not exported yet",
)
def test_onnx_embedder_matches_normalized_output_and_cpu_fallback(tmp_path: Path) -> None:
    p1 = tmp_path / "a.jpg"
    p2 = tmp_path / "b.png"
    rng = np.random.default_rng(11)
    base = rng.integers(30, 220, (400, 300, 3), dtype=np.uint8)
    Image.fromarray(base, mode="RGB").save(p1, quality=95)
    Image.fromarray(base, mode="RGB").save(p2)

    m1 = read_image_metadata(p1, tmp_path)
    m2 = read_image_metadata(p2, tmp_path)
    assert m1 is not None and m2 is not None

    embedder = DinoEmbedder(backend="onnx", device="auto", batch_size=2)
    embs, thumbs = embedder.embed_images([m1, m2])
    assert embs.shape == (2, 384)
    assert len(thumbs) == 2
    assert np.allclose(np.linalg.norm(embs, axis=1), 1.0, atol=1e-4)
    # Same noisy image saved as JPG (lossy) vs PNG (lossless) stays strongly similar
    assert float(np.dot(embs[0], embs[1])) > 0.95
