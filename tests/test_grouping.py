"""Tests for centroid-gated visual similarity clustering."""

from __future__ import annotations

import math

import numpy as np

from file_cleaner.grouping import cluster_similar_images
from file_cleaner.scanner import ImageMetadata


def _meta(idx: int, ts: float | None = 100.0, w: int = 1000, h: int = 800) -> ImageMetadata:
    return ImageMetadata(
        path=f"/photos/img_{idx:02d}.jpg",
        rel_path=f"img_{idx:02d}.jpg",
        ext=".jpg",
        size_bytes=100_000,
        mtime_ns=idx,
        width=w,
        height=h,
        exif_timestamp=ts,
    )


def _unit(vec: list[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def test_groups_similar_and_separates_unrelated() -> None:
    images = [_meta(0), _meta(1), _meta(2), _meta(3)]
    embeddings = np.stack(
        [
            _unit([1.0, 0.0, 0.0]),
            _unit([0.98, 0.2, 0.0]),
            _unit([0.97, -0.24, 0.0]),
            _unit([0.0, 0.0, 1.0]),  # unrelated
        ]
    )
    clusters = cluster_similar_images(
        images, embeddings, sim_threshold=0.84, centroid_threshold=0.79, ssim_threshold=None
    )
    assert len(clusters) == 1
    assert clusters[0].indices == [0, 1, 2]


def test_prevents_transitive_chaining_on_gradual_drift() -> None:
    # 15 frames drifting 12 degrees per step: cos(12 deg) = 0.978 >> 0.84,
    # total span = 168 deg so frame 0 and frame 14 are nearly opposite.
    images = [_meta(i, ts=float(i)) for i in range(15)]
    embeddings = np.stack(
        [_unit([math.cos(math.radians(i * 12)), math.sin(math.radians(i * 12))]) for i in range(15)]
    )
    clusters = cluster_similar_images(
        images, embeddings, sim_threshold=0.84, centroid_threshold=0.79, ssim_threshold=None
    )
    # Must NOT collapse all 15 frames into one giant cluster.
    assert len(clusters) >= 2
    for c in clusters:
        assert len(c.indices) < 10
        for a in c.indices:
            for b in c.indices:
                assert float(np.dot(embeddings[a], embeddings[b])) >= 0.79 - 1e-5


def test_time_window_gate() -> None:
    images = [_meta(0, ts=100.0), _meta(1, ts=500.0)]
    embeddings = np.stack([_unit([1.0, 0.0]), _unit([0.99, 0.1])])

    gated = cluster_similar_images(
        images, embeddings, ssim_threshold=None, max_time_gap_seconds=60.0
    )
    assert gated == []

    ungated = cluster_similar_images(
        images, embeddings, ssim_threshold=None, max_time_gap_seconds=None
    )
    assert len(ungated) == 1


def test_ssim_guard_and_aspect_ratio_guard() -> None:
    images = [_meta(0), _meta(1)]
    embeddings = np.stack([_unit([1.0, 0.0]), _unit([0.99, 0.05])])

    rng = np.random.default_rng(7)
    t_a = rng.integers(0, 255, size=(64, 64), dtype=np.uint8)
    t_b = rng.integers(0, 255, size=(64, 64), dtype=np.uint8)

    rejected = cluster_similar_images(
        images, embeddings, thumbs=[t_a, t_b], ssim_threshold=0.40
    )
    assert rejected == []

    accepted = cluster_similar_images(
        images, embeddings, thumbs=[t_a, t_a], ssim_threshold=0.40
    )
    assert len(accepted) == 1

    # Aspect mismatch rejected (portrait vs landscape)
    mismatched = [_meta(0, w=1200, h=800), _meta(1, w=800, h=1200)]
    assert (
        cluster_similar_images(mismatched, embeddings, ssim_threshold=None) == []
    )
