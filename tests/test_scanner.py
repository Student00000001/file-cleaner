"""Tests for file discovery, EXIF normalization, HEIC support, and SQLite caching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from file_cleaner.cache import THUMB_SIZE, ScanCache
from file_cleaner.scanner import (
    discover_image_paths,
    ensure_heif_support,
    load_rgb_image,
    read_image_metadata,
    read_images_metadata_parallel,
)


def _save_textured_rgb(path: Path, size: tuple[int, int] = (120, 80), exif=None) -> None:
    rng = np.random.default_rng(42)
    arr = rng.integers(20, 230, size=(size[1], size[0], 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    save_kwargs = {}
    if exif is not None:
        save_kwargs["exif"] = exif
    img.save(path, **save_kwargs)


def test_discover_filters_supported_extensions_and_ignored_dirs(tmp_path: Path) -> None:
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.JPEG").write_bytes(b"x")
    (tmp_path / "c.png").write_bytes(b"x")
    (tmp_path / "d.HEIC").write_bytes(b"x")
    (tmp_path / "skip.txt").write_bytes(b"x")
    (tmp_path / "skip.webp").write_bytes(b"x")
    (tmp_path / ".file_cleaner").mkdir()
    (tmp_path / ".file_cleaner" / "ignored.jpg").write_bytes(b"x")
    quarantine = tmp_path / "quarantine"
    quarantine.mkdir()
    (quarantine / "ignored2.jpg").write_bytes(b"x")

    found = discover_image_paths(tmp_path, exclude_dirs=[quarantine])
    rels = [p.relative_to(tmp_path).as_posix() for p in found]
    assert rels == ["a.jpg", "c.png", "d.HEIC", "sub/b.JPEG"]


def test_exif_orientation_and_timestamp_parsing(tmp_path: Path) -> None:
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 CW -> 120x80 becomes 80x120
    ifd = exif.get_ifd(0x8769)
    ifd[36867] = "2026:12:19 10:20:30"
    ifd[37521] = "500"

    jpg_path = tmp_path / "rotated.jpg"
    _save_textured_rgb(jpg_path, size=(120, 80), exif=exif)

    meta = read_image_metadata(jpg_path, tmp_path)
    assert meta is not None
    assert (meta.width, meta.height) == (80, 120)
    assert meta.exif_timestamp is not None
    assert abs((meta.exif_timestamp % 1.0) - 0.5) < 1e-3

    rgb = load_rgb_image(jpg_path)
    assert rgb.size == (80, 120)


def test_heic_round_trip(tmp_path: Path) -> None:
    ensure_heif_support()
    heic_path = tmp_path / "sample.heic"
    arr = np.full((64, 96, 3), 140, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(heic_path, format="HEIF")

    meta = read_image_metadata(heic_path, tmp_path)
    assert meta is not None
    assert meta.ext == ".heic"
    assert (meta.width, meta.height) == (96, 64)

    rgb = load_rgb_image(heic_path)
    assert rgb.size == (96, 64)


def test_cache_hits_and_invalidates_on_size_or_mtime_change(tmp_path: Path) -> None:
    img_path = tmp_path / "photo.png"
    _save_textured_rgb(img_path, size=(64, 64))
    meta = read_image_metadata(img_path, tmp_path)
    assert meta is not None

    emb = np.linspace(0.0, 1.0, 16, dtype=np.float32)
    thumb = np.full((THUMB_SIZE, THUMB_SIZE), 120, dtype=np.uint8)
    cache_file = tmp_path / ".file_cleaner" / "cache.sqlite3"

    with ScanCache(cache_file) as cache:
        assert cache.get_embedding(meta, "model_a") is None
        cache.put_embedding(meta, "model_a", emb, thumb)
        loaded = cache.get_embedding(meta, "model_a")
        assert loaded is not None
        assert np.allclose(loaded[0], emb)
        assert np.array_equal(loaded[1], thumb)

        # Different model name misses cache
        assert cache.get_embedding(meta, "model_b") is None

        # Modified file size misses cache
        modified = meta.__class__(
            **{**meta.__dict__, "size_bytes": meta.size_bytes + 1}
        )
        assert cache.get_embedding(modified, "model_a") is None

        # Quality cache round-trip
        cache.put_quality(meta, "mp_v1", {"ok": True, "score": 0.9})
        assert cache.get_quality(meta, "mp_v1") == {"ok": True, "score": 0.9}
        assert cache.get_quality(modified, "mp_v1") is None


def test_parallel_metadata_preserves_order(tmp_path: Path) -> None:
    paths = []
    for i in range(6):
        p = tmp_path / f"img_{i:02d}.png"
        _save_textured_rgb(p, size=(40 + i * 2, 30 + i))
        paths.append(p)
    metas = read_images_metadata_parallel(paths, tmp_path, max_workers=4)
    assert [m.rel_path for m in metas] == [f"img_{i:02d}.png" for i in range(6)]
    assert [m.width for m in metas] == [40 + i * 2 for i in range(6)]
