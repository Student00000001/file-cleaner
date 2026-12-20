"""Tests for blur, exposure, and face/blink quality scoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from file_cleaner.faces import FaceMetrics, NullFaceAnalyzer
from file_cleaner.scanner import read_image_metadata
from file_cleaner.scoring import (
    ImageQualityMetrics,
    analyze_candidates,
    evaluate_image_quality,
    score_cluster,
)


def _checker_image(size: tuple[int, int] = (256, 256)) -> Image.Image:
    y, x = np.indices((size[1], size[0]))
    pat = (((x // 8) + (y // 8)) % 2) * 180 + 35
    rgb = np.stack([pat, pat, pat], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _face(
    blink_l: float = 0.05,
    blink_r: float = 0.05,
    is_blinking: bool = False,
    uncertain: bool = False,
    sharpness: float = 400.0,
    area: float = 0.12,
    smile: float = 0.2,
    x1: float = 0.3,
) -> FaceMetrics:
    return FaceMetrics(
        bbox=(x1, 0.2, x1 + 0.25, 0.65),
        area_ratio=area,
        blink_left=blink_l,
        blink_right=blink_r,
        ear_left=0.12 if is_blinking else 0.31,
        ear_right=0.12 if is_blinking else 0.31,
        smile_score=smile,
        yaw_deg=45.0 if uncertain else 2.0,
        pitch_deg=0.0,
        eye_region_brightness=120.0,
        sharpness_raw=sharpness,
        is_prominent=True,
        is_blinking=is_blinking,
        blink_uncertain=uncertain,
    )


def test_sharp_beats_blurred_and_good_exposure_beats_blown_out() -> None:
    sharp = _checker_image()
    blurred = sharp.filter(ImageFilter.GaussianBlur(radius=4.0))
    overexposed = Image.fromarray(np.full((256, 256, 3), 254, dtype=np.uint8), mode="RGB")

    analyzer = NullFaceAnalyzer()
    m_sharp = evaluate_image_quality(sharp, 256 * 256, analyzer)
    m_blur = evaluate_image_quality(blurred, 256 * 256, analyzer)
    m_over = evaluate_image_quality(overexposed, 256 * 256, analyzer)

    scores = score_cluster([m_sharp, m_blur, m_over])
    assert scores[0].total_score > scores[1].total_score
    assert scores[0].total_score > scores[2].total_score
    assert any("blurrier" in r for r in scores[1].reasons)
    assert any("overexposed" in r for r in scores[2].reasons)


def test_eyes_open_beats_blink_and_group_shot_catches_one_blink() -> None:
    open_shot = ImageQualityMetrics(
        global_sharpness_raw=300.0,
        tenengrad_raw=2000.0,
        exposure_score=0.95,
        highlight_clip_ratio=0.0,
        shadow_clip_ratio=0.0,
        pixel_count=4_000_000,
        faces=[_face(x1=0.1), _face(x1=0.5)],
    )
    one_blinking = ImageQualityMetrics(
        global_sharpness_raw=310.0,
        tenengrad_raw=2050.0,
        exposure_score=0.95,
        highlight_clip_ratio=0.0,
        shadow_clip_ratio=0.0,
        pixel_count=4_000_000,
        faces=[_face(x1=0.1), _face(x1=0.5, blink_l=0.91, blink_r=0.88, is_blinking=True)],
    )

    scores = score_cluster([open_shot, one_blinking])
    assert scores[0].total_score > scores[1].total_score + 0.4
    assert scores[1].blinking_faces == 1
    assert any("eyes closed" in r for r in scores[1].reasons)


def test_face_sharpness_outweighs_background_sharpness() -> None:
    sharp_face = ImageQualityMetrics(
        global_sharpness_raw=260.0,
        tenengrad_raw=1500.0,
        exposure_score=0.9,
        highlight_clip_ratio=0.0,
        shadow_clip_ratio=0.0,
        pixel_count=4_000_000,
        faces=[_face(sharpness=500.0)],
    )
    soft_face = ImageQualityMetrics(
        global_sharpness_raw=340.0,
        tenengrad_raw=1900.0,
        exposure_score=0.9,
        highlight_clip_ratio=0.0,
        shadow_clip_ratio=0.0,
        pixel_count=4_000_000,
        faces=[_face(sharpness=90.0)],
    )

    scores = score_cluster([sharp_face, soft_face])
    assert scores[0].total_score > scores[1].total_score
    assert any("softer face focus" in r for r in scores[1].reasons)


def test_uncertain_blink_does_not_apply_hard_penalty() -> None:
    uncertain = ImageQualityMetrics(
        global_sharpness_raw=300.0,
        tenengrad_raw=2000.0,
        exposure_score=0.95,
        highlight_clip_ratio=0.0,
        shadow_clip_ratio=0.0,
        pixel_count=4_000_000,
        faces=[_face(blink_l=0.55, blink_r=0.52, is_blinking=False, uncertain=True)],
    )
    scores = score_cluster([uncertain])
    assert scores[0].blink_penalty == 0.0
    assert any("uncertain" in r for r in scores[0].reasons)


def test_parallel_analyze_candidates_creates_and_closes_worker_analyzers(tmp_path: Path) -> None:
    imgs = []
    for i in range(5):
        p = tmp_path / f"c_{i}.png"
        _checker_image((128, 128)).save(p)
        meta = read_image_metadata(p, tmp_path)
        assert meta is not None
        imgs.append(meta)

    created: list[object] = []

    class TrackingAnalyzer:
        backend_name = "track_v1"

        def __init__(self) -> None:
            self.closed = False
            created.append(self)

        def analyze(self, rgb: Image.Image) -> list[FaceMetrics]:
            return []

        def close(self) -> None:
            self.closed = True

    outer = NullFaceAnalyzer()
    results = analyze_candidates(
        imgs,
        list(range(5)),
        outer,
        analyzer_factory=TrackingAnalyzer,
        max_workers=3,
    )
    assert len(results) == 5
    assert len(created) >= 1
    assert all(a.closed for a in created)  # type: ignore[attr-defined]
