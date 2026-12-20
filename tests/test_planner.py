"""Tests for planner keep/delete decisions and JSON round-tripping."""

from __future__ import annotations

from pathlib import Path

from file_cleaner.faces import FaceMetrics
from file_cleaner.grouping import ImageCluster
from file_cleaner.planner import ActionPlan, build_action_plan
from file_cleaner.scanner import ImageMetadata
from file_cleaner.scoring import ImageQualityMetrics


def _img(idx: int, w: int = 1000, h: int = 1000) -> ImageMetadata:
    return ImageMetadata(
        path=f"/root/img_{idx}.jpg",
        rel_path=f"img_{idx}.jpg",
        ext=".jpg",
        size_bytes=1024 * (idx + 1),
        mtime_ns=idx,
        width=w,
        height=h,
        exif_timestamp=float(idx),
    )


def _blink_metrics(sharpness: float, pixels: int = 1_000_000) -> ImageQualityMetrics:
    return ImageQualityMetrics(
        global_sharpness_raw=sharpness,
        tenengrad_raw=sharpness * 4,
        exposure_score=0.9,
        highlight_clip_ratio=0.0,
        shadow_clip_ratio=0.0,
        pixel_count=pixels,
        faces=[
            FaceMetrics(
                bbox=(0.2, 0.2, 0.6, 0.7),
                area_ratio=0.2,
                blink_left=0.85,
                blink_right=0.88,
                ear_left=0.1,
                ear_right=0.1,
                smile_score=0.0,
                yaw_deg=0.0,
                pitch_deg=0.0,
                eye_region_brightness=120.0,
                sharpness_raw=sharpness,
                is_prominent=True,
                is_blinking=True,
                blink_uncertain=False,
            )
        ],
    )


def test_keeps_least_bad_photo_even_when_all_blink(tmp_path: Path) -> None:
    images = [_img(0), _img(1)]
    clusters = [ImageCluster("cluster-0001", [0, 1], 0.91, 0.91, 0.91)]
    quality = {0: _blink_metrics(100.0), 1: _blink_metrics(400.0)}

    plan = build_action_plan(
        tmp_path, images, clusters, quality, preset="balanced", device="cpu", face_backend="mediapipe_v1"
    )
    items = plan.clusters[0].items
    assert items[0].rel_path == "img_1.jpg"
    assert items[0].decision == "keep"
    assert any("least-bad" in r for r in items[0].reasons)
    assert items[1].rel_path == "img_0.jpg"
    assert items[1].decision == "delete"

    # Save/load round-trip
    out = tmp_path / "plan.json"
    plan.save(out)
    reloaded = ActionPlan.load(out)
    assert reloaded.to_dict() == plan.to_dict()


def test_tie_breaks_by_higher_resolution(tmp_path: Path) -> None:
    images = [_img(0, w=800, h=600), _img(1, w=1600, h=1200)]
    clusters = [ImageCluster("cluster-0001", [0, 1], 0.95, 0.95, 0.95)]
    base = ImageQualityMetrics(
        global_sharpness_raw=200.0,
        tenengrad_raw=800.0,
        exposure_score=0.9,
        highlight_clip_ratio=0.0,
        shadow_clip_ratio=0.0,
        pixel_count=800 * 600,
        faces=[],
    )
    high = ImageQualityMetrics(**{**base.__dict__, "pixel_count": 1600 * 1200})

    plan = build_action_plan(
        tmp_path, images, clusters, {0: base, 1: high}, preset="balanced", device="cpu", face_backend="none"
    )
    assert plan.clusters[0].items[0].rel_path == "img_1.jpg"
    assert plan.clusters[0].items[0].decision == "keep"
