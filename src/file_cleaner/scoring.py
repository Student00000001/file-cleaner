"""Image quality metrics and cluster-relative scoring (blinks, blur, exposure)."""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
from PIL import Image

from .cache import ScanCache
from .config import ScoringWeights
from .faces import FaceAnalyzer, FaceMetrics
from .scanner import ImageMetadata, load_rgb_image


@dataclass(frozen=True)
class ImageQualityMetrics:
    """Raw cluster-independent quality measurements for a single photo."""

    global_sharpness_raw: float
    tenengrad_raw: float
    exposure_score: float  # [0, 1], higher is better
    highlight_clip_ratio: float
    shadow_clip_ratio: float
    pixel_count: int
    faces: list[FaceMetrics]

    @property
    def prominent_faces(self) -> list[FaceMetrics]:
        return [f for f in self.faces if f.is_prominent]

    @property
    def blinking_face_count(self) -> int:
        return sum(1 for f in self.prominent_faces if f.is_blinking)

    @property
    def uncertain_blink_count(self) -> int:
        return sum(1 for f in self.prominent_faces if f.blink_uncertain)

    @property
    def face_sharpness_raw(self) -> float:
        prom = self.prominent_faces
        if not prom:
            return 0.0
        # Weight by face area so main subject focus dominates.
        total_area = sum(max(f.area_ratio, 1e-6) for f in prom)
        return sum(f.sharpness_raw * max(f.area_ratio, 1e-6) for f in prom) / total_area

    @property
    def eye_openness_score(self) -> float:
        """Return [0, 1] openness score driven by worst prominent face (group-shot safe)."""
        prom = self.prominent_faces
        if not prom:
            return 1.0
        per_face_open: list[float] = []
        for face in prom:
            if face.blink_uncertain and not face.is_blinking:
                per_face_open.append(0.85)
                continue
            worst_blink = max(face.blink_left, face.blink_right)
            per_face_open.append(max(0.0, min(1.0, 1.0 - worst_blink)))
        # Combine worst face heavily (70%) with average (30%) so one blink stands out.
        return 0.70 * min(per_face_open) + 0.30 * (sum(per_face_open) / len(per_face_open))

    @property
    def smile_score(self) -> float:
        prom = self.prominent_faces
        if not prom:
            return 0.0
        return sum(f.smile_score for f in prom) / len(prom)

    def to_dict(self) -> dict:
        return {
            "global_sharpness_raw": self.global_sharpness_raw,
            "tenengrad_raw": self.tenengrad_raw,
            "exposure_score": self.exposure_score,
            "highlight_clip_ratio": self.highlight_clip_ratio,
            "shadow_clip_ratio": self.shadow_clip_ratio,
            "pixel_count": self.pixel_count,
            "faces": [f.to_dict() for f in self.faces],
        }

    @classmethod
    def from_dict(cls, data: dict) -> ImageQualityMetrics:
        return cls(
            global_sharpness_raw=float(data["global_sharpness_raw"]),
            tenengrad_raw=float(data["tenengrad_raw"]),
            exposure_score=float(data["exposure_score"]),
            highlight_clip_ratio=float(data["highlight_clip_ratio"]),
            shadow_clip_ratio=float(data["shadow_clip_ratio"]),
            pixel_count=int(data["pixel_count"]),
            faces=[FaceMetrics.from_dict(f) for f in data.get("faces", [])],
        )


@dataclass(frozen=True)
class RankedPhotoScore:
    """Final cluster-relative score breakdown and human-readable reasons."""

    total_score: float
    eye_openness: float
    face_sharpness_norm: float
    global_sharpness_norm: float
    exposure_score: float
    smile_score: float
    resolution_norm: float
    blink_penalty: float
    blinking_faces: int
    uncertain_blink_faces: int
    prominent_face_count: int
    reasons: list[str]
    metrics: ImageQualityMetrics

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["metrics"] = self.metrics.to_dict()
        return payload


def _compute_global_sharpness(gray: np.ndarray) -> tuple[float, float]:
    """Compute Laplacian variance and Tenengrad energy on normalized grayscale."""
    import cv2

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))
    return lap_var, tenengrad


def _compute_exposure(gray: np.ndarray) -> tuple[float, float, float]:
    """Score exposure quality in [0, 1] by penalizing clipped highlights & shadows."""
    total = float(gray.size)
    if total <= 0:
        return 0.5, 0.0, 0.0
    highlight_ratio = float(np.count_nonzero(gray >= 252)) / total
    shadow_ratio = float(np.count_nonzero(gray <= 3)) / total
    mean_luma = float(np.mean(gray))
    std_luma = float(np.std(gray))

    # Mild clipping is normal in sunlit scenes; heavy clipping lowers score sharply.
    clip_penalty = min(1.0, (max(0.0, highlight_ratio - 0.02) + max(0.0, shadow_ratio - 0.03)) * 2.5)
    # Ideal average luminance around 120 +/- 55.
    mid_penalty = min(0.45, max(0.0, abs(mean_luma - 120.0) - 40.0) / 140.0)
    # Very flat low-contrast images get a slight penalty.
    flat_penalty = 0.2 if std_luma < 18.0 else 0.0
    score = max(0.0, min(1.0, 1.0 - 0.65 * clip_penalty - mid_penalty - flat_penalty))
    return score, highlight_ratio, shadow_ratio


def evaluate_image_quality(
    rgb: Image.Image,
    pixel_count: int,
    face_analyzer: FaceAnalyzer,
) -> ImageQualityMetrics:
    """Measure raw sharpness, exposure, and face/blink metrics on an upright RGB image."""
    import cv2

    arr = np.asarray(rgb, dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    lap_var, tenengrad = _compute_global_sharpness(gray)
    exposure, hi_clip, lo_clip = _compute_exposure(gray)
    faces = face_analyzer.analyze(rgb)
    return ImageQualityMetrics(
        global_sharpness_raw=round(lap_var, 3),
        tenengrad_raw=round(tenengrad, 3),
        exposure_score=round(exposure, 4),
        highlight_clip_ratio=round(hi_clip, 4),
        shadow_clip_ratio=round(lo_clip, 4),
        pixel_count=pixel_count,
        faces=faces,
    )


def analyze_candidates(
    images: list[ImageMetadata],
    candidate_indices: list[int],
    face_analyzer: FaceAnalyzer,
    cache: ScanCache | None = None,
    progress: Callable[[int, int, str], None] | None = None,
    *,
    analyzer_factory: Callable[[], FaceAnalyzer] | None = None,
    max_workers: int | None = None,
) -> dict[int, ImageQualityMetrics]:
    """Run quality + blink evaluation only on images participating in similar clusters.

    When ``analyzer_factory`` is provided, creates one isolated analyzer per CPU
    worker thread so MediaPipe + OpenCV scoring runs across multiple cores safely.
    """
    unique_indices = sorted(set(candidate_indices))
    total = len(unique_indices)
    out: dict[int, ImageQualityMetrics] = {}
    uncached: list[int] = []
    done = 0

    for idx in unique_indices:
        meta = images[idx]
        if cache is not None:
            cached = cache.get_quality(meta, face_analyzer.backend_name)
            if cached is not None:
                out[idx] = ImageQualityMetrics.from_dict(cached)
                done += 1
                if progress is not None:
                    progress(done, total, f"Loaded cached quality for {meta.rel_path}")
                continue
        uncached.append(idx)

    if not uncached:
        return out

    workers = (
        max_workers
        if max_workers is not None
        else min(6, max(2, (os.cpu_count() or 4) // 2))
    )

    if analyzer_factory is None or len(uncached) <= 1 or workers <= 1:
        for idx in uncached:
            meta = images[idx]
            rgb = load_rgb_image(meta.path, max_side=1280)
            metrics = evaluate_image_quality(rgb, meta.pixel_count, face_analyzer)
            out[idx] = metrics
            if cache is not None:
                cache.put_quality(meta, face_analyzer.backend_name, metrics.to_dict())
            done += 1
            if progress is not None:
                progress(done, total, f"Scored {meta.rel_path}")
        return out

    tls = threading.local()
    created: list[FaceAnalyzer] = []
    created_lock = threading.Lock()

    def _get_worker_analyzer() -> FaceAnalyzer:
        local = getattr(tls, "analyzer", None)
        if local is None:
            local = analyzer_factory()
            tls.analyzer = local
            with created_lock:
                created.append(local)
        return local

    def _score_one(idx: int) -> tuple[int, ImageQualityMetrics]:
        meta = images[idx]
        rgb = load_rgb_image(meta.path, max_side=1280)
        return idx, evaluate_image_quality(rgb, meta.pixel_count, _get_worker_analyzer())

    try:
        with ThreadPoolExecutor(max_workers=min(workers, len(uncached))) as pool:
            futures = {pool.submit(_score_one, idx): idx for idx in uncached}
            for fut in as_completed(futures):
                idx, metrics = fut.result()
                meta = images[idx]
                out[idx] = metrics
                if cache is not None:
                    cache.put_quality(meta, face_analyzer.backend_name, metrics.to_dict())
                done += 1
                if progress is not None:
                    progress(done, total, f"Scored {meta.rel_path}")
    finally:
        for analyzer in created:
            try:
                analyzer.close()
            except Exception:
                pass

    return out


def _ratio_norm(values: list[float]) -> list[float]:
    top = max(values, default=0.0)
    if top <= 1e-9:
        return [1.0 for _ in values]
    return [max(0.0, min(1.0, v / top)) for v in values]


def score_cluster(
    metrics_list: list[ImageQualityMetrics],
    weights: ScoringWeights | None = None,
) -> list[RankedPhotoScore]:
    """Compute cluster-relative scores and human-readable reasons for one cluster."""
    w = weights or ScoringWeights()
    n = len(metrics_list)
    if n == 0:
        return []

    has_any_faces = any(len(m.prominent_faces) > 0 for m in metrics_list)
    global_sharp_vals = [0.65 * m.global_sharpness_raw + 0.35 * (m.tenengrad_raw / 10.0) for m in metrics_list]
    global_sharp_norm = _ratio_norm(global_sharp_vals)
    face_sharp_norm = _ratio_norm([m.face_sharpness_raw for m in metrics_list])
    res_norm = _ratio_norm([float(m.pixel_count) for m in metrics_list])

    scores: list[RankedPhotoScore] = []
    for i, m in enumerate(metrics_list):
        eye_open = m.eye_openness_score
        smile = m.smile_score
        prom = m.prominent_faces
        blink_count = m.blinking_face_count
        uncertain_count = m.uncertain_blink_count
        blink_penalty = 0.0
        reasons: list[str] = []

        if has_any_faces and prom:
            # Determine partial vs confident blink penalty.
            if blink_count > 0:
                blink_penalty = w.confident_blink_penalty
                worst_face = max(prom, key=lambda f: max(f.blink_left, f.blink_right))
                reasons.append(
                    f"eyes closed ({blink_count}/{len(prom)} face"
                    f"{'s' if len(prom) != 1 else ''}: "
                    f"L={worst_face.blink_left:.2f}, R={worst_face.blink_right:.2f})"
                )
            elif any(max(f.blink_left, f.blink_right) >= w.blink_closed_threshold and not f.blink_uncertain for f in prom):
                blink_penalty = w.partial_blink_penalty
                reasons.append("partially closed / squinting eyes")
            elif uncertain_count > 0:
                reasons.append("blink uncertain (angle or dark eyes)")

            raw_score = (
                w.face_eye_weight * eye_open
                + w.face_sharpness_weight * face_sharp_norm[i]
                + w.face_global_sharpness_weight * global_sharp_norm[i]
                + w.face_exposure_weight * m.exposure_score
                + w.face_smile_weight * smile
                + w.resolution_tiebreak_weight * res_norm[i]
                - blink_penalty
            )
            if face_sharp_norm[i] < 0.72:
                reasons.append(f"softer face focus ({face_sharp_norm[i]:.0%} of sharpest)")
        elif has_any_faces and not prom:
            # Face vanished or was missed in one frame of a portrait cluster -> penalize lightly.
            raw_score = (
                w.scene_sharpness_weight * global_sharp_norm[i]
                + w.scene_exposure_weight * m.exposure_score
                + w.scene_resolution_weight * res_norm[i]
                - 0.25
            )
            reasons.append("face not clearly visible")
        else:
            raw_score = (
                w.scene_sharpness_weight * global_sharp_norm[i]
                + w.scene_exposure_weight * m.exposure_score
                + w.scene_resolution_weight * res_norm[i]
            )

        if global_sharp_norm[i] < 0.70:
            reasons.append(f"blurrier ({global_sharp_norm[i]:.0%} of sharpest)")
        if m.highlight_clip_ratio > 0.08:
            reasons.append(f"overexposed highlights ({m.highlight_clip_ratio:.0%})")
        if m.shadow_clip_ratio > 0.12:
            reasons.append(f"crushed shadows ({m.shadow_clip_ratio:.0%})")

        scores.append(
            RankedPhotoScore(
                total_score=round(raw_score, 4),
                eye_openness=round(eye_open, 4),
                face_sharpness_norm=round(face_sharp_norm[i], 4),
                global_sharpness_norm=round(global_sharp_norm[i], 4),
                exposure_score=round(m.exposure_score, 4),
                smile_score=round(smile, 4),
                resolution_norm=round(res_norm[i], 4),
                blink_penalty=round(blink_penalty, 4),
                blinking_faces=blink_count,
                uncertain_blink_faces=uncertain_count,
                prominent_face_count=len(prom),
                reasons=reasons,
                metrics=m,
            )
        )

    return scores
