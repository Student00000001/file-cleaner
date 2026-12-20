"""Pluggable local face & blink analyzer (MediaPipe Face Landmarker)."""

from __future__ import annotations

import logging
import math
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from .config import (
    DEFAULT_MODEL_DIR,
    MEDIAPIPE_FACE_LANDMARKER_FILENAME,
    MEDIAPIPE_FACE_LANDMARKER_URL,
    FaceBackendName,
    ScoringWeights,
)

logger = logging.getLogger(__name__)

# Standard MediaPipe FaceMesh eye contour indices:
# [outer_corner, upper_1, upper_2, inner_corner, lower_2, lower_1]
_LEFT_EYE_IDX = (33, 160, 158, 133, 153, 144)
_RIGHT_EYE_IDX = (362, 385, 387, 263, 373, 380)


@dataclass(frozen=True)
class FaceMetrics:
    """Serializable per-face analysis used for ranking and UI overlays."""

    bbox: tuple[float, float, float, float]  # normalized (x1, y1, x2, y2) in [0, 1]
    area_ratio: float
    blink_left: float  # [0, 1], higher = more closed
    blink_right: float  # [0, 1], higher = more closed
    ear_left: float  # Eye Aspect Ratio (lower = more closed)
    ear_right: float
    smile_score: float  # [0, 1]
    yaw_deg: float
    pitch_deg: float
    eye_region_brightness: float  # mean grayscale [0, 255] around eyes
    sharpness_raw: float  # Laplacian variance inside normalized face crop
    is_prominent: bool
    is_blinking: bool
    blink_uncertain: bool

    def to_dict(self) -> dict:
        data = asdict(self)
        data["bbox"] = [float(v) for v in self.bbox]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> FaceMetrics:
        bbox = tuple(float(v) for v in data["bbox"])
        assert len(bbox) == 4
        return cls(
            bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
            area_ratio=float(data["area_ratio"]),
            blink_left=float(data["blink_left"]),
            blink_right=float(data["blink_right"]),
            ear_left=float(data["ear_left"]),
            ear_right=float(data["ear_right"]),
            smile_score=float(data["smile_score"]),
            yaw_deg=float(data["yaw_deg"]),
            pitch_deg=float(data["pitch_deg"]),
            eye_region_brightness=float(data["eye_region_brightness"]),
            sharpness_raw=float(data["sharpness_raw"]),
            is_prominent=bool(data["is_prominent"]),
            is_blinking=bool(data["is_blinking"]),
            blink_uncertain=bool(data["blink_uncertain"]),
        )


class FaceAnalyzer(Protocol):
    backend_name: str

    def analyze(self, rgb: Image.Image) -> list[FaceMetrics]: ...

    def close(self) -> None: ...


def mediapipe_model_path(model_dir: Path = DEFAULT_MODEL_DIR) -> Path:
    return model_dir / MEDIAPIPE_FACE_LANDMARKER_FILENAME


def download_mediapipe_model(model_dir: Path = DEFAULT_MODEL_DIR) -> Path:
    """Download the official MediaPipe Face Landmarker float16 task bundle once."""
    model_dir.mkdir(parents=True, exist_ok=True)
    target = mediapipe_model_path(model_dir)
    if target.exists() and target.stat().st_size > 100_000:
        logger.info("MediaPipe model already present at %s", target)
        return target
    logger.info("Downloading MediaPipe Face Landmarker to %s ...", target)
    tmp_path = target.with_suffix(".task.part")
    urllib.request.urlretrieve(MEDIAPIPE_FACE_LANDMARKER_URL, tmp_path)
    tmp_path.replace(target)
    return target


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _compute_ear(landmarks: list, indices: tuple[int, int, int, int, int, int], w: int, h: int) -> float:
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in indices]
    horiz = _dist(pts[0], pts[3])
    if horiz <= 1e-6:
        return 0.0
    vert = _dist(pts[1], pts[5]) + _dist(pts[2], pts[4])
    return float(vert / (2.0 * horiz))


def _eye_brightness(gray: np.ndarray, landmarks: list, w: int, h: int) -> float:
    xs = [landmarks[i].x * w for i in (*_LEFT_EYE_IDX, *_RIGHT_EYE_IDX)]
    ys = [landmarks[i].y * h for i in (*_LEFT_EYE_IDX, *_RIGHT_EYE_IDX)]
    x1 = max(0, int(min(xs) - 4))
    x2 = min(w, int(max(xs) + 4))
    y1 = max(0, int(min(ys) - 4))
    y2 = min(h, int(max(ys) + 4))
    if x2 <= x1 or y2 <= y1:
        return 128.0
    return float(gray[y1:y2, x1:x2].mean())


def _face_sharpness_laplacian(gray: np.ndarray, bbox: tuple[float, float, float, float]) -> float:
    """Compute Laplacian variance on a 160x160 normalized crop of the face ROI."""
    import cv2

    h, w = gray.shape
    x1 = max(0, int(bbox[0] * w))
    y1 = max(0, int(bbox[1] * h))
    x2 = min(w, int(bbox[2] * w))
    y2 = min(h, int(bbox[3] * h))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return 0.0
    crop = gray[y1:y2, x1:x2]
    resized = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(resized, cv2.CV_64F).var())


def _head_angles_from_matrix(matrix: np.ndarray | None) -> tuple[float, float]:
    """Extract approximate (yaw_deg, pitch_deg) from MediaPipe 4x4 facial matrix."""
    if matrix is None:
        return 0.0, 0.0
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.shape != (4, 4):
        return 0.0, 0.0
    rot = mat[:3, :3]
    yaw = math.degrees(math.atan2(rot[0, 2], rot[2, 2]))
    denom = math.hypot(rot[0, 2], rot[2, 2])
    pitch = math.degrees(math.atan2(-rot[1, 2], max(denom, 1e-8)))
    return float(yaw), float(pitch)


class MediaPipeFaceAnalyzer:
    """Face, landmark, head-pose, smile, and blink analyzer using MediaPipe Tasks."""

    backend_name = "mediapipe_v1"

    def __init__(
        self,
        model_dir: Path = DEFAULT_MODEL_DIR,
        weights: ScoringWeights | None = None,
        max_faces: int = 12,
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._weights = weights or ScoringWeights()
        model_path = mediapipe_model_path(model_dir)
        if not model_path.exists():
            raise RuntimeError(
                f"MediaPipe Face Landmarker model not found at {model_path}. "
                "Run `file-cleaner setup` once while online."
            )

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=max_faces,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def analyze(self, rgb: Image.Image) -> list[FaceMetrics]:
        import cv2

        arr = np.asarray(rgb, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError("Expected RGB uint8 image array")
        h, w = arr.shape[:2]
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(arr))
        result = self._landmarker.detect(mp_img)
        if not result.face_landmarks:
            return []

        raw_entries: list[dict] = []
        weights = self._weights

        for idx, landmarks in enumerate(result.face_landmarks):
            xs = [lm.x for lm in landmarks]
            ys = [lm.y for lm in landmarks]
            pad_x = (max(xs) - min(xs)) * 0.08
            pad_y = (max(ys) - min(ys)) * 0.10
            bbox = (
                max(0.0, min(xs) - pad_x),
                max(0.0, min(ys) - pad_y),
                min(1.0, max(xs) + pad_x),
                min(1.0, max(ys) + pad_y),
            )
            area_ratio = max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))

            blend = {}
            if result.face_blendshapes and idx < len(result.face_blendshapes):
                blend = {cat.category_name: float(cat.score) for cat in result.face_blendshapes[idx]}

            blink_l = blend.get("eyeBlinkLeft", 0.0)
            blink_r = blend.get("eyeBlinkRight", 0.0)
            smile = 0.5 * (blend.get("mouthSmileLeft", 0.0) + blend.get("mouthSmileRight", 0.0))

            ear_l = _compute_ear(landmarks, _LEFT_EYE_IDX, w, h)
            ear_r = _compute_ear(landmarks, _RIGHT_EYE_IDX, w, h)

            matrix = None
            if result.facial_transformation_matrixes and idx < len(
                result.facial_transformation_matrixes
            ):
                matrix = result.facial_transformation_matrixes[idx]
            yaw_deg, pitch_deg = _head_angles_from_matrix(matrix)

            eye_luma = _eye_brightness(gray, landmarks, w, h)
            sharp_raw = _face_sharpness_laplacian(gray, bbox)

            raw_entries.append(
                {
                    "bbox": bbox,
                    "area_ratio": area_ratio,
                    "blink_left": blink_l,
                    "blink_right": blink_r,
                    "ear_left": ear_l,
                    "ear_right": ear_r,
                    "smile_score": smile,
                    "yaw_deg": yaw_deg,
                    "pitch_deg": pitch_deg,
                    "eye_region_brightness": eye_luma,
                    "sharpness_raw": sharp_raw,
                }
            )

        max_area = max((e["area_ratio"] for e in raw_entries), default=0.0)
        faces: list[FaceMetrics] = []
        for entry in raw_entries:
            area = entry["area_ratio"]
            is_prominent = (
                area >= weights.min_image_face_area_ratio
                and area >= max_area * weights.min_relative_face_area
            )
            max_blink = max(entry["blink_left"], entry["blink_right"])
            min_ear = min(entry["ear_left"], entry["ear_right"])
            extreme_pose = (
                abs(entry["yaw_deg"]) > weights.max_reliable_head_angle_deg
                or abs(entry["pitch_deg"]) > weights.max_reliable_head_angle_deg
            )
            very_dark_eyes = entry["eye_region_brightness"] < 28.0
            blink_uncertain = extreme_pose or very_dark_eyes

            blend_closed = max_blink >= weights.blink_closed_threshold
            blend_severe = max_blink >= weights.blink_severe_threshold
            ear_closed = min_ear <= weights.ear_closed_threshold

            # Treat as blinking when blendshape is strongly closed, or moderately closed + EAR agrees.
            is_blinking = bool(blend_severe or (blend_closed and ear_closed))
            if blink_uncertain and not (blend_severe and ear_closed):
                is_blinking = False

            faces.append(
                FaceMetrics(
                    bbox=entry["bbox"],
                    area_ratio=round(entry["area_ratio"], 5),
                    blink_left=round(entry["blink_left"], 4),
                    blink_right=round(entry["blink_right"], 4),
                    ear_left=round(entry["ear_left"], 4),
                    ear_right=round(entry["ear_right"], 4),
                    smile_score=round(entry["smile_score"], 4),
                    yaw_deg=round(entry["yaw_deg"], 2),
                    pitch_deg=round(entry["pitch_deg"], 2),
                    eye_region_brightness=round(entry["eye_region_brightness"], 2),
                    sharpness_raw=round(entry["sharpness_raw"], 3),
                    is_prominent=is_prominent,
                    is_blinking=is_blinking,
                    blink_uncertain=blink_uncertain,
                )
            )

        faces.sort(key=lambda f: f.bbox[0])
        return faces

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None


class NullFaceAnalyzer:
    """No-op analyzer used when face detection is explicitly disabled."""

    backend_name = "none"

    def analyze(self, rgb: Image.Image) -> list[FaceMetrics]:
        return []

    def close(self) -> None:
        return None


def create_face_analyzer(
    backend: FaceBackendName = "auto",
    model_dir: Path = DEFAULT_MODEL_DIR,
    weights: ScoringWeights | None = None,
) -> FaceAnalyzer:
    """Construct the requested face/blink analyzer backend."""
    if backend == "none":
        return NullFaceAnalyzer()
    return MediaPipeFaceAnalyzer(model_dir=model_dir, weights=weights)
