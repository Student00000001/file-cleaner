"""Configuration, presets, and shared constants for file-cleaner."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .paths import cache_path_for, default_model_dir

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".heic"})

PresetName = Literal["strict", "balanced", "loose"]
DeleteMode = Literal["recycle", "quarantine", "permanent"]
FaceBackendName = Literal["auto", "mediapipe", "none"]
EmbedderBackendName = Literal["auto", "onnx", "torch"]

DEFAULT_MODEL_DIR = default_model_dir()
DEFAULT_DINOV2_MODEL = "vit_small_patch14_dinov2.lvd142m"
ONNX_DINOV2_FILENAME = "dinov2_vits14.onnx"
MEDIAPIPE_FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MEDIAPIPE_FACE_LANDMARKER_FILENAME = "face_landmarker.task"


@dataclass(frozen=True)
class SimilarityPreset:
    """Clustering thresholds for a named sensitivity preset."""

    name: PresetName
    sim_threshold: float
    centroid_threshold: float
    ssim_threshold: float | None
    max_time_gap_seconds: float | None
    description: str


PRESETS: dict[PresetName, SimilarityPreset] = {
    "strict": SimilarityPreset(
        name="strict",
        sim_threshold=0.90,
        centroid_threshold=0.86,
        ssim_threshold=0.55,
        max_time_gap_seconds=30.0,
        description="Only very close same-still bursts (within 30 s when EXIF exists).",
    ),
    "balanced": SimilarityPreset(
        name="balanced",
        sim_threshold=0.84,
        centroid_threshold=0.79,
        ssim_threshold=0.40,
        max_time_gap_seconds=60.0,
        description="Recommended default for same-scene retakes and bursts (within 60 s).",
    ),
    "loose": SimilarityPreset(
        name="loose",
        sim_threshold=0.76,
        centroid_threshold=0.70,
        ssim_threshold=None,
        max_time_gap_seconds=300.0,
        description="Broader visual matching for looser retakes (within 5 min).",
    ),
}


@dataclass(frozen=True)
class ScoringWeights:
    """Relative weights and thresholds for photo quality ranking."""

    # Eye-blink thresholds (MediaPipe eyeBlink blendshape in [0, 1], higher = more closed)
    blink_closed_threshold: float = 0.45
    blink_severe_threshold: float = 0.65
    # Eye Aspect Ratio fallback thresholds (lower = more closed)
    ear_closed_threshold: float = 0.19
    ear_open_reference: float = 0.30
    # Ignore tiny background bystanders whose box area < fraction of largest face
    min_relative_face_area: float = 0.25
    # Ignore extremely small faces relative to image area
    min_image_face_area_ratio: float = 0.002
    # Max |yaw| or |pitch| degrees before reducing blink confidence
    max_reliable_head_angle_deg: float = 38.0
    # Composite score weights when faces are present (sum ~ 1.0 before penalties)
    face_eye_weight: float = 0.45
    face_sharpness_weight: float = 0.28
    face_global_sharpness_weight: float = 0.12
    face_exposure_weight: float = 0.10
    face_smile_weight: float = 0.05
    # Composite score weights when no prominent faces are present
    scene_sharpness_weight: float = 0.72
    scene_exposure_weight: float = 0.23
    scene_resolution_weight: float = 0.05
    # Hard penalty subtracted per shot with confident closed eyes on any prominent face
    confident_blink_penalty: float = 0.38
    partial_blink_penalty: float = 0.18
    # Small tie-breaker weight for pixel count when faces are present
    resolution_tiebreak_weight: float = 0.02


@dataclass(frozen=True)
class ScanConfig:
    """Runtime configuration passed through scanning, grouping, scoring, and planning."""

    root_dir: Path
    preset: PresetName = "balanced"
    sim_threshold: float | None = None
    centroid_threshold: float | None = None
    ssim_threshold: float | None = None
    use_ssim_guard: bool = True
    max_time_gap_seconds: float | None = None
    no_time_filter: bool = False
    model_dir: Path = DEFAULT_MODEL_DIR
    embedding_model_name: str = DEFAULT_DINOV2_MODEL
    embedder_backend: EmbedderBackendName = "auto"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    batch_size: int = 32
    max_workers: int | None = None
    face_backend: FaceBackendName = "auto"
    cache_path: Path | None = None
    offline: bool = True
    scoring: ScoringWeights = field(default_factory=ScoringWeights)

    def resolved_sim_threshold(self) -> float:
        return self.sim_threshold if self.sim_threshold is not None else PRESETS[self.preset].sim_threshold

    def resolved_centroid_threshold(self) -> float:
        return (
            self.centroid_threshold
            if self.centroid_threshold is not None
            else PRESETS[self.preset].centroid_threshold
        )

    def resolved_ssim_threshold(self) -> float | None:
        if not self.use_ssim_guard:
            return None
        if self.ssim_threshold is not None:
            return self.ssim_threshold
        return PRESETS[self.preset].ssim_threshold

    def resolved_max_time_gap(self) -> float | None:
        if self.no_time_filter:
            return None
        if self.max_time_gap_seconds is not None:
            return self.max_time_gap_seconds
        return PRESETS[self.preset].max_time_gap_seconds

    def resolved_cache_path(self) -> Path:
        if self.cache_path is not None:
            return self.cache_path
        return cache_path_for(self.root_dir)
