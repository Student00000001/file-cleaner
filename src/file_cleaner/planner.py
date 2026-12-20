"""Action plan creation and JSON serialization (always keeps best shot per cluster)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from .config import ScoringWeights
from .grouping import ImageCluster
from .scanner import ImageMetadata
from .scoring import ImageQualityMetrics, RankedPhotoScore, score_cluster

Decision = Literal["keep", "delete"]


@dataclass
class PlannedItem:
    """One photo inside a similar-image cluster with its decision and score details."""

    path: str
    rel_path: str
    size_bytes: int
    width: int
    height: int
    exif_timestamp: float | None
    decision: Decision
    rank: int
    score: float
    reasons: list[str]
    score_breakdown: dict


@dataclass
class PlannedCluster:
    """One ranked cluster of >= 2 visually similar photos."""

    cluster_id: str
    min_pair_sim: float
    avg_pair_sim: float
    max_pair_sim: float
    items: list[PlannedItem]

    @property
    def delete_count(self) -> int:
        return sum(1 for item in self.items if item.decision == "delete")


@dataclass
class ActionPlan:
    """Full serializable plan consumed by `review` and `apply`."""

    version: int
    created_at: str
    root_dir: str
    preset: str
    device: str
    face_backend: str
    total_scanned: int
    clusters: list[PlannedCluster]

    @property
    def total_delete_candidates(self) -> int:
        return sum(c.delete_count for c in self.clusters)

    @property
    def total_reclaimable_bytes(self) -> int:
        return sum(
            item.size_bytes
            for c in self.clusters
            for item in c.items
            if item.decision == "delete"
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ActionPlan:
        raw = json.loads(path.read_text(encoding="utf-8"))
        clusters = [
            PlannedCluster(
                cluster_id=c["cluster_id"],
                min_pair_sim=float(c["min_pair_sim"]),
                avg_pair_sim=float(c["avg_pair_sim"]),
                max_pair_sim=float(c["max_pair_sim"]),
                items=[
                    PlannedItem(
                        path=item["path"],
                        rel_path=item["rel_path"],
                        size_bytes=int(item["size_bytes"]),
                        width=int(item["width"]),
                        height=int(item["height"]),
                        exif_timestamp=item.get("exif_timestamp"),
                        decision=item["decision"],
                        rank=int(item["rank"]),
                        score=float(item["score"]),
                        reasons=list(item.get("reasons", [])),
                        score_breakdown=dict(item.get("score_breakdown", {})),
                    )
                    for item in c["items"]
                ],
            )
            for c in raw["clusters"]
        ]
        return cls(
            version=int(raw.get("version", 1)),
            created_at=str(raw["created_at"]),
            root_dir=str(raw["root_dir"]),
            preset=str(raw["preset"]),
            device=str(raw.get("device", "unknown")),
            face_backend=str(raw.get("face_backend", "unknown")),
            total_scanned=int(raw["total_scanned"]),
            clusters=clusters,
        )


def _format_winner_reason(winner: RankedPhotoScore, all_scores: list[RankedPhotoScore]) -> list[str]:
    notes: list[str] = ["best overall in group"]
    if winner.prominent_face_count > 0 and winner.blinking_faces == 0:
        notes.append("eyes open")
    elif winner.prominent_face_count > 0 and winner.blinking_faces > 0:
        notes.append("least-bad shot (kept so moment is not lost)")
    if len(all_scores) > 1 and winner.global_sharpness_norm >= 0.999:
        notes.append("sharpest")
    return notes


def build_action_plan(
    root_dir: Path,
    images: list[ImageMetadata],
    clusters: list[ImageCluster],
    quality_by_index: dict[int, ImageQualityMetrics],
    *,
    preset: str,
    device: str,
    face_backend: str,
    weights: ScoringWeights | None = None,
) -> ActionPlan:
    """Rank every similar cluster, mark #1 as keep, and mark the rest for deletion."""
    planned_clusters: list[PlannedCluster] = []

    for cluster in clusters:
        metrics_list = [quality_by_index[idx] for idx in cluster.indices]
        ranked_scores = score_cluster(metrics_list, weights=weights)

        order = sorted(
            range(len(cluster.indices)),
            key=lambda pos: (
                -ranked_scores[pos].total_score,
                -images[cluster.indices[pos]].pixel_count,
                images[cluster.indices[pos]].rel_path.lower(),
            ),
        )

        items: list[PlannedItem] = []
        for rank_num, pos in enumerate(order, start=1):
            img_meta = images[cluster.indices[pos]]
            sc = ranked_scores[pos]
            decision: Decision = "keep" if rank_num == 1 else "delete"
            if decision == "keep":
                reasons = _format_winner_reason(sc, ranked_scores)
                if sc.uncertain_blink_faces > 0:
                    reasons.append("blink uncertain (angle or dark eyes)")
            else:
                reasons = list(sc.reasons) or ["lower overall quality score than best shot"]

            items.append(
                PlannedItem(
                    path=img_meta.path,
                    rel_path=img_meta.rel_path,
                    size_bytes=img_meta.size_bytes,
                    width=img_meta.width,
                    height=img_meta.height,
                    exif_timestamp=img_meta.exif_timestamp,
                    decision=decision,
                    rank=rank_num,
                    score=sc.total_score,
                    reasons=reasons,
                    score_breakdown=sc.to_dict(),
                )
            )

        planned_clusters.append(
            PlannedCluster(
                cluster_id=cluster.cluster_id,
                min_pair_sim=cluster.min_pair_sim,
                avg_pair_sim=cluster.avg_pair_sim,
                max_pair_sim=cluster.max_pair_sim,
                items=items,
            )
        )

    return ActionPlan(
        version=1,
        created_at=datetime.now(timezone.utc).isoformat(),
        root_dir=str(root_dir.resolve()),
        preset=preset,
        device=device,
        face_backend=face_backend,
        total_scanned=len(images),
        clusters=planned_clusters,
    )
