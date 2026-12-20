"""Centroid-gated visual similarity clustering without transitive chaining."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from skimage.metrics import structural_similarity as compute_ssim

from .scanner import ImageMetadata

_MAX_ASPECT_RATIO_LOG_DIFF = 0.28  # Reject extreme portrait-vs-landscape mismatches


@dataclass(frozen=True)
class ImageCluster:
    """Group of >= 2 visually similar non-duplicate photos."""

    cluster_id: str
    indices: list[int]
    min_pair_sim: float
    avg_pair_sim: float
    max_pair_sim: float


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (matrix / norms).astype(np.float32, copy=False)


def _aspect_compatible(a: ImageMetadata, b: ImageMetadata) -> bool:
    if a.width <= 0 or a.height <= 0 or b.width <= 0 or b.height <= 0:
        return True
    ar_a = a.width / a.height
    ar_b = b.width / b.height
    return abs(math.log(ar_a / ar_b)) <= _MAX_ASPECT_RATIO_LOG_DIFF


def _time_compatible(
    a: ImageMetadata, b: ImageMetadata, max_time_gap_seconds: float | None
) -> bool:
    if max_time_gap_seconds is None:
        return True
    if a.exif_timestamp is None or b.exif_timestamp is None:
        return True
    return abs(a.exif_timestamp - b.exif_timestamp) <= max_time_gap_seconds


def _pair_ssim(thumb_a: np.ndarray, thumb_b: np.ndarray) -> float:
    return float(compute_ssim(thumb_a, thumb_b, data_range=255))


def cluster_similar_images(
    images: list[ImageMetadata],
    embeddings: np.ndarray,
    thumbs: list[np.ndarray] | None = None,
    *,
    sim_threshold: float = 0.84,
    centroid_threshold: float = 0.79,
    ssim_threshold: float | None = 0.40,
    max_time_gap_seconds: float | None = 60.0,
) -> list[ImageCluster]:
    """Cluster similar photos using centroid + complete-linkage floor gating.

    Every member added to a cluster must:
    1. Have cosine similarity >= ``sim_threshold`` to the cluster seed,
    2. Have cosine similarity >= ``centroid_threshold`` to the cluster centroid,
    3. Have cosine similarity >= ``centroid_threshold`` to *every* existing member
       (prevents transitive chaining across gradual scene drift),
    4. Pass the optional EXIF time window and thumbnail SSIM guards.
    """
    n = len(images)
    if n < 2:
        return []
    if embeddings.shape[0] != n:
        raise ValueError(f"Expected {n} embeddings, got {embeddings.shape[0]}")
    if thumbs is not None and len(thumbs) != n:
        raise ValueError(f"Expected {n} thumbnails, got {len(thumbs)}")

    use_ssim = ssim_threshold is not None and thumbs is not None
    norm_emb = _normalize_rows(embeddings)
    sim_matrix = np.clip(norm_emb @ norm_emb.T, -1.0, 1.0)

    # Precompute valid neighbors for each node passing seed similarity + time + SSIM.
    neighbors: list[list[tuple[float, int]]] = [[] for _ in range(n)]
    ssim_cache: dict[tuple[int, int], float] = {}

    for i in range(n):
        row = sim_matrix[i]
        candidates = np.where(row >= sim_threshold)[0]
        for j_raw in candidates:
            j = int(j_raw)
            if j <= i:
                continue
            if not _aspect_compatible(images[i], images[j]):
                continue
            if not _time_compatible(images[i], images[j], max_time_gap_seconds):
                continue
            sim_val = float(row[j])
            if use_ssim and thumbs is not None:
                key = (i, j)
                score = ssim_cache.get(key)
                if score is None:
                    score = _pair_ssim(thumbs[i], thumbs[j])
                    ssim_cache[key] = score
                if score < ssim_threshold:  # type: ignore[operator]
                    continue
            neighbors[i].append((sim_val, j))
            neighbors[j].append((sim_val, i))

    for i in range(n):
        neighbors[i].sort(key=lambda pair: (-pair[0], images[pair[1]].rel_path.lower()))

    # Process highest-degree nodes first for clean, deterministic clusters.
    order = sorted(
        range(n),
        key=lambda idx: (-len(neighbors[idx]), images[idx].rel_path.lower()),
    )

    assigned = [False] * n
    raw_clusters: list[list[int]] = []

    for seed in order:
        if assigned[seed] or not neighbors[seed]:
            continue
        members = [seed]
        assigned[seed] = True
        centroid_sum = norm_emb[seed].astype(np.float64, copy=True)

        for _, cand in neighbors[seed]:
            if assigned[cand]:
                continue
            centroid_vec = centroid_sum / max(np.linalg.norm(centroid_sum), 1e-12)
            sim_to_centroid = float(np.dot(norm_emb[cand], centroid_vec))
            if sim_to_centroid < centroid_threshold:
                continue
            # Complete-linkage floor prevents chaining across gradual drift.
            if any(float(sim_matrix[cand, m]) < centroid_threshold for m in members):
                continue
            if any(not _time_compatible(images[cand], images[m], max_time_gap_seconds) for m in members):
                continue
            if use_ssim and thumbs is not None:
                ssim_ok = True
                for m in members:
                    a, b = (cand, m) if cand < m else (m, cand)
                    score = ssim_cache.get((a, b))
                    if score is None:
                        score = _pair_ssim(thumbs[a], thumbs[b])
                        ssim_cache[(a, b)] = score
                    if score < ssim_threshold:  # type: ignore[operator]
                        ssim_ok = False
                        break
                if not ssim_ok:
                    continue

            members.append(cand)
            assigned[cand] = True
            centroid_sum += norm_emb[cand]

        if len(members) >= 2:
            raw_clusters.append(sorted(members, key=lambda idx: images[idx].rel_path.lower()))

    raw_clusters.sort(
        key=lambda ms: (
            images[ms[0]].exif_timestamp if images[ms[0]].exif_timestamp is not None else float("inf"),
            images[ms[0]].rel_path.lower(),
        )
    )

    clusters: list[ImageCluster] = []
    for cluster_num, members in enumerate(raw_clusters, start=1):
        pair_sims: list[float] = []
        for pos, i in enumerate(members):
            for j in members[pos + 1 :]:
                pair_sims.append(float(sim_matrix[i, j]))
        clusters.append(
            ImageCluster(
                cluster_id=f"cluster-{cluster_num:04d}",
                indices=members,
                min_pair_sim=round(min(pair_sims), 4),
                avg_pair_sim=round(sum(pair_sims) / len(pair_sims), 4),
                max_pair_sim=round(max(pair_sims), 4),
            )
        )
    return clusters
