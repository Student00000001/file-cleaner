"""Tests for dry-run, quarantine, undo, recycle mock, and safety guards."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from file_cleaner.executor import apply_plan, undo_manifest
from file_cleaner.planner import ActionPlan, PlannedCluster, PlannedItem


def _make_plan(root: Path, keep: Path, delete: Path) -> ActionPlan:
    return ActionPlan(
        version=1,
        created_at="2026-12-19T00:00:00+00:00",
        root_dir=str(root.resolve()),
        preset="balanced",
        device="cpu",
        face_backend="none",
        total_scanned=2,
        clusters=[
            PlannedCluster(
                cluster_id="cluster-0001",
                min_pair_sim=0.9,
                avg_pair_sim=0.9,
                max_pair_sim=0.9,
                items=[
                    PlannedItem(
                        path=str(keep.resolve()),
                        rel_path=keep.relative_to(root).as_posix(),
                        size_bytes=keep.stat().st_size,
                        width=100,
                        height=100,
                        exif_timestamp=None,
                        decision="keep",
                        rank=1,
                        score=0.95,
                        reasons=["best overall"],
                        score_breakdown={},
                    ),
                    PlannedItem(
                        path=str(delete.resolve()),
                        rel_path=delete.relative_to(root).as_posix(),
                        size_bytes=delete.stat().st_size,
                        width=100,
                        height=100,
                        exif_timestamp=None,
                        decision="delete",
                        rank=2,
                        score=0.35,
                        reasons=["eyes closed"],
                        score_breakdown={},
                    ),
                ],
            )
        ],
    )


def test_dry_run_makes_zero_changes(tmp_path: Path) -> None:
    keep = tmp_path / "keep.jpg"
    delete = tmp_path / "delete.jpg"
    keep.write_bytes(b"KEEPDATA")
    delete.write_bytes(b"DELDATA")

    plan = _make_plan(tmp_path, keep, delete)
    res = apply_plan(plan, mode="quarantine", quarantine_dir=tmp_path / "q", dry_run=True)
    assert res.dry_run is True
    assert res.processed_count == 1
    assert res.manifest_path is None
    assert keep.exists() and delete.exists()


def test_quarantine_preserves_relative_paths_and_undo_restores(tmp_path: Path) -> None:
    root = tmp_path / "photos"
    sub = root / "trip" / "day1"
    sub.mkdir(parents=True)
    keep = sub / "open.jpg"
    delete = sub / "blink.jpg"
    keep.write_bytes(b"OPEN_BYTES")
    delete.write_bytes(b"BLINK_BYTES")

    q_dir = tmp_path / "quarantine"
    plan = _make_plan(root, keep, delete)
    res = apply_plan(plan, mode="quarantine", quarantine_dir=q_dir)

    assert res.processed_count == 1
    assert res.manifest_path is not None and res.manifest_path.exists()
    assert keep.exists()
    assert not delete.exists()
    moved = q_dir / "trip" / "day1" / "blink.jpg"
    assert moved.exists() and moved.read_bytes() == b"BLINK_BYTES"

    restored, in_recycle, skipped = undo_manifest(res.manifest_path)
    assert (restored, in_recycle, skipped) == (1, 0, 0)
    assert delete.exists() and delete.read_bytes() == b"BLINK_BYTES"
    assert not moved.exists()


def test_rejects_path_outside_root_and_empty_cluster(tmp_path: Path) -> None:
    root = tmp_path / "root"
    outside = tmp_path / "outside.jpg"
    root.mkdir()
    outside.write_bytes(b"SECRET")
    keep = root / "keep.jpg"
    keep.write_bytes(b"SAFE")

    bad_plan = ActionPlan(
        version=1,
        created_at="2026-12-19T00:00:00+00:00",
        root_dir=str(root.resolve()),
        preset="balanced",
        device="cpu",
        face_backend="none",
        total_scanned=2,
        clusters=[
            PlannedCluster(
                cluster_id="cluster-0001",
                min_pair_sim=0.9,
                avg_pair_sim=0.9,
                max_pair_sim=0.9,
                items=[
                    PlannedItem(str(keep), "keep.jpg", 4, 10, 10, None, "keep", 1, 1.0, [], {}),
                    PlannedItem(str(outside), "../outside.jpg", 6, 10, 10, None, "delete", 2, 0.2, [], {}),
                ],
            )
        ],
    )
    with pytest.raises(ValueError, match="outside root"):
        apply_plan(bad_plan, mode="quarantine", quarantine_dir=tmp_path / "q")
    assert outside.exists()

    # Empty cluster safety check
    bad_plan.clusters[0].items[0].decision = "delete"
    bad_plan.clusters[0].items[1].path = str(keep)
    with pytest.raises(ValueError, match="zero photos marked 'keep'"):
        apply_plan(bad_plan, mode="recycle")


def test_recycle_mode_calls_send2trash(tmp_path: Path) -> None:
    keep = tmp_path / "keep.jpg"
    delete = tmp_path / "delete.jpg"
    keep.write_bytes(b"K")
    delete.write_bytes(b"D")
    plan = _make_plan(tmp_path, keep, delete)

    with patch("send2trash.send2trash") as mock_trash:
        res = apply_plan(plan, mode="recycle")
        mock_trash.assert_called_once_with(str(delete.resolve()))
    assert res.processed_count == 1
    assert res.manifest_path is not None
