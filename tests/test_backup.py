"""Tests for in-target backup/ folder, alternate naming, skip guards, and executor hook."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from file_cleaner.backup import backup_entire_folder, estimate_folder_size
from file_cleaner.executor import apply_plan, undo_manifest
from file_cleaner.planner import ActionPlan, PlannedCluster, PlannedItem
from file_cleaner.scanner import discover_image_paths, find_existing_backup_dir


def test_backup_creates_backup_folder_inside_target_with_all_subfolders(tmp_path: Path) -> None:
    root = tmp_path / "photos"
    sub = root / "day1" / "alice"
    sub.mkdir(parents=True)
    (root / "a.jpg").write_bytes(b"AAA")
    (sub / "b.heic").write_bytes(b"BBBBBB")
    (sub / "notes.txt").write_text("keep non-image files too", encoding="utf-8")
    internal = root / ".file_cleaner"
    internal.mkdir()
    (internal / "cache.sqlite3").write_bytes(b"INTERNAL")

    count, size = estimate_folder_size(root)
    assert count == 3
    assert size == 3 + 6 + len("keep non-image files too")

    result = backup_entire_folder(root)
    assert result.backup_dir == root / "backup"
    assert result.used_alternate_name is False
    assert result.file_count == 3
    assert result.total_bytes == size
    assert (result.backup_dir / "a.jpg").read_bytes() == b"AAA"
    assert (result.backup_dir / "day1" / "alice" / "b.heic").read_bytes() == b"BBBBBB"
    assert (
        result.backup_dir / "day1" / "alice" / "notes.txt"
    ).read_text(encoding="utf-8") == "keep non-image files too"
    assert not (result.backup_dir / ".file_cleaner").exists()
    assert not (result.backup_dir / "backup").exists()

    # Discovery finds backup/ warning and skips images inside backup/
    assert find_existing_backup_dir(root) == root / "backup"
    found = discover_image_paths(root)
    rels = [p.relative_to(root).as_posix() for p in found]
    assert rels == ["a.jpg", "day1/alice/b.heic"]


def test_existing_backup_is_never_overwritten_and_low_disk_space_aborts(tmp_path: Path) -> None:
    root = tmp_path / "photos"
    root.mkdir()
    (root / "a.jpg").write_bytes(b"A" * 100)
    existing = root / "backup"
    existing.mkdir()
    (existing / "old.jpg").write_bytes(b"OLD")

    result = backup_entire_folder(root)
    assert result.used_alternate_name is True
    assert result.backup_dir != existing
    assert result.backup_dir.name.startswith("backup_")
    assert (existing / "old.jpg").read_bytes() == b"OLD"
    assert (result.backup_dir / "a.jpg").read_bytes() == b"A" * 100

    with pytest.raises(ValueError, match="cannot be the target folder itself"):
        backup_entire_folder(root, backup_dir=root)

    fake_usage = type("Usage", (), {"total": 1000, "used": 999, "free": 10})()
    with patch("file_cleaner.backup.shutil.disk_usage", return_value=fake_usage):
        with pytest.raises(RuntimeError, match="Not enough free disk space"):
            backup_entire_folder(root)


def test_apply_plan_leaves_zero_dot_file_cleaner_folder_and_undo_restores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_appdata = tmp_path / "appdata"
    monkeypatch.setenv("LOCALAPPDATA", str(fake_appdata))

    root = tmp_path / "album"
    root.mkdir()
    keep = root / "open.jpg"
    delete = root / "blink.jpg"
    keep.write_bytes(b"OPEN_IMG")
    delete.write_bytes(b"BLINK_IMG")

    plan = ActionPlan(
        version=1,
        created_at="2026-12-20T00:00:00+00:00",
        root_dir=str(root.resolve()),
        preset="balanced",
        device="cpu",
        face_backend="none",
        total_scanned=2,
        clusters=[
            PlannedCluster(
                cluster_id="cluster-0001",
                min_pair_sim=0.92,
                avg_pair_sim=0.92,
                max_pair_sim=0.92,
                items=[
                    PlannedItem(str(keep.resolve()), "open.jpg", 8, 100, 100, None, "keep", 1, 0.9, [], {}),
                    PlannedItem(str(delete.resolve()), "blink.jpg", 9, 100, 100, None, "delete", 2, 0.3, ["eyes closed"], {}),
                ],
            )
        ],
    )

    res = apply_plan(plan, mode="quarantine", backup_before_apply=True)
    assert res.backup_result is not None
    assert res.backup_result.backup_dir == root / "backup"
    assert (root / "backup" / "open.jpg").read_bytes() == b"OPEN_IMG"
    assert (root / "backup" / "blink.jpg").read_bytes() == b"BLINK_IMG"
    assert not (root / ".file_cleaner").exists()
    assert keep.exists() and not delete.exists()

    assert res.manifest_path is not None
    assert fake_appdata in res.manifest_path.parents
    restored, in_recycle, skipped = undo_manifest(res.manifest_path)
    assert (restored, in_recycle, skipped) == (1, 0, 0)
    assert delete.exists() and delete.read_bytes() == b"BLINK_IMG"
    assert (root / "backup").exists()
