"""Tests for Large Videos Remover and Old Files Remover (IDs, docs, screenshots)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from file_cleaner.executor import undo_manifest
from file_cleaner.extra_tools import (
    classify_old_file,
    remove_selected_files,
    scan_large_videos,
    scan_old_files,
)


def _set_age_days(path: Path, days: float) -> None:
    ts = time.time() - days * 86400.0
    os.utime(path, (ts, ts))


def test_classify_old_files_detects_ids_screenshots_and_docs() -> None:
    assert classify_old_file(Path("passport_scan.jpg"))[0] == "id"  # type: ignore[index]
    assert classify_old_file(Path("docs/aadhaar_front.png"))[0] == "id"  # type: ignore[index]
    assert classify_old_file(Path("my_ids/card.heic"))[0] == "id"  # type: ignore[index]
    assert classify_old_file(Path("Screenshot_20240101.png"))[0] == "screenshot"  # type: ignore[index]
    assert classify_old_file(Path("Screenshots/IMG_1234.jpg"))[0] == "screenshot"  # type: ignore[index]
    assert classify_old_file(Path("tax/invoice_2023.pdf"))[0] == "document"  # type: ignore[index]
    assert classify_old_file(Path("receipt_cafe.jpg"))[0] == "document"  # type: ignore[index]
    assert classify_old_file(Path("vacation/IMG_4321.jpg")) is None


def test_scan_large_videos_filters_size_skips_backup_and_sorts_desc(tmp_path: Path) -> None:
    root = tmp_path / "media"
    sub = root / "trip"
    bk = root / "backup"
    sub.mkdir(parents=True)
    bk.mkdir(parents=True)

    small = root / "tiny.mp4"
    mid = sub / "clip_mid.mov"
    big = root / "clip_big.mkv"
    bk_vid = bk / "ignored.mp4"
    not_vid = root / "photo.jpg"

    small.write_bytes(b"x" * 100_000)  # ~0.1 MB
    mid.write_bytes(b"x" * (1_500_000))  # ~1.4 MB
    big.write_bytes(b"x" * (2_500_000))  # ~2.4 MB
    bk_vid.write_bytes(b"x" * (3_000_000))
    not_vid.write_bytes(b"x" * (3_000_000))

    items, total = scan_large_videos(root, min_size_mb=1.0)
    assert total == 3
    assert [it.rel_path for it in items] == ["clip_big.mkv", "trip/clip_mid.mov"]


def test_scan_old_files_filters_age_categories_and_skips_backup(tmp_path: Path) -> None:
    root = tmp_path / "downloads"
    bk = root / "backup"
    root.mkdir()
    bk.mkdir()

    old_ss = root / "Screenshot_2023.png"
    old_id = root / "passport_old.jpg"
    old_doc = root / "old_report.pdf"
    new_doc = root / "fresh_report.pdf"
    bk_doc = bk / "backup_report.pdf"
    old_photo = root / "IMG_9999.jpg"

    for p in (old_ss, old_id, old_doc, new_doc, bk_doc, old_photo):
        p.write_bytes(b"DATA")

    _set_age_days(old_ss, 400)
    _set_age_days(old_id, 300)
    _set_age_days(old_doc, 200)
    _set_age_days(new_doc, 10)
    _set_age_days(bk_doc, 500)
    _set_age_days(old_photo, 500)

    items, _ = scan_old_files(root, min_age_days=180)
    assert [(it.rel_path, it.category) for it in items] == [
        ("Screenshot_2023.png", "screenshot"),
        ("passport_old.jpg", "id"),
        ("old_report.pdf", "document"),
    ]

    ss_only, _ = scan_old_files(root, min_age_days=180, include_categories=("screenshot",))
    assert [it.rel_path for it in ss_only] == ["Screenshot_2023.png"]


def test_remove_selected_files_enforces_root_boundary_backup_and_undo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_appdata = tmp_path / "appdata"
    monkeypatch.setenv("LOCALAPPDATA", str(fake_appdata))

    root = tmp_path / "folder"
    root.mkdir()
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(b"SECRET")
    target = root / "old.pdf"
    keep = root / "keep.pdf"
    target.write_bytes(b"OLD_PDF")
    keep.write_bytes(b"KEEP_PDF")

    with pytest.raises(ValueError, match="outside target folder"):
        remove_selected_files(root, [str(outside)], tool_tag="old", backup_before_apply=False)

    res = remove_selected_files(root, [str(target)], tool_tag="old", backup_before_apply=True)
    assert res.processed_count == 1
    assert not target.exists() and keep.exists()
    assert not (root / ".file_cleaner").exists()
    assert (root / "backup" / "old.pdf").read_bytes() == b"OLD_PDF"
    assert res.manifest_path is not None and fake_appdata in res.manifest_path.parents

    restored, _, skipped = undo_manifest(res.manifest_path)
    assert (restored, skipped) == (1, 0)
    assert target.exists() and target.read_bytes() == b"OLD_PDF"
