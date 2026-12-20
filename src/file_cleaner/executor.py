"""Safe file deletion executor with dry-run, Recycle Bin, quarantine, and undo."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .backup import BackupResult, backup_entire_folder
from .config import DeleteMode
from .paths import session_dir_for, undo_dir_for
from .planner import ActionPlan


@dataclass(frozen=True)
class ExecutionResult:
    mode: DeleteMode
    dry_run: bool
    processed_count: int
    skipped_missing_count: int
    bytes_reclaimed: int
    manifest_path: Path | None
    backup_result: BackupResult | None = None
    moved_map: dict[str, str] = field(default_factory=dict)


def _is_within_root(target: Path, root: Path) -> bool:
    """Guard against deleting/moving files outside the scanned root directory."""
    try:
        target.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _validate_cluster_safety(plan: ActionPlan) -> None:
    """Ensure no cluster accidentally deletes every single photo unless user explicitly overrides."""
    for cluster in plan.clusters:
        kept = sum(1 for item in cluster.items if item.decision == "keep")
        if cluster.items and kept == 0:
            raise ValueError(
                f"Safety check failed for {cluster.cluster_id}: zero photos marked 'keep'."
            )


def _unique_destination(dest: Path) -> Path:
    if not dest.exists():
        return dest
    stem, suffix = dest.stem, dest.suffix
    counter = 1
    while True:
        candidate = dest.with_name(f"{stem}_{counter}{suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def apply_plan(
    plan: ActionPlan,
    *,
    mode: DeleteMode = "recycle",
    dry_run: bool = False,
    quarantine_dir: Path | None = None,
    manifest_path: Path | None = None,
    allow_empty_cluster: bool = False,
    backup_before_apply: bool = False,
    backup_dir: Path | None = None,
) -> ExecutionResult:
    """Execute deletion decisions from an ActionPlan with strict root-boundary checks."""
    if not allow_empty_cluster:
        _validate_cluster_safety(plan)

    root = Path(plan.root_dir).resolve()
    candidates = [
        (cluster.cluster_id, item)
        for cluster in plan.clusters
        for item in cluster.items
        if item.decision == "delete"
    ]

    for _, item in candidates:
        target = Path(item.path)
        if not _is_within_root(target, root):
            raise ValueError(
                f"Refusing to touch path outside root directory ({root}): {target}"
            )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if mode == "quarantine":
        q_root = quarantine_dir.resolve() if quarantine_dir is not None else undo_dir_for(run_id)
        if not dry_run:
            q_root.mkdir(parents=True, exist_ok=True)
    else:
        q_root = None

    if dry_run:
        bytes_total = sum(
            item.size_bytes for _, item in candidates if Path(item.path).exists()
        )
        missing = sum(1 for _, item in candidates if not Path(item.path).exists())
        return ExecutionResult(
            mode=mode,
            dry_run=True,
            processed_count=len(candidates) - missing,
            skipped_missing_count=missing,
            bytes_reclaimed=bytes_total,
            manifest_path=None,
        )

    backup_result: BackupResult | None = None
    if backup_before_apply and candidates:
        existing_count = sum(1 for _, item in candidates if Path(item.path).exists())
        if existing_count > 0:
            backup_result = backup_entire_folder(root, backup_dir=backup_dir)

    if mode == "recycle":
        from send2trash import send2trash
    else:
        send2trash = None  # type: ignore[assignment]

    if manifest_path is None:
        manifest_path = session_dir_for(run_id) / "manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    processed = 0
    missing = 0
    bytes_reclaimed = 0
    moved_map: dict[str, str] = {}

    with manifest_path.open("a", encoding="utf-8") as log_file:
        for cluster_id, item in candidates:
            src = Path(item.path).resolve()
            if not src.exists():
                missing += 1
                continue

            dest_str: str | None = None
            if mode == "recycle":
                assert send2trash is not None
                send2trash(str(src))
            elif mode == "quarantine":
                assert q_root is not None
                rel = src.relative_to(root)
                dest = _unique_destination(q_root / rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dest))
                dest_str = str(dest.resolve())
                moved_map[str(src)] = dest_str
            elif mode == "permanent":
                src.unlink()
            else:
                raise ValueError(f"Unsupported delete mode: {mode}")

            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "mode": mode,
                "cluster_id": cluster_id,
                "original_path": str(src),
                "destination_path": dest_str,
                "backup_dir": str(backup_result.backup_dir) if backup_result else None,
                "size_bytes": item.size_bytes,
                "score": item.score,
                "reasons": item.reasons,
            }
            log_file.write(json.dumps(entry) + "\n")
            processed += 1
            bytes_reclaimed += item.size_bytes

    return ExecutionResult(
        mode=mode,
        dry_run=False,
        processed_count=processed,
        skipped_missing_count=missing,
        bytes_reclaimed=bytes_reclaimed,
        manifest_path=manifest_path,
        backup_result=backup_result,
        moved_map=moved_map,
    )


def undo_manifest(manifest_path: Path) -> tuple[int, int, int]:
    """Restore quarantined files recorded in a JSONL manifest.

    Returns ``(restored_count, recycle_bin_count, missing_or_skipped_count)``.
    """
    lines = [
        line.strip()
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    restored = 0
    in_recycle = 0
    skipped = 0

    for line in reversed(lines):
        entry = json.loads(line)
        mode = entry.get("mode")
        if mode == "recycle":
            in_recycle += 1
            continue
        if mode != "quarantine":
            skipped += 1
            continue
        dest_str = entry.get("destination_path")
        orig_str = entry.get("original_path")
        if not dest_str or not orig_str:
            skipped += 1
            continue
        dest = Path(dest_str)
        orig = Path(orig_str)
        if not dest.exists():
            skipped += 1
            continue
        target = _unique_destination(orig)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(dest), str(target))
        restored += 1

    return restored, in_recycle, skipped
