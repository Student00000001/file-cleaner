"""Command-line interface for file-cleaner."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .app_ui import serve_app_ui
from .cache import ScanCache
from .config import (
    DEFAULT_DINOV2_MODEL,
    DEFAULT_MODEL_DIR,
    PRESETS,
    ScanConfig,
)
from .embeddings import DinoEmbedder, download_dinov2_weights
from .executor import apply_plan, undo_manifest
from .faces import create_face_analyzer, download_mediapipe_model
from .grouping import cluster_similar_images
from .paths import configure_runtime_env, session_dir_for
from .planner import ActionPlan, build_action_plan
from .scanner import discover_image_paths, find_existing_backup_dir, read_images_metadata_parallel
from .scoring import analyze_candidates
from .web_review import serve_review_ui


def _fmt_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


def _progress_printer(prefix: str):
    last_len = [0]

    def _emit(done: int, total: int, label: str) -> None:
        short = label if len(label) <= 52 else "..." + label[-49:]
        msg = f"\r{prefix} [{done}/{total}] {short}"
        pad = max(0, last_len[0] - len(msg))
        last_len[0] = len(msg)
        sys.stdout.write(msg + (" " * pad))
        sys.stdout.flush()
        if done >= total:
            sys.stdout.write("\n")
            sys.stdout.flush()

    return _emit


def _cmd_setup(args: argparse.Namespace) -> int:
    model_dir = Path(args.model_dir).resolve()
    print(f"Downloading local visual AI models into {model_dir} ...")
    hf_dir = download_dinov2_weights(model_name=args.embedding_model, model_dir=model_dir)
    print(f"  [OK] DINOv2 ({args.embedding_model}) cached in {hf_dir}")
    mp_path = download_mediapipe_model(model_dir=model_dir)
    print(f"  [OK] MediaPipe Face Landmarker saved to {mp_path}")
    print("Setup complete. All future scans run 100% offline.")
    return 0


def _print_plan_summary(plan: ActionPlan) -> None:
    print(
        f"\nScanned {plan.total_scanned} images using DINOv2 ({plan.device}) "
        f"+ {plan.face_backend} [preset={plan.preset}]"
    )
    if not plan.clusters:
        print("No similar photo groups found.")
        return

    print(
        f"Found {len(plan.clusters)} similar group(s) · "
        f"{plan.total_delete_candidates} candidate(s) to remove "
        f"({_fmt_bytes(plan.total_reclaimable_bytes)})\n"
    )
    for cluster in plan.clusters:
        print(
            f"[{cluster.cluster_id}] {len(cluster.items)} similar photos "
            f"(sim avg={cluster.avg_pair_sim:.3f}, min={cluster.min_pair_sim:.3f})"
        )
        for item in cluster.items:
            tag = "KEEP  " if item.decision == "keep" else "DELETE"
            reason_str = "; ".join(item.reasons)
            print(
                f"  {tag} #{item.rank} (score={item.score:+.3f}) {item.rel_path} "
                f"[{item.width}x{item.height}, {_fmt_bytes(item.size_bytes)}] — {reason_str}"
            )
        print()


def _cmd_scan(args: argparse.Namespace) -> int:
    root = Path(args.folder).resolve()
    if not root.is_dir():
        print(f"Error: folder not found: {root}", file=sys.stderr)
        return 2

    quarantine_dir = Path(args.quarantine_dir).resolve() if args.quarantine_dir else None
    exclude_dirs = [quarantine_dir] if quarantine_dir else []

    cfg = ScanConfig(
        root_dir=root,
        preset=args.preset,
        sim_threshold=args.sim_threshold,
        centroid_threshold=args.centroid_threshold,
        ssim_threshold=args.ssim_threshold,
        use_ssim_guard=not args.no_ssim_guard,
        max_time_gap_seconds=args.max_time_gap,
        no_time_filter=args.no_time_filter,
        model_dir=Path(args.model_dir).resolve(),
        embedding_model_name=args.embedding_model,
        device=args.device,
        batch_size=args.batch_size,
        face_backend=args.face_backend,
        offline=not args.online,
    )

    configure_runtime_env()
    existing_bk = find_existing_backup_dir(root)
    if existing_bk:
        print(f"Notice: existing backup folder found at {existing_bk} (skipped during scan, will not be overwritten).")
    paths = discover_image_paths(root, exclude_dirs=exclude_dirs)
    if not paths:
        print(f"No .jpg/.jpeg/.png/.heic files found in {root}")
        return 0
    print(f"Found {len(paths)} supported images in {root}")

    images = read_images_metadata_parallel(
        paths, root, max_workers=cfg.max_workers, progress=_progress_printer("Reading metadata")
    )

    with ScanCache(cfg.resolved_cache_path()) as cache:
        embedder = DinoEmbedder(
            model_name=cfg.embedding_model_name,
            model_dir=cfg.model_dir,
            device=cfg.device,
            batch_size=cfg.batch_size,
            offline=cfg.offline,
            num_workers=cfg.max_workers,
        )
        embeddings, thumbs = embedder.embed_images(
            images,
            cache=cache,
            progress=_progress_printer("Embedding (DINOv2)"),
        )

        clusters = cluster_similar_images(
            images,
            embeddings,
            thumbs if cfg.resolved_ssim_threshold() is not None else None,
            sim_threshold=cfg.resolved_sim_threshold(),
            centroid_threshold=cfg.resolved_centroid_threshold(),
            ssim_threshold=cfg.resolved_ssim_threshold(),
            max_time_gap_seconds=cfg.resolved_max_time_gap(),
        )

        candidate_indices = [idx for c in clusters for idx in c.indices]
        quality_by_idx = {}
        face_backend_name = cfg.face_backend

        if candidate_indices:
            analyzer = create_face_analyzer(
                backend=cfg.face_backend,
                model_dir=cfg.model_dir,
                weights=cfg.scoring,
            )
            face_backend_name = analyzer.backend_name
            try:
                quality_by_idx = analyze_candidates(
                    images,
                    candidate_indices,
                    analyzer,
                    cache=cache,
                    progress=_progress_printer("Analyzing faces/quality"),
                    analyzer_factory=lambda: create_face_analyzer(
                        backend=cfg.face_backend,
                        model_dir=cfg.model_dir,
                        weights=cfg.scoring,
                    ),
                    max_workers=cfg.max_workers,
                )
            finally:
                analyzer.close()

    plan = build_action_plan(
        root,
        images,
        clusters,
        quality_by_idx,
        preset=cfg.preset,
        device=embedder.device,
        face_backend=face_backend_name,
        weights=cfg.scoring,
    )

    from datetime import datetime

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = (
        Path(args.output).resolve()
        if args.output
        else session_dir_for(f"plan_{run_id}") / "plan.json"
    )
    plan.save(output_path)
    _print_plan_summary(plan)
    print(f"Plan saved to: {output_path}")

    if args.auto_apply:
        if plan.total_delete_candidates == 0:
            return 0
        if args.mode == "permanent" and not args.yes_i_am_sure:
            print("Refusing permanent delete without --yes-i-am-sure.", file=sys.stderr)
            return 2
        result = apply_plan(
            plan,
            mode=args.mode,
            quarantine_dir=quarantine_dir,
            backup_before_apply=args.backup,
            backup_dir=Path(args.backup_dir).resolve() if args.backup_dir else None,
        )
        if result.backup_result:
            print(
                f"Backup verified: {result.backup_result.backup_dir} "
                f"({result.backup_result.file_count} files, {_fmt_bytes(result.backup_result.total_bytes)})"
            )
        print(
            f"Applied ({result.mode}): {result.processed_count} removed "
            f"({_fmt_bytes(result.bytes_reclaimed)}). Manifest: {result.manifest_path}"
        )
        return 0

    if args.review:
        serve_review_ui(
            output_path,
            port=args.port,
            mode=args.mode,
            quarantine_dir=quarantine_dir,
            open_browser=not args.no_browser,
        )
    elif plan.total_delete_candidates > 0:
        print(f"\nNext steps:\n  Review visually: file-cleaner review \"{output_path}\"\n  Or apply directly: file-cleaner apply \"{output_path}\" --mode {args.mode}")
    return 0


def _cmd_review(args: argparse.Namespace) -> int:
    plan_path = Path(args.plan).resolve()
    if not plan_path.exists():
        print(f"Error: plan file not found: {plan_path}", file=sys.stderr)
        return 2
    quarantine_dir = Path(args.quarantine_dir).resolve() if args.quarantine_dir else None
    serve_review_ui(
        plan_path,
        port=args.port,
        mode=args.mode,
        quarantine_dir=quarantine_dir,
        open_browser=not args.no_browser,
    )
    return 0


def _cmd_apply(args: argparse.Namespace) -> int:
    plan_path = Path(args.plan).resolve()
    if not plan_path.exists():
        print(f"Error: plan file not found: {plan_path}", file=sys.stderr)
        return 2
    plan = ActionPlan.load(plan_path)
    quarantine_dir = Path(args.quarantine_dir).resolve() if args.quarantine_dir else None

    if args.mode == "permanent" and not args.dry_run and not args.yes_i_am_sure:
        print("Refusing permanent delete without --yes-i-am-sure.", file=sys.stderr)
        return 2

    result = apply_plan(
        plan,
        mode=args.mode,
        dry_run=args.dry_run,
        quarantine_dir=quarantine_dir,
        backup_before_apply=args.backup,
        backup_dir=Path(args.backup_dir).resolve() if args.backup_dir else None,
    )
    if result.backup_result:
        print(
            f"Backup verified: {result.backup_result.backup_dir} "
            f"({result.backup_result.file_count} files, {_fmt_bytes(result.backup_result.total_bytes)})"
        )
    label = "DRY RUN" if result.dry_run else f"APPLIED ({result.mode})"
    print(
        f"{label}: {result.processed_count} file(s), "
        f"{result.skipped_missing_count} already missing, "
        f"{_fmt_bytes(result.bytes_reclaimed)}"
    )
    if result.manifest_path:
        print(f"Manifest saved to: {result.manifest_path}")
    return 0


def _cmd_app(args: argparse.Namespace) -> int:
    from .desktop import launch_desktop_app

    launch_desktop_app(
        model_dir=Path(args.model_dir).resolve(),
        embedding_model=args.embedding_model,
        embedder_backend=args.backend,
        device=args.device,
        face_backend=args.face_backend,
    )
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    serve_app_ui(
        port=args.port,
        model_dir=Path(args.model_dir).resolve(),
        embedding_model=args.embedding_model,
        device=args.device,
        face_backend=args.face_backend,
        open_browser=not args.no_browser,
    )
    return 0


def _cmd_undo(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).resolve()
    if not manifest_path.exists():
        print(f"Error: manifest not found: {manifest_path}", file=sys.stderr)
        return 2
    restored, in_recycle, skipped = undo_manifest(manifest_path)
    print(f"Restored {restored} quarantined file(s).")
    if in_recycle:
        print(f"{in_recycle} item(s) were sent to Windows Recycle Bin — restore them from the Recycle Bin.")
    if skipped:
        print(f"Skipped {skipped} item(s) (permanent delete or missing file).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="file-cleaner",
        description="Find visually similar (non-duplicate) photos locally using visual AI and remove inferior shots.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", help="Download local AI model weights once for offline use.")
    p_setup.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    p_setup.add_argument("--embedding-model", default=DEFAULT_DINOV2_MODEL)
    p_setup.set_defaults(func=_cmd_setup)

    p_scan = sub.add_parser("scan", help="Scan a folder and build a dry-run cleanup plan.")
    p_scan.add_argument("folder", help="Folder to scan recursively (.jpg, .jpeg, .png, .heic).")
    p_scan.add_argument("--preset", choices=list(PRESETS.keys()), default="balanced")
    p_scan.add_argument("--sim-threshold", type=float, default=None)
    p_scan.add_argument("--centroid-threshold", type=float, default=None)
    p_scan.add_argument("--ssim-threshold", type=float, default=None)
    p_scan.add_argument("--no-ssim-guard", action="store_true")
    p_scan.add_argument("--max-time-gap", type=float, default=None, help="Max EXIF seconds between burst shots.")
    p_scan.add_argument("--no-time-filter", action="store_true", help="Ignore EXIF timestamps when clustering.")
    p_scan.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    p_scan.add_argument("--embedding-model", default=DEFAULT_DINOV2_MODEL)
    p_scan.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p_scan.add_argument("--batch-size", type=int, default=32)
    p_scan.add_argument("--face-backend", choices=["auto", "mediapipe", "none"], default="auto")
    p_scan.add_argument("--online", action="store_true", help="Allow HuggingFace network access if weights are missing.")
    p_scan.add_argument("--output", "-o", default=None, help="Output plan JSON path.")
    p_scan.add_argument("--review", action="store_true", help="Open local web gallery immediately after scanning.")
    p_scan.add_argument("--no-browser", action="store_true")
    p_scan.add_argument("--port", type=int, default=8765)
    p_scan.add_argument("--auto-apply", action="store_true", help="Apply deletions immediately without review UI.")
    p_scan.add_argument("--backup", action="store_true", help="Back up entire target folder before removing files.")
    p_scan.add_argument("--backup-dir", default=None, help="Optional custom backup destination (must be outside target).")
    p_scan.add_argument("--mode", choices=["recycle", "quarantine", "permanent"], default="recycle")
    p_scan.add_argument("--quarantine-dir", default=None)
    p_scan.add_argument("--yes-i-am-sure", action="store_true")
    p_scan.set_defaults(func=_cmd_scan)

    p_review = sub.add_parser("review", help="Open localhost side-by-side web gallery for a plan.")
    p_review.add_argument("plan", help="Path to plan.json generated by scan.")
    p_review.add_argument("--port", type=int, default=8765)
    p_review.add_argument("--mode", choices=["recycle", "quarantine", "permanent"], default="recycle")
    p_review.add_argument("--quarantine-dir", default=None)
    p_review.add_argument("--no-browser", action="store_true")
    p_review.set_defaults(func=_cmd_review)

    p_apply = sub.add_parser("apply", help="Apply deletions from a saved plan.json.")
    p_apply.add_argument("plan", help="Path to plan.json.")
    p_apply.add_argument("--mode", choices=["recycle", "quarantine", "permanent"], default="recycle")
    p_apply.add_argument("--quarantine-dir", default=None)
    p_apply.add_argument("--dry-run", action="store_true")
    p_apply.add_argument("--backup", action="store_true", help="Back up entire target folder before removing files.")
    p_apply.add_argument("--backup-dir", default=None, help="Optional custom backup destination (must be outside target).")
    p_apply.add_argument("--yes-i-am-sure", action="store_true")
    p_apply.set_defaults(func=_cmd_apply)

    p_app = sub.add_parser("app", help="Open native desktop app window (no browser, no cmd).")
    p_app.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    p_app.add_argument("--embedding-model", default=DEFAULT_DINOV2_MODEL)
    p_app.add_argument("--backend", choices=["auto", "onnx", "torch"], default="auto")
    p_app.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p_app.add_argument("--face-backend", choices=["auto", "mediapipe", "none"], default="auto")
    p_app.set_defaults(func=_cmd_app)

    p_ui = sub.add_parser("ui", help="Launch browser-based local web interface.")
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    p_ui.add_argument("--embedding-model", default=DEFAULT_DINOV2_MODEL)
    p_ui.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p_ui.add_argument("--face-backend", choices=["auto", "mediapipe", "none"], default="auto")
    p_ui.add_argument("--no-browser", action="store_true")
    p_ui.set_defaults(func=_cmd_ui)

    p_undo = sub.add_parser("undo", help="Restore quarantined files from a JSONL manifest.")
    p_undo.add_argument("manifest", help="Path to manifest-*.jsonl.")
    p_undo.set_defaults(func=_cmd_undo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
