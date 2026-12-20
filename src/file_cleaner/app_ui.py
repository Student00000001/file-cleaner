"""Unified local desktop app: Tool Grid (AI Photo Cleaner, Large Videos, Old Files)."""

from __future__ import annotations

import hmac
import io
import json
import os
import secrets
import threading
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from .backup import BackupResult
from .cache import ScanCache
from .config import DEFAULT_DINOV2_MODEL, DEFAULT_MODEL_DIR, PRESETS, PresetName, ScanConfig
from .embeddings import DinoEmbedder
from .executor import apply_plan, undo_manifest
from .extra_tools import (
    OldFileCategory,
    remove_selected_files,
    scan_large_videos,
    scan_old_files,
)
from .faces import create_face_analyzer
from .grouping import cluster_similar_images
from .paths import clear_stale_undo_dirs, configure_runtime_env, session_dir_for, undo_dir_for
from .planner import ActionPlan, build_action_plan
from .scanner import (
    discover_image_paths,
    find_existing_backup_dir,
    load_rgb_image,
    read_images_metadata_parallel,
)
from .scoring import analyze_candidates

_APP_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Nebula File Cleaner AI</title>
  <style>
    :root {
      --bg: #0f1115;
      --surface: #171b22;
      --surface-2: #1f2530;
      --border: #2b3342;
      --text: #e8ecf3;
      --muted: #98a2b3;
      --keep: #22c55e;
      --keep-bg: rgba(34, 197, 94, 0.14);
      --del: #ef4444;
      --del-bg: rgba(239, 68, 68, 0.14);
      --warn: #f59e0b;
      --warn-bg: rgba(245, 158, 11, 0.14);
      --accent: #3b82f6;
      --accent-soft: rgba(59, 130, 246, 0.14);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    header {
      position: sticky;
      top: 0;
      z-index: 20;
      background: rgba(15, 17, 21, 0.94);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
      padding: 13px 24px;
      display: flex;
      flex-wrap: wrap;
      gap: 12px 20px;
      align-items: center;
      justify-content: space-between;
    }
    .brand { font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
    .sub-brand { color: var(--muted); font-size: 12px; }
    .wrap { max-width: 1320px; margin: 0 auto; padding: 26px 24px 72px; }

    /* Home Tool Grid */
    .hero { text-align: center; margin: 18px auto 26px; max-width: 680px; }
    .hero h1 { margin: 0 0 8px; font-size: 28px; letter-spacing: -0.02em; }
    .hero p { margin: 0; color: var(--muted); font-size: 14.5px; }
    .tool-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
      gap: 18px;
      max-width: 1020px;
      margin: 0 auto;
    }
    .tool-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 22px;
      text-align: left;
      cursor: pointer;
      display: flex;
      flex-direction: column;
      gap: 12px;
      transition: transform 0.14s ease, border-color 0.16s ease, background 0.16s ease;
    }
    .tool-card:hover {
      transform: translateY(-2px);
      border-color: var(--accent);
      background: #1b212b;
    }
    .tool-icon {
      width: 46px;
      height: 46px;
      border-radius: 12px;
      background: var(--accent-soft);
      border: 1px solid rgba(59, 130, 246, 0.35);
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 22px;
    }
    .tool-icon.videos { background: rgba(168, 85, 247, 0.15); border-color: rgba(168, 85, 247, 0.35); }
    .tool-icon.old { background: rgba(245, 158, 11, 0.15); border-color: rgba(245, 158, 11, 0.38); }
    .tool-tag {
      align-self: flex-start;
      font-size: 11px;
      font-weight: 700;
      padding: 2px 8px;
      border-radius: 999px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--muted);
      letter-spacing: 0.02em;
    }
    .tool-card h2 { margin: 0; font-size: 18px; color: var(--text); }
    .tool-card p { margin: 0; font-size: 13.5px; color: var(--muted); flex: 1; }
    .tool-cta { font-size: 13px; font-weight: 600; color: #93c5fd; margin-top: 4px; }

    /* Forms */
    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 24px;
      max-width: 780px;
      margin: 18px auto;
    }
    .panel h1 { margin: 0 0 6px; font-size: 22px; }
    .panel p.lead { margin: 0 0 20px; color: var(--muted); font-size: 14px; }
    label.field { display: block; font-size: 13px; font-weight: 600; margin-bottom: 6px; }
    .path-row { display: flex; gap: 10px; }
    input[type="text"], input[type="number"], select {
      width: 100%;
      padding: 10px 12px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      font-size: 14px;
      outline: none;
    }
    input:focus, select:focus { border-color: var(--accent); }
    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 16px; }
    @media (max-width: 680px) { .grid-2 { grid-template-columns: 1fr; } .path-row { flex-direction: column; } }
    .checks { margin-top: 16px; display: flex; flex-direction: column; gap: 10px; }
    .cat-row { display: flex; gap: 16px; flex-wrap: wrap; margin-top: 6px; }
    .check-row {
      display: flex;
      align-items: flex-start;
      gap: 10px;
      font-size: 13.5px;
      color: var(--text);
      cursor: pointer;
    }
    .check-row input { margin-top: 3px; accent-color: var(--accent); }
    .check-hint { display: block; color: var(--muted); font-size: 12px; margin-top: 2px; }
    .btn-row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-top: 22px; }
    button {
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      border-radius: 9px;
      padding: 9px 16px;
      font-size: 13.5px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.14s ease, border-color 0.14s ease;
      white-space: nowrap;
    }
    button:hover:not(:disabled) { background: #272f3d; border-color: #475569; }
    button:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn-primary { background: var(--accent); border-color: var(--accent); color: #fff; }
    .btn-primary:hover:not(:disabled) { background: #2563eb; border-color: #2563eb; }
    .btn-danger { background: #dc2626; border-color: #dc2626; color: #fff; }
    .btn-danger:hover:not(:disabled) { background: #b91c1c; border-color: #b91c1c; }
    .btn-small { padding: 6px 12px; font-size: 12.5px; }
    .error-box, .notice-box {
      margin-top: 14px;
      padding: 10px 14px;
      border-radius: 10px;
      font-size: 13px;
      display: none;
    }
    .error-box { background: var(--del-bg); border: 1px solid rgba(239, 68, 68, 0.45); color: #fca5a5; }
    .notice-box { background: var(--warn-bg); border: 1px solid rgba(245, 158, 11, 0.45); color: #fcd34d; }
    .error-box.show, .notice-box.show { display: block; }
    .progress-bar-bg {
      height: 10px;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 999px;
      overflow: hidden;
      margin: 14px 0 8px;
    }
    .progress-bar-fill { height: 100%; width: 0%; background: var(--accent); transition: width 0.25s ease; }

    /* Shared banners & cards */
    .banner {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px 18px;
      margin-bottom: 18px;
      display: flex;
      flex-wrap: wrap;
      gap: 10px 20px;
      align-items: center;
      justify-content: space-between;
    }
    .banner-title { font-weight: 700; font-size: 14.5px; }
    .banner-sub { color: var(--muted); font-size: 12.5px; word-break: break-all; }
    .cluster {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      margin-bottom: 20px;
      overflow: hidden;
    }
    .cluster-head {
      padding: 12px 16px;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }
    .cluster-title { font-weight: 650; font-size: 14px; }
    .cluster-sub { color: var(--muted); font-size: 12px; }
    .lane-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(275px, 1fr));
      gap: 14px;
      padding: 14px;
    }
    .card {
      background: var(--surface-2);
      border: 2px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
    .card.keep { border-color: rgba(34, 197, 94, 0.72); }
    .card.delete { border-color: rgba(239, 68, 68, 0.72); }
    .thumb-wrap { position: relative; background: #090b0f; cursor: zoom-in; line-height: 0; }
    .thumb-wrap img { width: 100%; height: auto; display: block; }
    .card.delete .thumb-wrap img { opacity: 0.76; }
    .face-box { position: absolute; border: 2px solid var(--keep); border-radius: 4px; pointer-events: none; }
    .face-box.blink { border-color: var(--del); border-width: 2.5px; }
    .face-box.uncertain { border-color: var(--warn); border-style: dashed; }
    .face-box.bg { border-color: rgba(148, 163, 184, 0.65); border-style: dashed; border-width: 1.5px; }
    .face-tag {
      position: absolute; left: 0; bottom: calc(100% + 2px);
      font-size: 10px; font-weight: 700; padding: 1px 4px; border-radius: 3px;
      color: #fff; line-height: 1.2; white-space: nowrap; background: rgba(15, 23, 42, 0.85);
    }
    .face-box.blink .face-tag { background: rgba(220, 38, 38, 0.92); }
    .face-box.uncertain .face-tag { background: rgba(217, 119, 6, 0.92); }
    .badge-row { position: absolute; top: 8px; left: 8px; right: 8px; display: flex; justify-content: space-between; pointer-events: none; }
    .badge {
      padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 800;
      letter-spacing: 0.03em; text-transform: uppercase; line-height: 1.25; color: #fff;
    }
    .badge.keep { background: rgba(22, 163, 74, 0.94); }
    .badge.delete { background: rgba(220, 38, 38, 0.94); }
    .badge.rank { background: rgba(15, 23, 42, 0.85); color: #e2e8f0; }
    .card-body { padding: 10px 12px 12px; display: flex; flex-direction: column; gap: 7px; flex: 1; }
    .filename { font-size: 12px; font-weight: 600; word-break: break-all; }
    .dims { font-size: 11px; color: var(--muted); }
    .reasons { display: flex; flex-wrap: wrap; gap: 4px; }
    .chip {
      font-size: 11px; padding: 2px 7px; border-radius: 6px;
      background: var(--surface); border: 1px solid var(--border); color: var(--text);
    }
    .chip.bad { background: var(--del-bg); border-color: rgba(239, 68, 68, 0.4); color: #fca5a5; }
    .chip.good { background: var(--keep-bg); border-color: rgba(34, 197, 94, 0.35); color: #86efac; }
    .chip.warn { background: var(--warn-bg); border-color: rgba(245, 158, 11, 0.42); color: #fcd34d; }
    .toggle-btn { margin-top: auto; width: 100%; }
    .toggle-btn.keep { background: var(--del-bg); border-color: rgba(239, 68, 68, 0.48); color: #fecaca; }
    .toggle-btn.delete { background: var(--keep-bg); border-color: rgba(34, 197, 94, 0.48); color: #bbf7d0; }

    /* Videos & Old Files list rows */
    .file-list { display: flex; flex-direction: column; gap: 10px; }
    .file-row {
      display: grid;
      grid-template-columns: auto 84px 1fr auto;
      gap: 14px;
      align-items: center;
      background: var(--surface);
      border: 1.5px solid var(--border);
      border-radius: 12px;
      padding: 10px 14px;
      cursor: pointer;
    }
    .file-row.selected { border-color: rgba(239, 68, 68, 0.65); background: rgba(239, 68, 68, 0.05); }
    .file-row.kept { border-color: rgba(34, 197, 94, 0.32); }
    .file-row input[type="checkbox"] { width: 18px; height: 18px; accent-color: #dc2626; cursor: pointer; }
    .file-thumb {
      width: 84px; height: 58px; border-radius: 8px; overflow: hidden;
      background: var(--surface-2); border: 1px solid var(--border);
      display: flex; align-items: center; justify-content: center;
      font-size: 11px; font-weight: 800; color: var(--muted);
    }
    .file-thumb img { width: 100%; height: 100%; object-fit: cover; cursor: zoom-in; }
    .file-meta { min-width: 0; }
    .file-name { font-size: 13px; font-weight: 600; word-break: break-all; }
    .file-sub { font-size: 12px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 6px 10px; align-items: center; margin-top: 3px; }
    .state-pill { font-size: 11px; font-weight: 800; padding: 3px 9px; border-radius: 999px; text-transform: uppercase; }
    .state-pill.keep { background: var(--keep-bg); color: #86efac; }
    .state-pill.delete { background: var(--del-bg); color: #fca5a5; }
    @media (max-width: 640px) { .file-row { grid-template-columns: auto 1fr; } .file-thumb, .state-pill { display: none; } }

    /* Confirmation Summary below review */
    .confirm-box {
      margin-top: 24px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px 20px;
    }
    .confirm-box h3 { margin: 0 0 12px; font-size: 15.5px; }
    .confirm-cols { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    @media (max-width: 720px) { .confirm-cols { grid-template-columns: 1fr; } }
    .confirm-col {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
    }
    .confirm-col.kept { border-color: rgba(34, 197, 94, 0.42); }
    .confirm-col.lost { border-color: rgba(239, 68, 68, 0.42); }
    .confirm-col-head { font-size: 13px; font-weight: 700; margin-bottom: 6px; }
    .confirm-col.kept .confirm-col-head { color: #86efac; }
    .confirm-col.lost .confirm-col-head { color: #fca5a5; }
    .confirm-list {
      margin: 0; padding-left: 16px; max-height: 140px; overflow-y: auto;
      font-size: 12px; color: var(--muted); word-break: break-all;
    }
    .confirm-actions {
      margin-top: 16px;
      display: flex;
      justify-content: flex-end;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }
    .undo-bar {
      max-width: 1020px;
      margin: 22px auto 0;
      padding: 12px 18px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
    }
    .undo-bar.applied { border-color: rgba(34, 197, 94, 0.55); background: rgba(34, 197, 94, 0.08); }
    .undo-bar.restored { border-color: rgba(59, 130, 246, 0.55); background: rgba(59, 130, 246, 0.08); }
    .undo-note { font-size: 12.5px; color: var(--muted); word-break: break-all; }
    .empty {
      text-align: center; color: var(--muted); padding: 48px 20px;
      background: var(--surface); border: 1px dashed var(--border); border-radius: 14px;
    }
    .hidden { display: none !important; }
    dialog {
      max-width: 92vw; max-height: 92vh; padding: 0;
      background: var(--surface); color: var(--text);
      border: 1px solid var(--border); border-radius: 12px; overflow: hidden;
    }
    dialog::backdrop { background: rgba(0, 0, 0, 0.8); }
    .modal-head { display: flex; justify-content: space-between; align-items: center; padding: 10px 14px; border-bottom: 1px solid var(--border); gap: 16px; }
    .modal-img-wrap { max-height: calc(92vh - 54px); overflow: auto; background: #000; display: flex; justify-content: center; }
    .modal-img-wrap img { max-width: 90vw; max-height: calc(92vh - 58px); object-fit: contain; }
  </style>
</head>
<body>
  <header>
    <div>
      <div class="brand">Nebula File Cleaner AI</div>
      <div class="sub-brand">100% local &amp; offline · No clutter left inside your folders</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <button id="toggleBoxesBtn" class="btn-small hidden">Face Boxes: ON</button>
      <button id="homeBtn" class="btn-small hidden">&larr; All Tools</button>
    </div>
  </header>

  <main class="wrap">
    <!-- 1. Home Tool Grid -->
    <section id="homeView">
      <div class="hero">
        <h1>Choose a Cleaning Tool</h1>
        <p>Everything runs privately on your computer with optional full-folder backup inside <code>backup\</code> and one-click Undo.</p>
      </div>

      <div class="tool-grid">
        <button type="button" class="tool-card" data-open-tool="photos">
          <div class="tool-icon">&#128247;</div>
          <span class="tool-tag">DINOv2 + Face AI</span>
          <h2>AI Photo Cleaner</h2>
          <p>Finds visually similar (non-duplicate) photos like closed eyes or blurry retakes across all subfolders and keeps the best shot.</p>
          <span class="tool-cta">Open tool &rarr;</span>
        </button>

        <button type="button" class="tool-card" data-open-tool="videos">
          <div class="tool-icon videos">&#127916;</div>
          <span class="tool-tag">Size &amp; Duration</span>
          <h2>Large Videos Remover</h2>
          <p>Scans every subfolder for oversized videos (MP4, MOV, MKV, AVI, etc.), sorts largest first, and lets you pick which to remove.</p>
          <span class="tool-cta">Open tool &rarr;</span>
        </button>

        <button type="button" class="tool-card" data-open-tool="old">
          <div class="tool-icon old">&#128193;</div>
          <span class="tool-tag">IDs &middot; Docs &middot; Screenshots</span>
          <h2>Old Files Remover</h2>
          <p>Finds aging screenshots, documents, and ID/sensitive scans past your chosen age so you can review and clear what you no longer need.</p>
          <span class="tool-cta">Open tool &rarr;</span>
        </button>
      </div>

      <div id="undoBar" class="undo-bar hidden">
        <div class="undo-note" id="undoNote">&mdash;</div>
        <button id="undoBtn" class="btn-small">Undo Action</button>
      </div>
      <div id="homeError" class="error-box" style="max-width:1020px;margin:14px auto 0;"></div>
    </section>

    <!-- 2. AI Photo Cleaner Start -->
    <section id="photoStartView" class="panel hidden">
      <h1>AI Photo Cleaner</h1>
      <p class="lead">Finds similar (non-duplicate) photos like closed eyes or blurry retakes across nested subfolders (.jpg, .jpeg, .png, .heic).</p>
      <label class="field" for="folderInput">Target folder path</label>
      <div class="path-row">
        <input type="text" id="folderInput" placeholder="Example: C:\Users\you\Pictures\Trip" autocomplete="off" />
        <button id="browseBtn" type="button">Browse&hellip;</button>
      </div>
      <div class="grid-2">
        <div>
          <label class="field" for="presetSelect">Similarity sensitivity</label>
          <select id="presetSelect">
            <option value="strict">Strict &mdash; very close burst shots (30 s)</option>
            <option value="balanced" selected>Balanced &mdash; recommended (60 s)</option>
            <option value="loose">Loose &mdash; broader retakes (5 min)</option>
          </select>
        </div>
        <div>
          <label class="field" for="backupDirInput">Backup folder (optional)</label>
          <input type="text" id="backupDirInput" placeholder="Default: <target>\backup (all subfolders)" autocomplete="off" />
        </div>
      </div>
      <div id="existingBackupNotice" class="notice-box"></div>
      <div class="checks">
        <label class="check-row">
          <input type="checkbox" id="backupChk" checked />
          <span>
            <strong>Back up the entire target folder before removing any photos</strong>
            <span class="check-hint">Saves a verified <code>backup</code> folder inside the target (all subfolders included) and never overwrites an existing <code>backup</code> folder.</span>
          </span>
        </label>
        <label class="check-row">
          <input type="checkbox" id="noTimeChk" />
          <span>
            Ignore photo timestamps
            <span class="check-hint">Compare visually similar photos across the whole folder even if taken far apart.</span>
          </span>
        </label>
        <label class="check-row">
          <input type="checkbox" id="autoApplyChk" />
          <span>
            Automatically proceed right after scanning
            <span class="check-hint">Follows the backup checkbox above. Unchecked lets you review Kept/Lost first.</span>
          </span>
        </label>
      </div>
      <div class="btn-row">
        <button id="startBtn" class="btn-primary">Start Scan</button>
      </div>
      <div id="startError" class="error-box"></div>
    </section>

    <!-- 3. Large Videos Remover Start -->
    <section id="videosStartView" class="panel hidden">
      <h1>Large Videos Remover</h1>
      <p class="lead">Finds video files above your chosen size across all subfolders and sorts them largest first.</p>
      <label class="field" for="videoFolderInput">Target folder path</label>
      <div class="path-row">
        <input type="text" id="videoFolderInput" placeholder="Example: C:\Users\you\Videos" autocomplete="off" />
        <button id="videoBrowseBtn" type="button">Browse&hellip;</button>
      </div>
      <div class="grid-2">
        <div>
          <label class="field" for="videoMinMbInput">Minimum video size (MB)</label>
          <input type="number" id="videoMinMbInput" min="1" step="1" value="50" />
        </div>
        <div>
          <label class="field" for="videoBackupDirInput">Backup folder (optional)</label>
          <input type="text" id="videoBackupDirInput" placeholder="Default: <target>\backup (all subfolders)" autocomplete="off" />
        </div>
      </div>
      <div id="videoExistingBackupNotice" class="notice-box"></div>
      <div class="checks">
        <label class="check-row">
          <input type="checkbox" id="videoBackupChk" checked />
          <span>
            <strong>Back up the entire target folder before removing selected videos</strong>
            <span class="check-hint">Note: backing up very large video folders uses extra disk space equal to the folder size.</span>
          </span>
        </label>
      </div>
      <div class="btn-row">
        <button id="videoStartBtn" class="btn-primary">Scan Large Videos</button>
      </div>
      <div id="videoStartError" class="error-box"></div>
    </section>

    <!-- 4. Old Files Remover Start -->
    <section id="oldStartView" class="panel hidden">
      <h1>Old Files Remover</h1>
      <p class="lead">Finds old screenshots, documents, and ID/sensitive scans past your chosen age so you can review and remove safely.</p>
      <label class="field" for="oldFolderInput">Target folder path</label>
      <div class="path-row">
        <input type="text" id="oldFolderInput" placeholder="Example: C:\Users\you\Downloads" autocomplete="off" />
        <button id="oldBrowseBtn" type="button">Browse&hellip;</button>
      </div>
      <div class="grid-2">
        <div>
          <label class="field" for="oldDaysInput">Minimum age (days since modified)</label>
          <input type="number" id="oldDaysInput" min="0" step="1" value="180" />
        </div>
        <div>
          <label class="field" for="oldBackupDirInput">Backup folder (optional)</label>
          <input type="text" id="oldBackupDirInput" placeholder="Default: <target>\backup (all subfolders)" autocomplete="off" />
        </div>
      </div>
      <div style="margin-top:16px;">
        <label class="field">Include categories</label>
        <div class="cat-row">
          <label class="check-row"><input type="checkbox" id="catScreenshots" checked /> Screenshots</label>
          <label class="check-row"><input type="checkbox" id="catDocuments" checked /> Documents</label>
          <label class="check-row"><input type="checkbox" id="catIds" checked /> IDs &amp; Sensitive Scans</label>
        </div>
      </div>
      <div id="oldExistingBackupNotice" class="notice-box"></div>
      <div class="checks">
        <label class="check-row">
          <input type="checkbox" id="oldBackupChk" checked />
          <span>
            <strong>Back up the entire target folder before removing selected files</strong>
            <span class="check-hint">IDs &amp; sensitive scans are always clearly flagged and start unchecked for safety.</span>
          </span>
        </label>
      </div>
      <div class="btn-row">
        <button id="oldStartBtn" class="btn-primary">Scan Old Files</button>
      </div>
      <div id="oldStartError" class="error-box"></div>
    </section>

    <!-- 5. Progress View -->
    <section id="progressView" class="panel hidden">
      <h1 id="progTitle">Processing folder&hellip;</h1>
      <p class="lead" id="progDetail">Preparing&hellip;</p>
      <div class="progress-bar-bg"><div id="progFill" class="progress-bar-fill"></div></div>
      <div style="font-size:12.5px;color:var(--muted);" id="progCount">0 / 0</div>
    </section>

    <!-- 6. AI Photo Cleaner Review View -->
    <section id="resultsView" class="hidden">
      <div id="statusBanner" class="banner">
        <div>
          <div class="banner-title" id="bannerTitle">&mdash;</div>
          <div class="banner-sub" id="bannerSub">&mdash;</div>
        </div>
        <div id="reviewActions" style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
          <button id="quickBackupRemoveBtn" class="btn-small hidden">Back Up All Photos &amp; Remove Unwanted</button>
          <button id="allowChangesBtn" class="btn-primary hidden">Allow Changes &amp; Proceed</button>
          <button id="cancelEditBtn" class="btn-small hidden">Cancel Changes</button>
          <button id="confirmChangesBtn" class="btn-primary hidden">Confirm Changes &amp; Proceed</button>
        </div>
      </div>
      <div id="resultsError" class="error-box" style="margin-bottom:16px;"></div>
      <div id="clustersContainer"></div>

      <!-- Confirmation summary & Remove Selection button BELOW the review -->
      <div id="photoConfirmBox" class="confirm-box hidden">
        <h3>Confirmation Summary &mdash; Kept vs Being Lost</h3>
        <div class="confirm-cols">
          <div class="confirm-col kept">
            <div class="confirm-col-head" id="photoKeptHead">Being Kept (0)</div>
            <ul class="confirm-list" id="photoKeptList"></ul>
          </div>
          <div class="confirm-col lost">
            <div class="confirm-col-head" id="photoLostHead">Being Lost / Removed (0)</div>
            <ul class="confirm-list" id="photoLostList"></ul>
          </div>
        </div>
        <div class="confirm-actions">
          <button id="photoBottomRemoveBtn" class="btn-danger">Remove Selection</button>
        </div>
      </div>
    </section>

    <!-- 7. Large Videos / Old Files Review View -->
    <section id="fileReviewView" class="hidden">
      <div class="banner">
        <div>
          <div class="banner-title" id="fileBannerTitle">&mdash;</div>
          <div class="banner-sub" id="fileBannerSub">&mdash;</div>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <button id="selScreenshotsBtn" class="btn-small hidden">Select Screenshots</button>
          <button id="selDocsBtn" class="btn-small hidden">Select Docs</button>
          <button id="selAllBtn" class="btn-small">Select All</button>
          <button id="selClearBtn" class="btn-small">Clear</button>
        </div>
      </div>
      <div id="fileReviewError" class="error-box" style="margin-bottom:14px;"></div>
      <div id="fileListContainer" class="file-list"></div>

      <!-- Confirmation summary & Remove Selection button BELOW the review -->
      <div id="fileConfirmBox" class="confirm-box hidden">
        <h3>Confirmation Summary &mdash; Kept vs Being Lost</h3>
        <div class="confirm-cols">
          <div class="confirm-col kept">
            <div class="confirm-col-head" id="fileKeptHead">Being Kept (0)</div>
            <ul class="confirm-list" id="fileKeptList"></ul>
          </div>
          <div class="confirm-col lost">
            <div class="confirm-col-head" id="fileLostHead">Being Lost / Removed (0)</div>
            <ul class="confirm-list" id="fileLostList"></ul>
          </div>
        </div>
        <div class="confirm-actions">
          <button id="fileBottomRemoveBtn" class="btn-danger">Remove Selection</button>
        </div>
      </div>
    </section>
  </main>

  <dialog id="previewDialog">
    <div class="modal-head">
      <div id="modalTitle" style="font-size:13px;font-weight:600;word-break:break-all;"></div>
      <button id="closeModalBtn" class="btn-small">Close (Esc)</button>
    </div>
    <div class="modal-img-wrap"><img id="modalImg" alt="Preview" /></div>
  </dialog>

  <script>
    const CSRF_TOKEN = __CSRF_TOKEN__;
    let state = null;
    let showBoxes = true;
    let editMode = false;
    let selectedIndices = new Set();
    let lastResetVersion = -1;
    let lastSelectionVersion = -1;
    let pollTimer = null;

    const esc = (s) => String(s ?? "")
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");

    const fmtBytes = (b) => {
      if (b < 1024) return b + " B";
      if (b < 1024 * 1024) return (b / 1024).toFixed(1) + " KB";
      if (b < 1024 * 1024 * 1024) return (b / (1024 * 1024)).toFixed(2) + " MB";
      return (b / (1024 * 1024 * 1024)).toFixed(2) + " GB";
    };

    const fmtDuration = (sec) => {
      if (sec == null || !isFinite(sec)) return "unknown length";
      const s = Math.round(sec);
      const h = Math.floor(s / 3600);
      const m = Math.floor((s % 3600) / 60);
      const r = s % 60;
      return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}` : `${m}:${String(r).padStart(2, "0")}`;
    };

    const fmtDate = (ts) => {
      if (!ts) return "";
      const d = new Date(ts * 1000);
      return d.toISOString().slice(0, 10);
    };

    const showErr = (id, msg) => {
      const el = document.getElementById(id);
      if (msg) { el.textContent = msg; el.classList.add("show"); }
      else { el.textContent = ""; el.classList.remove("show"); }
    };

    const apiPost = async (url, body) => {
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-CSRF-Token": CSRF_TOKEN },
        body: JSON.stringify(body || {}),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Request failed");
      return data;
    };

    const showView = (name) => {
      ["homeView", "photoStartView", "videosStartView", "oldStartView", "progressView", "resultsView", "fileReviewView"]
        .forEach((id) => document.getElementById(id).classList.toggle("hidden", id !== name));
      document.getElementById("toggleBoxesBtn").classList.toggle("hidden", name !== "resultsView");
      document.getElementById("homeBtn").classList.toggle("hidden", name === "homeView" || name === "progressView");
      if (name !== "homeView") document.getElementById("undoBar").classList.add("hidden");
    };

    const populateConfirmList = (listEl, items, maxShow = 60) => {
      if (!items.length) { listEl.innerHTML = "<li><em>None</em></li>"; return; }
      const shown = items.slice(0, maxShow).map((t) => `<li>${esc(t)}</li>`).join("");
      const extra = items.length > maxShow ? `<li><em>&hellip;and ${items.length - maxShow} more</em></li>` : "";
      listEl.innerHTML = shown + extra;
    };

    const renderUndoBar = () => {
      const undoBar = document.getElementById("undoBar");
      const undoBtn = document.getElementById("undoBtn");
      if (!state) { undoBar.classList.add("hidden"); return; }
      if (state.phase === "applied" && state.manifest_path) {
        undoBar.className = "undo-bar applied";
        undoBtn.classList.remove("hidden");
        undoBtn.disabled = false;
        const folderName = state.last_root_dir || (state.plan ? state.plan.root_dir : "target folder");
        document.getElementById("undoNote").textContent =
          `Done — removed ${state.applied_count} item(s) (${fmtBytes(state.applied_bytes)}) from ${folderName}.` +
          (state.backup_dir ? ` Backup saved at ${state.backup_dir}.` : "");
      } else if (state.phase === "restored") {
        undoBar.className = "undo-bar restored";
        undoBtn.classList.add("hidden");
        document.getElementById("undoNote").textContent =
          `Undone — restored ${state.restored_count} item(s) back to their original folder.` +
          (state.backup_dir ? ` Backup remains at ${state.backup_dir}.` : "");
      } else {
        undoBar.classList.add("hidden");
      }
    };

    const buildFaceOverlays = (item) => {
      if (!showBoxes) return "";
      const faces = (item.score_breakdown && item.score_breakdown.metrics && item.score_breakdown.metrics.faces) || [];
      return faces.map((f) => {
        const [x1, y1, x2, y2] = f.bbox;
        const cls = !f.is_prominent ? "bg" : (f.is_blinking ? "blink" : (f.blink_uncertain ? "uncertain" : ""));
        const label = !f.is_prominent ? "bg" : (f.is_blinking ? `BLINK L:${f.blink_left.toFixed(2)} R:${f.blink_right.toFixed(2)}` : (f.blink_uncertain ? "angle/dark?" : "open"));
        const style = `left:${(x1 * 100).toFixed(2)}%;top:${(y1 * 100).toFixed(2)}%;width:${((x2 - x1) * 100).toFixed(2)}%;height:${((y2 - y1) * 100).toFixed(2)}%;`;
        return `<div class="face-box ${cls}" style="${style}"><span class="face-tag">${esc(label)}</span></div>`;
      }).join("");
    };

    const renderPhotoResults = () => {
      const plan = state.plan;
      const canToggle = editMode;
      const keptItems = [];
      const lostItems = [];
      let delBytes = 0;
      let keepBytes = 0;
      for (const c of plan.clusters) {
        for (const it of c.items) {
          if (it.decision === "delete") { lostItems.push(it.rel_path); delBytes += it.size_bytes; }
          else { keptItems.push(it.rel_path); keepBytes += it.size_bytes; }
        }
      }
      const delCount = lostItems.length;
      const keepCount = keptItems.length;
      const devLabel = plan.device === "cuda" ? "GPU CUDA FP16" : (plan.device === "directml" ? "GPU DirectML" : plan.device);
      const hwText = `AI: DINOv2 (${devLabel}) + ${plan.face_backend} (${state.cpu_threads || 1} CPU threads)`;

      document.getElementById("bannerTitle").textContent = editMode
        ? `Editing selection — ${keepCount} Kept · ${delCount} to Remove (${fmtBytes(delBytes)})`
        : `${plan.clusters.length} similar group(s) found — ${keepCount} Kept · ${delCount} to Remove (${fmtBytes(delBytes)})`;
      document.getElementById("bannerSub").textContent =
        `${plan.root_dir} · ${plan.total_scanned} scanned · ${hwText}` +
        (state.existing_backup_dir ? ` · Existing backup found (skipped): ${state.existing_backup_dir}` : "");

      const showBtns = plan.clusters.length > 0;
      const quickBtn = document.getElementById("quickBackupRemoveBtn");
      const allowBtn = document.getElementById("allowChangesBtn");
      const cancelBtn = document.getElementById("cancelEditBtn");
      const confirmBtn = document.getElementById("confirmChangesBtn");
      quickBtn.classList.toggle("hidden", !showBtns || editMode);
      allowBtn.classList.toggle("hidden", !showBtns || editMode);
      cancelBtn.classList.toggle("hidden", !showBtns || !editMode);
      confirmBtn.classList.toggle("hidden", !showBtns || !editMode);
      quickBtn.disabled = delCount === 0;
      quickBtn.textContent = state.backup_enabled ? "Back Up All Photos & Remove Unwanted" : `Remove Unwanted (${delCount})`;
      confirmBtn.disabled = delCount === 0;
      confirmBtn.textContent = state.backup_enabled ? `Confirm Changes & Proceed (${delCount})` : `Confirm & Remove (${delCount})`;

      const container = document.getElementById("clustersContainer");
      if (!plan.clusters.length) {
        container.innerHTML = `<div class="empty"><h2>No similar photo groups found</h2><p>All ${plan.total_scanned} photos in this folder were left untouched.</p></div>`;
        document.getElementById("photoConfirmBox").classList.add("hidden");
        return;
      }

      container.innerHTML = plan.clusters.map((cluster, ci) => {
        const cards = cluster.items.map((item, ii) => {
          const isKeep = item.decision === "keep";
          const chips = (item.reasons || []).map((r) => {
            const bad = /closed|blur|soft|overexposed|crushed|squint|vanish|not clearly/i.test(r);
            const good = /best|open|sharpest/i.test(r);
            return `<span class="chip ${bad ? "bad" : (good ? "good" : "")}">${esc(r)}</span>`;
          }).join("");
          const toggleHtml = canToggle
            ? `<button class="btn-small toggle-btn ${item.decision}" data-ci="${ci}" data-ii="${ii}">${isKeep ? "Mark Remove" : "Keep Instead"}</button>`
            : "";
          return `
            <article class="card ${item.decision}">
              <div class="thumb-wrap" data-zoom-ci="${ci}" data-zoom-ii="${ii}">
                <img loading="lazy" src="/api/thumb?c=${ci}&i=${ii}&s=640&v=${state.version}" alt="${esc(item.rel_path)}" />
                ${buildFaceOverlays(item)}
                <div class="badge-row">
                  <span class="badge ${item.decision}">${isKeep ? "Kept" : "Remove"}</span>
                  <span class="badge rank">#${item.rank} · ${item.score.toFixed(2)}</span>
                </div>
              </div>
              <div class="card-body">
                <div>
                  <div class="filename">${esc(item.rel_path)}</div>
                  <div class="dims">${item.width}&times;${item.height} &middot; ${fmtBytes(item.size_bytes)}</div>
                </div>
                <div class="reasons">${chips}</div>
                ${toggleHtml}
              </div>
            </article>
          `;
        }).join("");
        return `
          <section class="cluster">
            <div class="cluster-head">
              <div>
                <div class="cluster-title">${esc(cluster.cluster_id)} &middot; ${cluster.items.length} similar photos</div>
                <div class="cluster-sub">Similarity avg ${cluster.avg_pair_sim.toFixed(3)} (min ${cluster.min_pair_sim.toFixed(3)})</div>
              </div>
              ${canToggle ? `<button class="btn-small" data-keep-all="${ci}">Keep All in Group</button>` : ""}
            </div>
            <div class="lane-grid">${cards}</div>
          </section>
        `;
      }).join("");

      container.querySelectorAll("[data-ci]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const ci = Number(btn.dataset.ci), ii = Number(btn.dataset.ii);
          const item = state.plan.clusters[ci].items[ii];
          item.decision = item.decision === "keep" ? "delete" : "keep";
          try { state = await apiPost("/api/update", { decisions: collectDecisions() }); renderPhotoResults(); }
          catch (err) { showErr("resultsError", err.message); }
        });
      });

      container.querySelectorAll("[data-keep-all]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const ci = Number(btn.dataset.keepAll);
          state.plan.clusters[ci].items.forEach((it) => { it.decision = "keep"; });
          try { state = await apiPost("/api/update", { decisions: collectDecisions() }); renderPhotoResults(); }
          catch (err) { showErr("resultsError", err.message); }
        });
      });

      container.querySelectorAll("[data-zoom-ci]").forEach((wrap) => {
        wrap.addEventListener("click", () => {
          const ci = Number(wrap.dataset.zoomCi), ii = Number(wrap.dataset.zoomIi);
          const item = state.plan.clusters[ci].items[ii];
          document.getElementById("modalTitle").textContent = item.rel_path;
          document.getElementById("modalImg").src = `/api/thumb?c=${ci}&i=${ii}&s=1600&v=${state.version}`;
          document.getElementById("previewDialog").showModal();
        });
      });

      // Bottom Confirmation Summary (always visible below review cards)
      const cBox = document.getElementById("photoConfirmBox");
      cBox.classList.remove("hidden");
      document.getElementById("photoKeptHead").textContent = `Being Kept (${keepCount} photos · ${fmtBytes(keepBytes)})`;
      document.getElementById("photoLostHead").textContent = `Being Lost / Removed (${delCount} photos · ${fmtBytes(delBytes)})`;
      populateConfirmList(document.getElementById("photoKeptList"), keptItems);
      populateConfirmList(document.getElementById("photoLostList"), lostItems);
      const bottomBtn = document.getElementById("photoBottomRemoveBtn");
      bottomBtn.disabled = delCount === 0;
      bottomBtn.textContent = state.backup_enabled ? `Back Up & Remove Selection (${delCount})` : `Remove Selection (${delCount})`;
    };

    const renderFileReview = () => {
      const items = state.tool_items || [];
      const isOld = state.active_tool === "old";
      if (state.version !== lastSelectionVersion) {
        selectedIndices = new Set();
        lastSelectionVersion = state.version;
      }

      document.getElementById("selScreenshotsBtn").classList.toggle("hidden", !isOld);
      document.getElementById("selDocsBtn").classList.toggle("hidden", !isOld);

      const keptNames = [], lostNames = [];
      let keepBytes = 0, lostBytes = 0;
      items.forEach((it, idx) => {
        if (selectedIndices.has(idx)) { lostNames.push(it.rel_path); lostBytes += it.size_bytes; }
        else { keptNames.push(it.rel_path); keepBytes += it.size_bytes; }
      });

      document.getElementById("fileBannerTitle").textContent = isOld
        ? `Old Files Found: ${items.length} (${selectedIndices.size} selected to remove)`
        : `Large Videos Found: ${items.length} (${selectedIndices.size} selected to remove)`;
      document.getElementById("fileBannerSub").textContent =
        `${state.last_root_dir} · ${state.tool_total_scanned} scanned` +
        (state.existing_backup_dir ? ` · Existing backup found (skipped): ${state.existing_backup_dir}` : "");

      const container = document.getElementById("fileListContainer");
      if (!items.length) {
        container.innerHTML = `<div class="empty"><h2>No matching files found</h2><p>Try lowering the minimum ${isOld ? "age (days)" : "size (MB)"} filter.</p></div>`;
        document.getElementById("fileConfirmBox").classList.add("hidden");
        return;
      }

      container.innerHTML = items.map((it, idx) => {
        const sel = selectedIndices.has(idx);
        let thumbHtml = `<div class="file-thumb">VIDEO</div>`;
        let details = `${fmtBytes(it.size_bytes)} &middot; ${fmtDuration(it.duration_seconds)}` +
          (it.width && it.height ? ` &middot; ${it.width}&times;${it.height}` : "") +
          ` &middot; ${it.age_days}d old (${fmtDate(it.mtime)})`;
        let badges = `<span class="chip">Video</span>`;
        if (isOld) {
          if (it.is_image) {
            thumbHtml = `<div class="file-thumb"><img loading="lazy" data-item-zoom="${idx}" src="/api/item-thumb?i=${idx}&s=240&v=${state.version}" alt="" /></div>`;
          } else {
            thumbHtml = `<div class="file-thumb">${esc((it.ext || "").replace(".", "").toUpperCase() || "DOC")}</div>`;
          }
          const catChip = it.category === "id"
            ? `<span class="chip warn">ID / Sensitive</span>`
            : (it.category === "screenshot" ? `<span class="chip">Screenshot</span>` : `<span class="chip">Document</span>`);
          badges = `${catChip} <span class="chip">${esc(it.reason)}</span>`;
          details = `${fmtBytes(it.size_bytes)} &middot; ${it.age_days}d old (${fmtDate(it.mtime)})`;
        }
        return `
          <div class="file-row ${sel ? "selected" : "kept"}" data-row-idx="${idx}">
            <input type="checkbox" data-chk-idx="${idx}" ${sel ? "checked" : ""} />
            ${thumbHtml}
            <div class="file-meta">
              <div class="file-name">${esc(it.rel_path)}</div>
              <div class="file-sub">${badges}<span>${details}</span></div>
            </div>
            <span class="state-pill ${sel ? "delete" : "keep"}">${sel ? "Remove" : "Keep"}</span>
          </div>
        `;
      }).join("");

      container.querySelectorAll("[data-row-idx]").forEach((row) => {
        row.addEventListener("click", (e) => {
          if (e.target.dataset && e.target.dataset.itemZoom !== undefined) return;
          const idx = Number(row.dataset.rowIdx);
          if (e.target.tagName !== "INPUT") {
            if (selectedIndices.has(idx)) selectedIndices.delete(idx);
            else selectedIndices.add(idx);
          } else {
            if (e.target.checked) selectedIndices.add(idx);
            else selectedIndices.delete(idx);
          }
          renderFileReview();
        });
      });

      container.querySelectorAll("[data-item-zoom]").forEach((img) => {
        img.addEventListener("click", (e) => {
          e.stopPropagation();
          const idx = Number(img.dataset.itemZoom);
          document.getElementById("modalTitle").textContent = items[idx].rel_path;
          document.getElementById("modalImg").src = `/api/item-thumb?i=${idx}&s=1600&v=${state.version}`;
          document.getElementById("previewDialog").showModal();
        });
      });

      // Bottom Confirmation Summary
      document.getElementById("fileConfirmBox").classList.remove("hidden");
      document.getElementById("fileKeptHead").textContent = `Being Kept (${keptNames.length} files · ${fmtBytes(keepBytes)})`;
      document.getElementById("fileLostHead").textContent = `Being Lost / Removed (${lostNames.length} files · ${fmtBytes(lostBytes)})`;
      populateConfirmList(document.getElementById("fileKeptList"), keptNames);
      populateConfirmList(document.getElementById("fileLostList"), lostNames);
      const bottomBtn = document.getElementById("fileBottomRemoveBtn");
      bottomBtn.disabled = lostNames.length === 0;
      bottomBtn.textContent = state.backup_enabled
        ? `Back Up & Remove Selection (${lostNames.length})`
        : `Remove Selection (${lostNames.length})`;
    };

    const collectDecisions = () => state.plan.clusters.map((c) => ({
      cluster_id: c.cluster_id,
      items: c.items.map((it) => ({ path: it.path, decision: it.decision })),
    }));

    const clearAllInputs = () => {
      ["folderInput", "backupDirInput", "videoFolderInput", "videoBackupDirInput", "oldFolderInput", "oldBackupDirInput"]
        .forEach((id) => { document.getElementById(id).value = ""; });
      ["existingBackupNotice", "videoExistingBackupNotice", "oldExistingBackupNotice"]
        .forEach((id) => { const el = document.getElementById(id); el.classList.remove("show"); el.textContent = ""; });
    };

    const checkExistingBackup = async (folder, noticeId) => {
      const box = document.getElementById(noticeId);
      const trimmed = (folder || "").trim();
      if (!trimmed) { box.classList.remove("show"); box.textContent = ""; return; }
      try {
        const data = await apiPost("/api/check-folder", { folder: trimmed });
        if (data.existing_backup_dir) {
          box.textContent = `Heads up: an existing backup folder was found at "${data.existing_backup_dir}". It will be skipped during scanning and never overwritten (a new backup_<timestamp> folder will be created if backup is enabled).`;
          box.classList.add("show");
        } else { box.classList.remove("show"); box.textContent = ""; }
      } catch (_) { box.classList.remove("show"); box.textContent = ""; }
    };

    const pollStatus = async () => {
      try {
        const resp = await fetch("/api/status", { cache: "no-store" });
        const data = await resp.json();
        state = data;
        if (data.phase === "running" || data.phase === "backing_up" || data.phase === "removing") {
          showView("progressView");
          const titles = {
            backing_up: "Backing up entire target folder…",
            removing: "Removing selected items…",
            running: data.active_tool === "videos" ? "Scanning large videos…"
              : (data.active_tool === "old" ? "Scanning old files…" : "Analyzing photos locally…"),
          };
          document.getElementById("progTitle").textContent = titles[data.phase];
          document.getElementById("progDetail").textContent = data.progress_message || "Working…";
          const pct = data.progress_total > 0 ? Math.round((data.progress_done / data.progress_total) * 100) : 0;
          document.getElementById("progFill").style.width = `${pct}%`;
          document.getElementById("progCount").textContent = data.progress_total > 0 ? `${data.progress_done} / ${data.progress_total} (${pct}%)` : "Working…";
          pollTimer = setTimeout(pollStatus, 350);
          return;
        }
        if (data.phase === "error") {
          const tool = data.active_tool || "photos";
          if (tool === "videos") { showView("videosStartView"); showErr("videoStartError", data.error_message || "Scan failed."); }
          else if (tool === "old") { showView("oldStartView"); showErr("oldStartError", data.error_message || "Scan failed."); }
          else { showView("photoStartView"); showErr("startError", data.error_message || "Scan failed."); }
          return;
        }
        if (data.phase === "review") {
          if (data.active_tool === "videos" || data.active_tool === "old") {
            showView("fileReviewView");
            showErr("fileReviewError", data.error_message || "");
            renderFileReview();
          } else {
            showView("resultsView");
            showErr("resultsError", data.error_message || "");
            renderPhotoResults();
          }
          return;
        }
        if (data.phase === "applied" || data.phase === "restored") {
          editMode = false;
          if (data.version !== lastResetVersion) {
            clearAllInputs();
            selectedIndices = new Set();
            lastResetVersion = data.version;
          }
          showView("homeView");
          showErr("homeError", "");
          renderUndoBar();
          return;
        }
        showView("homeView");
        renderUndoBar();
      } catch (err) {
        showView("homeView");
        showErr("homeError", err.message);
      }
    };

    // Home grid navigation
    document.querySelectorAll("[data-open-tool]").forEach((card) => {
      card.addEventListener("click", () => {
        const tool = card.dataset.openTool;
        if (tool === "photos") showView("photoStartView");
        else if (tool === "videos") showView("videosStartView");
        else showView("oldStartView");
      });
    });

    document.getElementById("homeBtn").addEventListener("click", () => {
      clearTimeout(pollTimer);
      editMode = false;
      showView("homeView");
      renderUndoBar();
    });

    // Wire folder pickers + backup detection for all 3 tools
    [
      ["folderInput", "browseBtn", "existingBackupNotice"],
      ["videoFolderInput", "videoBrowseBtn", "videoExistingBackupNotice"],
      ["oldFolderInput", "oldBrowseBtn", "oldExistingBackupNotice"],
    ].forEach(([inputId, btnId, noticeId]) => {
      document.getElementById(inputId).addEventListener("blur", (e) => checkExistingBackup(e.target.value, noticeId));
      document.getElementById(btnId).addEventListener("click", async () => {
        try {
          const data = await apiPost("/api/pick-folder", {});
          if (data.path) {
            document.getElementById(inputId).value = data.path;
            checkExistingBackup(data.path, noticeId);
          }
        } catch (err) { showErr("homeError", err.message); }
      });
    });

    // Start AI Photo Cleaner
    document.getElementById("startBtn").addEventListener("click", async () => {
      showErr("startError", ""); showErr("resultsError", "");
      const folder = document.getElementById("folderInput").value.trim();
      if (!folder) { showErr("startError", "Please enter or browse to a folder path."); return; }
      try {
        editMode = false;
        await apiPost("/api/start", {
          folder,
          preset: document.getElementById("presetSelect").value,
          no_time_filter: document.getElementById("noTimeChk").checked,
          backup_enabled: document.getElementById("backupChk").checked,
          backup_dir: document.getElementById("backupDirInput").value.trim() || null,
          auto_apply: document.getElementById("autoApplyChk").checked,
        });
        clearTimeout(pollTimer); pollStatus();
      } catch (err) { showErr("startError", err.message); }
    });

    // Start Large Videos Remover
    document.getElementById("videoStartBtn").addEventListener("click", async () => {
      showErr("videoStartError", "");
      const folder = document.getElementById("videoFolderInput").value.trim();
      if (!folder) { showErr("videoStartError", "Please enter or browse to a folder path."); return; }
      try {
        await apiPost("/api/tool-scan", {
          tool: "videos",
          folder,
          min_size_mb: Number(document.getElementById("videoMinMbInput").value || 50),
          backup_enabled: document.getElementById("videoBackupChk").checked,
          backup_dir: document.getElementById("videoBackupDirInput").value.trim() || null,
        });
        clearTimeout(pollTimer); pollStatus();
      } catch (err) { showErr("videoStartError", err.message); }
    });

    // Start Old Files Remover
    document.getElementById("oldStartBtn").addEventListener("click", async () => {
      showErr("oldStartError", "");
      const folder = document.getElementById("oldFolderInput").value.trim();
      if (!folder) { showErr("oldStartError", "Please enter or browse to a folder path."); return; }
      const cats = [];
      if (document.getElementById("catScreenshots").checked) cats.push("screenshot");
      if (document.getElementById("catDocuments").checked) cats.push("document");
      if (document.getElementById("catIds").checked) cats.push("id");
      if (!cats.length) { showErr("oldStartError", "Select at least one category to scan."); return; }
      try {
        await apiPost("/api/tool-scan", {
          tool: "old",
          folder,
          min_age_days: Number(document.getElementById("oldDaysInput").value || 180),
          categories: cats,
          backup_enabled: document.getElementById("oldBackupChk").checked,
          backup_dir: document.getElementById("oldBackupDirInput").value.trim() || null,
        });
        clearTimeout(pollTimer); pollStatus();
      } catch (err) { showErr("oldStartError", err.message); }
    });

    // Photo review actions (top + bottom Remove Selection)
    const submitPhotoApply = async (forceBackupFlag) => {
      showErr("resultsError", "");
      const emptyClusters = state.plan.clusters.filter((c) => c.items.every((it) => it.decision === "delete"));
      if (emptyClusters.length > 0 && !confirm(`Warning: ${emptyClusters.length} group(s) have EVERY photo marked Remove. Continue anyway?`)) return;
      try {
        editMode = false;
        await apiPost("/api/apply", {
          decisions: collectDecisions(),
          allow_empty_cluster: emptyClusters.length > 0,
          force_backup: forceBackupFlag,
        });
        clearTimeout(pollTimer); pollStatus();
      } catch (err) { showErr("resultsError", err.message); }
    };

    document.getElementById("quickBackupRemoveBtn").addEventListener("click", () => submitPhotoApply(Boolean(state.backup_enabled)));
    document.getElementById("confirmChangesBtn").addEventListener("click", () => submitPhotoApply(Boolean(state.backup_enabled)));
    document.getElementById("photoBottomRemoveBtn").addEventListener("click", () => submitPhotoApply(Boolean(state.backup_enabled)));
    document.getElementById("allowChangesBtn").addEventListener("click", () => { editMode = true; renderPhotoResults(); });
    document.getElementById("cancelEditBtn").addEventListener("click", () => { editMode = false; renderPhotoResults(); });

    // File review quick selections + bottom Remove Selection
    document.getElementById("selAllBtn").addEventListener("click", () => {
      selectedIndices = new Set((state.tool_items || []).map((_, i) => i));
      renderFileReview();
    });
    document.getElementById("selClearBtn").addEventListener("click", () => {
      selectedIndices = new Set();
      renderFileReview();
    });
    document.getElementById("selScreenshotsBtn").addEventListener("click", () => {
      (state.tool_items || []).forEach((it, i) => { if (it.category === "screenshot") selectedIndices.add(i); });
      renderFileReview();
    });
    document.getElementById("selDocsBtn").addEventListener("click", () => {
      (state.tool_items || []).forEach((it, i) => { if (it.category === "document") selectedIndices.add(i); });
      renderFileReview();
    });
    document.getElementById("fileBottomRemoveBtn").addEventListener("click", async () => {
      showErr("fileReviewError", "");
      if (!selectedIndices.size) return;
      try {
        await apiPost("/api/tool-apply", { selected_indices: Array.from(selectedIndices) });
        clearTimeout(pollTimer); pollStatus();
      } catch (err) { showErr("fileReviewError", err.message); }
    });

    // Undo Action (works for all 3 tools)
    document.getElementById("undoBtn").addEventListener("click", async () => {
      showErr("homeError", "");
      if (!confirm("Restore all removed items back to their original folder?")) return;
      document.getElementById("undoBtn").disabled = true;
      try {
        state = await apiPost("/api/undo", {});
        lastResetVersion = state.version;
        showView("homeView");
        renderUndoBar();
      } catch (err) {
        showErr("homeError", err.message);
        document.getElementById("undoBtn").disabled = false;
      }
    });

    document.getElementById("toggleBoxesBtn").addEventListener("click", (e) => {
      showBoxes = !showBoxes;
      e.target.textContent = `Face Boxes: ${showBoxes ? "ON" : "OFF"}`;
      renderPhotoResults();
    });

    document.getElementById("closeModalBtn").addEventListener("click", () => document.getElementById("previewDialog").close());

    pollStatus();
  </script>
</body>
</html>
"""


@dataclass
class _SessionState:
    active_tool: str = "photos"  # photos | videos | old
    phase: str = "idle"  # idle | running | backing_up | removing | review | applied | restored | error
    progress_message: str = ""
    progress_done: int = 0
    progress_total: int = 0
    error_message: str | None = None
    plan: ActionPlan | None = None
    plan_path: Path | None = None
    tool_items: list[dict[str, Any]] = field(default_factory=list)
    tool_total_scanned: int = 0
    last_root_dir: str | None = None
    backup_enabled: bool = True
    backup_dir_override: Path | None = None
    existing_backup_dir: str | None = None
    backup_result: BackupResult | None = None
    quarantine_dir: Path | None = None
    manifest_path: Path | None = None
    moved_map: dict[str, str] = field(default_factory=dict)
    applied_count: int = 0
    applied_bytes: int = 0
    restored_count: int = 0
    cpu_threads: int = field(default_factory=lambda: os.cpu_count() or 1)
    version: int = 0

    def to_payload(self) -> dict[str, Any]:
        return {
            "active_tool": self.active_tool,
            "phase": self.phase,
            "progress_message": self.progress_message,
            "progress_done": self.progress_done,
            "progress_total": self.progress_total,
            "error_message": self.error_message,
            "plan": self.plan.to_dict() if self.plan else None,
            "tool_items": self.tool_items,
            "tool_total_scanned": self.tool_total_scanned,
            "last_root_dir": self.last_root_dir,
            "backup_enabled": self.backup_enabled,
            "existing_backup_dir": self.existing_backup_dir,
            "backup_dir": str(self.backup_result.backup_dir) if self.backup_result else None,
            "backup_files": self.backup_result.file_count if self.backup_result else 0,
            "backup_bytes": self.backup_result.total_bytes if self.backup_result else 0,
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "applied_count": self.applied_count,
            "applied_bytes": self.applied_bytes,
            "restored_count": self.restored_count,
            "cpu_threads": self.cpu_threads,
            "version": self.version,
        }


def _apply_decision_updates(plan: ActionPlan, decisions: list[dict[str, Any]]) -> None:
    by_cluster: dict[str, dict[str, str]] = {}
    for c in decisions:
        cid = str(c.get("cluster_id", ""))
        item_map: dict[str, str] = {}
        for it in c.get("items", []):
            dec = it.get("decision")
            if dec in ("keep", "delete"):
                item_map[str(it.get("path", ""))] = dec
        by_cluster[cid] = item_map
    for cluster in plan.clusters:
        updates = by_cluster.get(cluster.cluster_id, {})
        for item in cluster.items:
            if item.path in updates:
                item.decision = updates[item.path]  # type: ignore[assignment]


def _pick_folder_dialog() -> str | None:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    try:
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(title="Select target folder")
        return selected or None
    finally:
        root.destroy()


def create_app_server(
    *,
    port: int = 8765,
    model_dir: Path = DEFAULT_MODEL_DIR,
    embedding_model: str = DEFAULT_DINOV2_MODEL,
    embedder_backend: str = "auto",
    device: str = "auto",
    face_backend: str = "auto",
    folder_picker: Callable[[], str | None] | None = None,
) -> tuple[ThreadingHTTPServer, str]:
    """Create the localhost-only unified app server without starting the loop."""
    csrf_token = secrets.token_urlsafe(24)
    lock = threading.Lock()
    state = _SessionState()
    thumb_cache: dict[tuple[int, int, int, int], bytes] = {}
    item_thumb_cache: dict[tuple[int, int, int], bytes] = {}

    def _run_apply_photos_safe(allow_empty_cluster: bool, *, force_backup: bool = False) -> None:
        with lock:
            plan = state.plan
            if plan is None:
                return
            root = Path(plan.root_dir).resolve()
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            quarantine_dir = undo_dir_for(f"run_{stamp}")
            backup_enabled = True if force_backup else state.backup_enabled
            backup_override = state.backup_dir_override
            if backup_enabled and plan.total_delete_candidates > 0:
                state.phase = "backing_up"
                state.progress_message = "Copying and verifying full target folder backup…"
            else:
                state.phase = "removing"
                state.progress_message = "Moving unwanted photos to temporary undo storage…"
            state.progress_done = 0
            state.progress_total = 0

        try:
            result = apply_plan(
                plan,
                mode="quarantine",
                quarantine_dir=quarantine_dir,
                allow_empty_cluster=allow_empty_cluster,
                backup_before_apply=backup_enabled,
                backup_dir=backup_override,
            )
            with lock:
                state.error_message = None
                state.backup_result = result.backup_result
                state.quarantine_dir = quarantine_dir
                state.manifest_path = result.manifest_path
                state.moved_map = dict(result.moved_map)
                state.last_root_dir = plan.root_dir
                state.applied_count = result.processed_count
                state.applied_bytes = result.bytes_reclaimed
                state.phase = "applied"
                state.version += 1
        except Exception as exc:
            with lock:
                state.error_message = str(exc)
                state.phase = "review"
                state.version += 1

    def _run_photo_scan_worker(
        root: Path,
        preset: PresetName,
        no_time_filter: bool,
        backup_enabled: bool,
        backup_dir: Path | None,
        auto_apply: bool,
    ) -> None:
        try:
            if backup_enabled and backup_dir is not None and backup_dir.resolve() == root:
                raise ValueError(
                    "Backup folder cannot be the target folder itself. Leave blank for <target>\\backup."
                )

            existing_bk = find_existing_backup_dir(root)
            clear_stale_undo_dirs()

            cfg = ScanConfig(
                root_dir=root,
                preset=preset,
                no_time_filter=no_time_filter,
                model_dir=model_dir,
                embedding_model_name=embedding_model,
                device=device,  # type: ignore[arg-type]
                face_backend=face_backend,  # type: ignore[arg-type]
            )

            with lock:
                state.progress_message = "Discovering .jpg, .jpeg, .png, .heic images…"
            paths = discover_image_paths(root)
            if not paths:
                raise ValueError(f"No .jpg, .jpeg, .png, or .heic files found in {root}")

            def _meta_prog(done: int, total: int, name: str) -> None:
                with lock:
                    state.progress_message = f"Reading metadata ({state.cpu_threads} CPU threads): {name}"
                    state.progress_done = done
                    state.progress_total = total

            images = read_images_metadata_parallel(
                paths, root, max_workers=cfg.max_workers, progress=_meta_prog
            )

            def _emb_prog(done: int, total: int, label: str) -> None:
                with lock:
                    state.progress_message = f"Visual AI similarity (GPU + CPU prefetch): {label}"
                    state.progress_done = done
                    state.progress_total = total

            def _face_prog(done: int, total: int, label: str) -> None:
                with lock:
                    state.progress_message = f"Face & blink analysis (multi-core CPU): {label}"
                    state.progress_done = done
                    state.progress_total = total

            with ScanCache(cfg.resolved_cache_path()) as cache:
                embedder = DinoEmbedder(
                    model_name=cfg.embedding_model_name,
                    model_dir=cfg.model_dir,
                    backend=embedder_backend,
                    device=cfg.device,
                    batch_size=cfg.batch_size,
                    offline=cfg.offline,
                    num_workers=cfg.max_workers,
                )
                embeddings, thumbs = embedder.embed_images(images, cache=cache, progress=_emb_prog)

                with lock:
                    state.progress_message = "Grouping visually similar shots…"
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
                        backend=cfg.face_backend, model_dir=cfg.model_dir, weights=cfg.scoring
                    )
                    face_backend_name = analyzer.backend_name
                    try:
                        quality_by_idx = analyze_candidates(
                            images,
                            candidate_indices,
                            analyzer,
                            cache=cache,
                            progress=_face_prog,
                            analyzer_factory=lambda: create_face_analyzer(
                                backend=cfg.face_backend, model_dir=cfg.model_dir, weights=cfg.scoring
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
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            plan_path = session_dir_for(f"plan_{run_id}") / "plan.json"
            plan.save(plan_path)

            with lock:
                state.active_tool = "photos"
                state.plan = plan
                state.plan_path = plan_path
                state.tool_items = []
                state.last_root_dir = str(root)
                state.backup_enabled = backup_enabled
                state.backup_dir_override = backup_dir
                state.existing_backup_dir = str(existing_bk) if existing_bk else None
                state.moved_map = {}
                state.manifest_path = None
                state.backup_result = None
                state.applied_count = 0
                state.applied_bytes = 0
                state.restored_count = 0
                state.version += 1
                thumb_cache.clear()
                item_thumb_cache.clear()
                state.phase = "review"

            if auto_apply and plan.total_delete_candidates > 0:
                _run_apply_photos_safe(allow_empty_cluster=False)
        except Exception as exc:
            with lock:
                state.error_message = str(exc)
                state.phase = "error"

    def _run_extra_scan_worker(
        tool: str,
        root: Path,
        backup_enabled: bool,
        backup_dir: Path | None,
        min_size_mb: float,
        min_age_days: int,
        categories: tuple[OldFileCategory, ...],
    ) -> None:
        try:
            if backup_enabled and backup_dir is not None and backup_dir.resolve() == root:
                raise ValueError(
                    "Backup folder cannot be the target folder itself. Leave blank for <target>\\backup."
                )
            existing_bk = find_existing_backup_dir(root)
            clear_stale_undo_dirs()

            def _prog(done: int, total: int, label: str) -> None:
                with lock:
                    state.progress_message = label
                    state.progress_done = done
                    state.progress_total = total

            if tool == "videos":
                found_v, total_scanned = scan_large_videos(
                    root, min_size_mb=min_size_mb, progress=_prog
                )
                serialized = [it.to_dict() for it in found_v]
            else:
                found_o, total_scanned = scan_old_files(
                    root, min_age_days=min_age_days, include_categories=categories, progress=_prog
                )
                serialized = [it.to_dict() for it in found_o]

            with lock:
                state.active_tool = tool
                state.plan = None
                state.plan_path = None
                state.tool_items = serialized
                state.tool_total_scanned = total_scanned
                state.last_root_dir = str(root)
                state.backup_enabled = backup_enabled
                state.backup_dir_override = backup_dir
                state.existing_backup_dir = str(existing_bk) if existing_bk else None
                state.moved_map = {}
                state.manifest_path = None
                state.backup_result = None
                state.applied_count = 0
                state.applied_bytes = 0
                state.restored_count = 0
                state.version += 1
                item_thumb_cache.clear()
                state.phase = "review"
        except Exception as exc:
            with lock:
                state.error_message = str(exc)
                state.phase = "error"

    def _run_extra_apply_worker(selected_paths: list[str]) -> None:
        with lock:
            root = Path(state.last_root_dir or "").resolve()
            tool_tag = state.active_tool
            backup_enabled = state.backup_enabled
            backup_override = state.backup_dir_override
            if backup_enabled and selected_paths:
                state.phase = "backing_up"
                state.progress_message = "Copying and verifying full target folder backup…"
            else:
                state.phase = "removing"
                state.progress_message = "Moving selected files to temporary undo storage…"
            state.progress_done = 0
            state.progress_total = 0

        try:
            result = remove_selected_files(
                root,
                selected_paths,
                tool_tag=tool_tag,
                backup_before_apply=backup_enabled,
                backup_dir=backup_override,
            )
            with lock:
                state.error_message = None
                state.backup_result = result.backup_result
                state.manifest_path = result.manifest_path
                state.moved_map = dict(result.moved_map)
                state.applied_count = result.processed_count
                state.applied_bytes = result.bytes_reclaimed
                state.phase = "applied"
                state.version += 1
        except Exception as exc:
            with lock:
                state.error_message = str(exc)
                state.phase = "review"
                state.version += 1

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _drain_request_body(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if 0 < length <= 1_048_576:
                    self.rfile.read(length)
            except Exception:
                return

        def _check_origin_and_csrf(self) -> bool:
            origin = self.headers.get("Origin")
            expected = f"http://127.0.0.1:{self.server.server_port}"  # type: ignore[attr-defined]
            if origin and origin != expected:
                self._drain_request_body()
                self._send_json({"error": "Invalid origin"}, HTTPStatus.FORBIDDEN)
                return False
            token = self.headers.get("X-CSRF-Token", "")
            if not hmac.compare_digest(token, csrf_token):
                self._drain_request_body()
                self._send_json({"error": "Invalid CSRF token"}, HTTPStatus.FORBIDDEN)
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/":
                html = _APP_HTML.replace("__CSRF_TOKEN__", json.dumps(csrf_token)).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html)
                return

            if parsed.path == "/api/status":
                with lock:
                    payload = state.to_payload()
                self._send_json(payload)
                return

            if parsed.path == "/api/thumb":
                qs = parse_qs(parsed.query)
                try:
                    ci = int(qs["c"][0])
                    ii = int(qs["i"][0])
                    size = 1600 if int(qs.get("s", ["640"])[0]) >= 1200 else 640
                    with lock:
                        if state.plan is None:
                            raise IndexError("No active plan")
                        item = state.plan.clusters[ci].items[ii]
                        version = state.version
                        display_path = state.moved_map.get(str(Path(item.path).resolve()), item.path)
                except (KeyError, ValueError, IndexError):
                    self.send_error(HTTPStatus.BAD_REQUEST, "Invalid thumbnail reference")
                    return
                key = (ci, ii, size, version)
                with lock:
                    cached = thumb_cache.get(key)
                if cached is None:
                    try:
                        rgb = load_rgb_image(display_path, max_side=size)
                        buf = io.BytesIO()
                        rgb.save(buf, format="JPEG", quality=86 if size <= 640 else 92)
                        cached = buf.getvalue()
                        if size <= 640:
                            with lock:
                                thumb_cache[key] = cached
                    except Exception as exc:
                        self.send_error(HTTPStatus.NOT_FOUND, f"Could not load image: {exc}")
                        return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(cached)))
                self.send_header("Cache-Control", "private, max-age=120")
                self.end_headers()
                self.wfile.write(cached)
                return

            if parsed.path == "/api/item-thumb":
                qs = parse_qs(parsed.query)
                try:
                    idx = int(qs["i"][0])
                    size = 1600 if int(qs.get("s", ["240"])[0]) >= 1200 else 320
                    with lock:
                        item = state.tool_items[idx]
                        if not item.get("is_image"):
                            raise ValueError("Not an image item")
                        version = state.version
                        display_path = state.moved_map.get(str(Path(item["path"]).resolve()), item["path"])
                except (KeyError, ValueError, IndexError):
                    self.send_error(HTTPStatus.BAD_REQUEST, "Invalid item thumbnail reference")
                    return
                key = (idx, size, version)
                with lock:
                    cached = item_thumb_cache.get(key)
                if cached is None:
                    try:
                        rgb = load_rgb_image(display_path, max_side=size)
                        buf = io.BytesIO()
                        rgb.save(buf, format="JPEG", quality=84 if size <= 320 else 92)
                        cached = buf.getvalue()
                        if size <= 320:
                            with lock:
                                item_thumb_cache[key] = cached
                    except Exception as exc:
                        self.send_error(HTTPStatus.NOT_FOUND, f"Could not load preview: {exc}")
                        return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(cached)))
                self.send_header("Cache-Control", "private, max-age=120")
                self.end_headers()
                self.wfile.write(cached)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_origin_and_csrf():
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

            if self.path == "/api/check-folder":
                folder_raw = str(body.get("folder", "")).strip().strip('"')
                if not folder_raw:
                    self._send_json({"existing_backup_dir": None})
                    return
                candidate = Path(folder_raw).expanduser().resolve()
                if not candidate.is_dir():
                    self._send_json({"existing_backup_dir": None})
                    return
                existing = find_existing_backup_dir(candidate)
                self._send_json({"existing_backup_dir": str(existing) if existing else None})
                return

            if self.path == "/api/pick-folder":
                try:
                    chosen = folder_picker() if folder_picker is not None else _pick_folder_dialog()
                    self._send_json({"path": chosen})
                except Exception as exc:
                    self._send_json({"error": f"Folder dialog unavailable ({exc}). Paste the path directly."})
                return

            if self.path == "/api/start":
                folder_raw = str(body.get("folder", "")).strip().strip('"')
                if not folder_raw:
                    self._send_json({"error": "Folder path is required."}, HTTPStatus.BAD_REQUEST)
                    return
                root = Path(folder_raw).expanduser().resolve()
                if not root.is_dir():
                    self._send_json({"error": f"Folder not found: {root}"}, HTTPStatus.BAD_REQUEST)
                    return
                preset = str(body.get("preset", "balanced"))
                if preset not in PRESETS:
                    preset = "balanced"
                backup_enabled = bool(body.get("backup_enabled", True))
                backup_raw = body.get("backup_dir")
                backup_dir = Path(str(backup_raw).strip().strip('"')).expanduser() if backup_raw else None
                no_time_filter = bool(body.get("no_time_filter", False))
                auto_apply = bool(body.get("auto_apply", False))

                with lock:
                    if state.phase in ("running", "backing_up", "removing"):
                        self._send_json({"error": "A scan or removal is already running."}, HTTPStatus.CONFLICT)
                        return
                    state.active_tool = "photos"
                    state.phase = "running"
                    state.progress_message = "Starting…"
                    state.progress_done = 0
                    state.progress_total = 0
                    state.error_message = None

                threading.Thread(
                    target=_run_photo_scan_worker,
                    args=(root, preset, no_time_filter, backup_enabled, backup_dir, auto_apply),
                    daemon=True,
                ).start()
                self._send_json({"ok": True})
                return

            if self.path == "/api/tool-scan":
                tool = str(body.get("tool", ""))
                if tool not in ("videos", "old"):
                    self._send_json({"error": "Unsupported tool."}, HTTPStatus.BAD_REQUEST)
                    return
                folder_raw = str(body.get("folder", "")).strip().strip('"')
                if not folder_raw:
                    self._send_json({"error": "Folder path is required."}, HTTPStatus.BAD_REQUEST)
                    return
                root = Path(folder_raw).expanduser().resolve()
                if not root.is_dir():
                    self._send_json({"error": f"Folder not found: {root}"}, HTTPStatus.BAD_REQUEST)
                    return
                backup_enabled = bool(body.get("backup_enabled", True))
                backup_raw = body.get("backup_dir")
                backup_dir = Path(str(backup_raw).strip().strip('"')).expanduser() if backup_raw else None
                min_size_mb = max(0.0, float(body.get("min_size_mb", 50.0)))
                min_age_days = max(0, int(body.get("min_age_days", 180)))
                raw_cats = body.get("categories") or ["screenshot", "document", "id"]
                cats = tuple(c for c in raw_cats if c in ("screenshot", "document", "id"))
                if tool == "old" and not cats:
                    self._send_json({"error": "Select at least one category."}, HTTPStatus.BAD_REQUEST)
                    return

                with lock:
                    if state.phase in ("running", "backing_up", "removing"):
                        self._send_json({"error": "A scan or removal is already running."}, HTTPStatus.CONFLICT)
                        return
                    state.active_tool = tool
                    state.phase = "running"
                    state.progress_message = "Starting…"
                    state.progress_done = 0
                    state.progress_total = 0
                    state.error_message = None

                threading.Thread(
                    target=_run_extra_scan_worker,
                    args=(tool, root, backup_enabled, backup_dir, min_size_mb, min_age_days, cats),
                    daemon=True,
                ).start()
                self._send_json({"ok": True})
                return

            if self.path == "/api/update":
                with lock:
                    if state.plan is None or state.phase != "review":
                        self._send_json({"error": "No reviewable plan active."}, HTTPStatus.BAD_REQUEST)
                        return
                    _apply_decision_updates(state.plan, body.get("decisions", []))
                    if state.plan_path:
                        state.plan.save(state.plan_path)
                    payload = state.to_payload()
                self._send_json(payload)
                return

            if self.path == "/api/apply":
                with lock:
                    if state.plan is None or state.phase != "review":
                        self._send_json({"error": "No reviewable plan active."}, HTTPStatus.BAD_REQUEST)
                        return
                    force_backup = bool(body.get("force_backup", False))
                    if not force_backup and "decisions" in body:
                        _apply_decision_updates(state.plan, body["decisions"])
                    if state.plan_path:
                        state.plan.save(state.plan_path)
                    allow_empty = bool(body.get("allow_empty_cluster", False))
                    if (force_backup or state.backup_enabled) and state.plan.total_delete_candidates > 0:
                        state.phase = "backing_up"
                        state.progress_message = "Backing up entire target folder…"
                    else:
                        state.phase = "removing"
                        state.progress_message = "Moving unwanted photos to temporary undo storage…"

                threading.Thread(
                    target=_run_apply_photos_safe,
                    args=(allow_empty,),
                    kwargs={"force_backup": force_backup},
                    daemon=True,
                ).start()
                self._send_json({"ok": True})
                return

            if self.path == "/api/tool-apply":
                with lock:
                    if state.active_tool not in ("videos", "old") or state.phase != "review":
                        self._send_json({"error": "No reviewable file list active."}, HTTPStatus.BAD_REQUEST)
                        return
                    raw_indices = body.get("selected_indices", [])
                    selected_paths: list[str] = []
                    for idx_raw in raw_indices:
                        try:
                            idx = int(idx_raw)
                            if 0 <= idx < len(state.tool_items):
                                selected_paths.append(str(state.tool_items[idx]["path"]))
                        except (TypeError, ValueError):
                            continue
                    if not selected_paths:
                        self._send_json({"error": "No items selected to remove."}, HTTPStatus.BAD_REQUEST)
                        return
                    if state.backup_enabled:
                        state.phase = "backing_up"
                        state.progress_message = "Backing up entire target folder…"
                    else:
                        state.phase = "removing"
                        state.progress_message = "Moving selected files to temporary undo storage…"

                threading.Thread(
                    target=_run_extra_apply_worker,
                    args=(selected_paths,),
                    daemon=True,
                ).start()
                self._send_json({"ok": True})
                return

            if self.path == "/api/undo":
                with lock:
                    manifest = state.manifest_path
                    if manifest is None or state.phase != "applied":
                        self._send_json({"error": "Nothing to undo."}, HTTPStatus.BAD_REQUEST)
                        return
                try:
                    restored, _, _ = undo_manifest(manifest)
                    clear_stale_undo_dirs()
                    with lock:
                        state.restored_count = restored
                        state.moved_map = {}
                        state.phase = "restored"
                        state.version += 1
                        payload = state.to_payload()
                    self._send_json(payload)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError:
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)

    return server, csrf_token


def serve_app_ui(
    *,
    port: int = 8765,
    model_dir: Path = DEFAULT_MODEL_DIR,
    embedding_model: str = DEFAULT_DINOV2_MODEL,
    device: str = "auto",
    face_backend: str = "auto",
    open_browser: bool = True,
) -> None:
    """Start the unified local web app until interrupted (Ctrl+C)."""
    configure_runtime_env()
    server, _ = create_app_server(
        port=port,
        model_dir=model_dir,
        embedding_model=embedding_model,
        device=device,
        face_backend=face_backend,
    )
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"File Cleaner UI running locally at {url}")
    print("Keep this window open while using the app. Press Ctrl+C to close.")
    if open_browser:
        threading.Timer(0.35, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping File Cleaner UI.")
    finally:
        server.server_close()
