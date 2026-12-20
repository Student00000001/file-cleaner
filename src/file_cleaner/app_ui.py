"""Unified localhost web app: folder input -> scan -> Kept/Removed view -> backup & undo."""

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
  <title>File Cleaner — Similar Photo Cleaner</title>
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
      --accent: #3b82f6;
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
      padding: 14px 24px;
      display: flex;
      flex-wrap: wrap;
      gap: 12px 20px;
      align-items: center;
      justify-content: space-between;
    }
    .brand { font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
    .sub-brand { color: var(--muted); font-size: 12px; }
    .wrap { max-width: 1380px; margin: 0 auto; padding: 26px 24px 72px; }
    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 24px;
      max-width: 780px;
      margin: 28px auto;
    }
    .panel h1 { margin: 0 0 6px; font-size: 22px; }
    .panel p.lead { margin: 0 0 20px; color: var(--muted); font-size: 14px; }
    label.field { display: block; font-size: 13px; font-weight: 600; margin-bottom: 6px; }
    .path-row { display: flex; gap: 10px; }
    input[type="text"], select {
      width: 100%;
      padding: 10px 12px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      font-size: 14px;
      outline: none;
    }
    input[type="text"]:focus, select:focus { border-color: var(--accent); }
    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 16px; }
    @media (max-width: 680px) { .grid-2 { grid-template-columns: 1fr; } .path-row { flex-direction: column; } }
    .checks { margin-top: 16px; display: flex; flex-direction: column; gap: 10px; }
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
    .error-box {
      margin-top: 14px;
      padding: 10px 14px;
      border-radius: 10px;
      background: var(--del-bg);
      border: 1px solid rgba(239, 68, 68, 0.45);
      color: #fca5a5;
      font-size: 13px;
      display: none;
    }
    .error-box.show { display: block; }
    .progress-bar-bg {
      height: 10px;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 999px;
      overflow: hidden;
      margin: 14px 0 8px;
    }
    .progress-bar-fill {
      height: 100%;
      width: 0%;
      background: var(--accent);
      transition: width 0.25s ease;
    }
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
    .banner.applied { border-color: rgba(34, 197, 94, 0.55); background: rgba(34, 197, 94, 0.08); }
    .banner.restored { border-color: rgba(59, 130, 246, 0.55); background: rgba(59, 130, 246, 0.08); }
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
    .thumb-wrap {
      position: relative;
      background: #090b0f;
      cursor: zoom-in;
      line-height: 0;
    }
    .thumb-wrap img { width: 100%; height: auto; display: block; }
    .card.delete .thumb-wrap img { opacity: 0.76; }
    .face-box {
      position: absolute;
      border: 2px solid var(--keep);
      border-radius: 4px;
      pointer-events: none;
    }
    .face-box.blink { border-color: var(--del); border-width: 2.5px; }
    .face-box.uncertain { border-color: var(--warn); border-style: dashed; }
    .face-box.bg { border-color: rgba(148, 163, 184, 0.65); border-style: dashed; border-width: 1.5px; }
    .face-tag {
      position: absolute;
      left: 0;
      bottom: calc(100% + 2px);
      font-size: 10px;
      font-weight: 700;
      padding: 1px 4px;
      border-radius: 3px;
      color: #fff;
      line-height: 1.2;
      white-space: nowrap;
      background: rgba(15, 23, 42, 0.85);
    }
    .face-box.blink .face-tag { background: rgba(220, 38, 38, 0.92); }
    .face-box.uncertain .face-tag { background: rgba(217, 119, 6, 0.92); }
    .badge-row {
      position: absolute;
      top: 8px;
      left: 8px;
      right: 8px;
      display: flex;
      justify-content: space-between;
      pointer-events: none;
    }
    .badge {
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 800;
      letter-spacing: 0.03em;
      text-transform: uppercase;
      line-height: 1.25;
      color: #fff;
    }
    .badge.keep { background: rgba(22, 163, 74, 0.94); }
    .badge.delete { background: rgba(220, 38, 38, 0.94); }
    .badge.rank { background: rgba(15, 23, 42, 0.85); color: #e2e8f0; }
    .card-body { padding: 10px 12px 12px; display: flex; flex-direction: column; gap: 7px; flex: 1; }
    .filename { font-size: 12px; font-weight: 600; word-break: break-all; }
    .dims { font-size: 11px; color: var(--muted); }
    .reasons { display: flex; flex-wrap: wrap; gap: 4px; }
    .chip {
      font-size: 11px;
      padding: 2px 7px;
      border-radius: 6px;
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text);
    }
    .chip.bad { background: var(--del-bg); border-color: rgba(239, 68, 68, 0.4); color: #fca5a5; }
    .chip.good { background: var(--keep-bg); border-color: rgba(34, 197, 94, 0.35); color: #86efac; }
    .toggle-btn { margin-top: auto; width: 100%; }
    .toggle-btn.keep { background: var(--del-bg); border-color: rgba(239, 68, 68, 0.48); color: #fecaca; }
    .toggle-btn.delete { background: var(--keep-bg); border-color: rgba(34, 197, 94, 0.48); color: #bbf7d0; }
    .undo-bar {
      max-width: 780px;
      margin: 14px auto 0;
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
      text-align: center;
      color: var(--muted);
      padding: 48px 20px;
      background: var(--surface);
      border: 1px dashed var(--border);
      border-radius: 14px;
    }
    .hidden { display: none !important; }
    dialog {
      max-width: 92vw;
      max-height: 92vh;
      padding: 0;
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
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
      <div class="brand">File Cleaner — Local Visual AI</div>
      <div class="sub-brand">100% offline · Supports .jpg, .jpeg, .png, .heic</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <button id="toggleBoxesBtn" class="btn-small hidden">Face Boxes: ON</button>
      <button id="newScanBtn" class="btn-small hidden">New Folder</button>
    </div>
  </header>

  <main class="wrap">
    <!-- Start View -->
    <section id="startView" class="panel">
      <h1>Clean Similar Photos</h1>
      <p class="lead">Finds similar (non-duplicate) shots like closed eyes or blurry retakes, keeps the best one, backs up your entire folder, and lets you undo in one click.</p>

      <label class="field" for="folderInput">Target folder path</label>
      <div class="path-row">
        <input type="text" id="folderInput" placeholder="Example: C:\Users\you\Pictures\Trip" autocomplete="off" />
        <button id="browseBtn" type="button">Browse…</button>
      </div>

      <div class="grid-2">
        <div>
          <label class="field" for="presetSelect">Similarity sensitivity</label>
          <select id="presetSelect">
            <option value="strict">Strict — very close burst shots (30 s)</option>
            <option value="balanced" selected>Balanced — recommended (60 s)</option>
            <option value="loose">Loose — broader retakes (5 min)</option>
          </select>
        </div>
        <div>
          <label class="field" for="backupDirInput">Backup folder (optional)</label>
          <input type="text" id="backupDirInput" placeholder="Default: <target>\backup (includes all subfolders)" autocomplete="off" />
        </div>
      </div>

      <div id="existingBackupNotice" class="error-box" style="background:rgba(245,158,11,0.14);border-color:rgba(245,158,11,0.45);color:#fcd34d;"></div>

      <div class="checks">
        <label class="check-row">
          <input type="checkbox" id="backupChk" checked />
          <span>
            <strong>Back up the entire target folder before removing any photos</strong>
            <span class="check-hint">Creates a verified <code>backup</code> folder inside the target folder (all subfolders included) and never overwrites an existing <code>backup</code> folder.</span>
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
            <span class="check-hint">Follows the backup checkbox above. Unchecked lets you review Kept/Removed first. Either way, you can click Undo Action below the results.</span>
          </span>
        </label>
      </div>

      <div class="btn-row">
        <button id="startBtn" class="btn-primary">Start Scan</button>
      </div>
      <div id="startError" class="error-box"></div>
    </section>

    <!-- Compact completion + Undo Action bar below the fresh Start View -->
    <div id="undoBar" class="undo-bar hidden">
      <div class="undo-note" id="undoNote">—</div>
      <button id="undoBtn" class="btn-small">Undo Action</button>
    </div>

    <!-- Progress View -->
    <section id="progressView" class="panel hidden">
      <h1 id="progTitle">Processing folder…</h1>
      <p class="lead" id="progDetail">Preparing local visual AI models…</p>
      <div class="progress-bar-bg"><div id="progFill" class="progress-bar-fill"></div></div>
      <div style="font-size:12.5px;color:var(--muted);" id="progCount">0 / 0</div>
    </section>

    <!-- Results View -->
    <section id="resultsView" class="hidden">
      <div id="statusBanner" class="banner">
        <div>
          <div class="banner-title" id="bannerTitle">—</div>
          <div class="banner-sub" id="bannerSub">—</div>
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
    let lastResetVersion = -1;
    let pollTimer = null;

    const esc = (s) => String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");

    const fmtBytes = (b) => {
      if (b < 1024) return b + " B";
      if (b < 1024 * 1024) return (b / 1024).toFixed(1) + " KB";
      if (b < 1024 * 1024 * 1024) return (b / (1024 * 1024)).toFixed(2) + " MB";
      return (b / (1024 * 1024 * 1024)).toFixed(2) + " GB";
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

    const buildFaceOverlays = (item) => {
      if (!showBoxes) return "";
      const faces = (item.score_breakdown && item.score_breakdown.metrics && item.score_breakdown.metrics.faces) || [];
      return faces.map((f) => {
        const [x1, y1, x2, y2] = f.bbox;
        const cls = !f.is_prominent ? "bg" : (f.is_blinking ? "blink" : (f.blink_uncertain ? "uncertain" : ""));
        const label = !f.is_prominent
          ? "bg"
          : (f.is_blinking ? `BLINK L:${f.blink_left.toFixed(2)} R:${f.blink_right.toFixed(2)}`
            : (f.blink_uncertain ? "angle/dark?" : "open"));
        const style = `left:${(x1 * 100).toFixed(2)}%;top:${(y1 * 100).toFixed(2)}%;width:${((x2 - x1) * 100).toFixed(2)}%;height:${((y2 - y1) * 100).toFixed(2)}%;`;
        return `<div class="face-box ${cls}" style="${style}"><span class="face-tag">${esc(label)}</span></div>`;
      }).join("");
    };

    const showView = (name) => {
      document.getElementById("startView").classList.toggle("hidden", name !== "start");
      document.getElementById("progressView").classList.toggle("hidden", name !== "progress");
      document.getElementById("resultsView").classList.toggle("hidden", name !== "results");
      document.getElementById("toggleBoxesBtn").classList.toggle("hidden", name !== "results");
      document.getElementById("newScanBtn").classList.toggle("hidden", name === "start" || name === "progress");
      if (name !== "start") document.getElementById("undoBar").classList.add("hidden");
    };

    const renderResults = () => {
      const plan = state.plan;
      const phase = state.phase; // "review" | "applied" | "restored"
      const canToggle = phase === "review" && editMode;
      const banner = document.getElementById("statusBanner");
      banner.className = "banner" + (phase === "applied" ? " applied" : (phase === "restored" ? " restored" : ""));

      let delCount = 0;
      let keepCount = 0;
      let delBytes = 0;
      for (const c of plan.clusters) {
        for (const it of c.items) {
          if (it.decision === "delete") { delCount++; delBytes += it.size_bytes; }
          else { keepCount++; }
        }
      }

      const devLabel = plan.device === "cuda" ? "GPU CUDA FP16" : (plan.device === "directml" ? "GPU DirectML" : plan.device);
      const hwText = `AI: DINOv2 (${devLabel}) + ${plan.face_backend} (${state.cpu_threads || 1} CPU threads)`;
      if (phase === "review") {
        document.getElementById("bannerTitle").textContent = editMode
          ? `Editing selection — ${keepCount} Kept · ${delCount} to Remove (${fmtBytes(delBytes)})`
          : `${plan.clusters.length} similar group(s) found — ${keepCount} Kept · ${delCount} to Remove (${fmtBytes(delBytes)})`;
        document.getElementById("bannerSub").textContent =
          `${plan.root_dir} · ${plan.total_scanned} scanned · ${hwText}` +
          (state.existing_backup_dir ? ` · Existing backup found (skipped): ${state.existing_backup_dir}` : "") +
          (editMode ? " · Click any photo button below to change Kept/Remove, then Confirm" : "");
      } else if (phase === "applied") {
        document.getElementById("bannerTitle").textContent =
          `Done — ${keepCount} Kept · ${state.applied_count} Removed (${fmtBytes(state.applied_bytes)})`;
        document.getElementById("bannerSub").textContent = state.backup_dir
          ? `Full backup verified: ${state.backup_dir} (${state.backup_files} files, ${fmtBytes(state.backup_bytes)})`
          : `Removed files are held safely so you can undo below.`;
      } else if (phase === "restored") {
        document.getElementById("bannerTitle").textContent =
          `Undone — restored ${state.restored_count} photo(s) back to their original folder`;
        document.getElementById("bannerSub").textContent = state.backup_dir
          ? `Backup copy is still intact at: ${state.backup_dir}`
          : plan.root_dir;
      }

      const showReviewBtns = phase === "review" && plan.clusters.length > 0;
      const quickBtn = document.getElementById("quickBackupRemoveBtn");
      const allowBtn = document.getElementById("allowChangesBtn");
      const cancelBtn = document.getElementById("cancelEditBtn");
      const confirmBtn = document.getElementById("confirmChangesBtn");

      quickBtn.classList.toggle("hidden", !showReviewBtns || editMode);
      allowBtn.classList.toggle("hidden", !showReviewBtns || editMode);
      cancelBtn.classList.toggle("hidden", !showReviewBtns || !editMode);
      confirmBtn.classList.toggle("hidden", !showReviewBtns || !editMode);

      quickBtn.disabled = delCount === 0;
      quickBtn.textContent = state.backup_enabled
        ? "Back Up All Photos & Remove Unwanted"
        : `Remove Unwanted (${delCount})`;
      confirmBtn.disabled = delCount === 0;
      confirmBtn.textContent = state.backup_enabled
        ? `Confirm Changes & Proceed (${delCount})`
        : `Confirm & Remove (${delCount})`;

      const container = document.getElementById("clustersContainer");
      if (!plan.clusters.length) {
        container.innerHTML = `<div class="empty"><h2>No similar photo groups found</h2><p>All ${plan.total_scanned} photos in this folder were left untouched.</p></div>`;
      } else {
        container.innerHTML = plan.clusters.map((cluster, ci) => {
          const cards = cluster.items.map((item, ii) => {
            const isKeep = item.decision === "keep";
            const badgeText = isKeep
              ? "Kept"
              : (phase === "applied" ? "Removed" : (phase === "restored" ? "Restored" : "Remove"));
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
                    <span class="badge ${item.decision}">${badgeText}</span>
                    <span class="badge rank">#${item.rank} · ${item.score.toFixed(2)}</span>
                  </div>
                </div>
                <div class="card-body">
                  <div>
                    <div class="filename">${esc(item.rel_path)}</div>
                    <div class="dims">${item.width}×${item.height} · ${fmtBytes(item.size_bytes)}</div>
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
                  <div class="cluster-title">${esc(cluster.cluster_id)} · ${cluster.items.length} similar photos</div>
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
            const ci = Number(btn.dataset.ci);
            const ii = Number(btn.dataset.ii);
            const item = state.plan.clusters[ci].items[ii];
            item.decision = item.decision === "keep" ? "delete" : "keep";
            try {
              state = await apiPost("/api/update", { decisions: collectDecisions() });
              renderResults();
            } catch (err) { showErr("resultsError", err.message); }
          });
        });

        container.querySelectorAll("[data-keep-all]").forEach((btn) => {
          btn.addEventListener("click", async () => {
            const ci = Number(btn.dataset.keepAll);
            state.plan.clusters[ci].items.forEach((it) => { it.decision = "keep"; });
            try {
              state = await apiPost("/api/update", { decisions: collectDecisions() });
              renderResults();
            } catch (err) { showErr("resultsError", err.message); }
          });
        });

        container.querySelectorAll("[data-zoom-ci]").forEach((wrap) => {
          wrap.addEventListener("click", () => {
            const ci = Number(wrap.dataset.zoomCi);
            const ii = Number(wrap.dataset.zoomIi);
            const item = state.plan.clusters[ci].items[ii];
            document.getElementById("modalTitle").textContent = item.rel_path;
            document.getElementById("modalImg").src = `/api/thumb?c=${ci}&i=${ii}&s=1600&v=${state.version}`;
            document.getElementById("previewDialog").showModal();
          });
        });
      }

      // Keep Undo bar synced for home-page status
      renderUndoBar();
    };

    const renderUndoBar = () => {
      const undoBar = document.getElementById("undoBar");
      const undoBtn = document.getElementById("undoBtn");
      if (!state) { undoBar.classList.add("hidden"); return; }
      if (state.phase === "applied" && state.manifest_path) {
        undoBar.className = "undo-bar applied";
        undoBtn.classList.remove("hidden");
        undoBtn.disabled = false;
        const folderName = state.plan ? state.plan.root_dir : "target folder";
        undoNoteText(
          `Done — removed ${state.applied_count} photo(s) (${fmtBytes(state.applied_bytes)}) from ${folderName}.` +
          (state.backup_dir ? ` Backup saved at ${state.backup_dir}.` : "")
        );
      } else if (state.phase === "restored") {
        undoBar.className = "undo-bar restored";
        undoBtn.classList.add("hidden");
        undoNoteText(
          `Undone — restored ${state.restored_count} photo(s) back to their original folder.` +
          (state.backup_dir ? ` Backup remains at ${state.backup_dir}.` : "")
        );
      } else {
        undoBar.classList.add("hidden");
      }
    };

    const undoNoteText = (msg) => {
      document.getElementById("undoNote").textContent = msg;
    };

    const collectDecisions = () => state.plan.clusters.map((c) => ({
      cluster_id: c.cluster_id,
      items: c.items.map((it) => ({ path: it.path, decision: it.decision })),
    }));

    const pollStatus = async () => {
      try {
        const resp = await fetch("/api/status", { cache: "no-store" });
        const data = await resp.json();
        state = data;
        if (data.phase === "running" || data.phase === "backing_up" || data.phase === "removing") {
          showView("progress");
          document.getElementById("progTitle").textContent = data.phase === "backing_up"
            ? "Backing up entire target folder…"
            : (data.phase === "removing" ? "Removing unwanted photos…" : "Analyzing photos locally…");
          document.getElementById("progDetail").textContent = data.progress_message || "Working…";
          const pct = data.progress_total > 0 ? Math.round((data.progress_done / data.progress_total) * 100) : 0;
          document.getElementById("progFill").style.width = `${pct}%`;
          document.getElementById("progCount").textContent = data.progress_total > 0
            ? `${data.progress_done} / ${data.progress_total} (${pct}%)`
            : "Working…";
          pollTimer = setTimeout(pollStatus, 350);
          return;
        }
        if (data.phase === "error") {
          showView("start");
          showErr("startError", data.error_message || "Scan failed.");
          return;
        }
        if (data.phase === "review") {
          showView("results");
          showErr("resultsError", data.error_message || "");
          renderResults();
          return;
        }
        if (data.phase === "applied" || data.phase === "restored") {
          editMode = false;
          if (data.version !== lastResetVersion) {
            document.getElementById("folderInput").value = "";
            document.getElementById("backupDirInput").value = "";
            document.getElementById("existingBackupNotice").classList.remove("show");
            lastResetVersion = data.version;
          }
          showView("start");
          showErr("startError", "");
          renderUndoBar();
          return;
        }
        showView("start");
        renderUndoBar();
      } catch (err) {
        showErr("startError", err.message);
        showView("start");
      }
    };

    const checkExistingBackup = async (folder) => {
      const box = document.getElementById("existingBackupNotice");
      const trimmed = (folder || "").trim();
      if (!trimmed) { box.classList.remove("show"); box.textContent = ""; return; }
      try {
        const data = await apiPost("/api/check-folder", { folder: trimmed });
        if (data.existing_backup_dir) {
          box.textContent = `Heads up: an existing backup folder was found at "${data.existing_backup_dir}". It will be skipped during scanning and will not be overwritten (a new backup_<timestamp> folder will be created if backup is enabled).`;
          box.classList.add("show");
        } else {
          box.classList.remove("show");
          box.textContent = "";
        }
      } catch (_) {
        box.classList.remove("show");
        box.textContent = "";
      }
    };

    document.getElementById("folderInput").addEventListener("blur", (e) => checkExistingBackup(e.target.value));

    document.getElementById("browseBtn").addEventListener("click", async () => {
      showErr("startError", "");
      try {
        const data = await apiPost("/api/pick-folder", {});
        if (data.path) {
          document.getElementById("folderInput").value = data.path;
          checkExistingBackup(data.path);
        }
      } catch (err) { showErr("startError", err.message); }
    });

    document.getElementById("startBtn").addEventListener("click", async () => {
      showErr("startError", "");
      showErr("resultsError", "");
      document.getElementById("undoBar").classList.add("hidden");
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
        clearTimeout(pollTimer);
        pollStatus();
      } catch (err) { showErr("startError", err.message); }
    });

    document.getElementById("quickBackupRemoveBtn").addEventListener("click", async () => {
      showErr("resultsError", "");
      try {
        await apiPost("/api/apply", { force_backup: Boolean(state.backup_enabled) });
        clearTimeout(pollTimer);
        pollStatus();
      } catch (err) { showErr("resultsError", err.message); }
    });

    document.getElementById("allowChangesBtn").addEventListener("click", () => {
      editMode = true;
      renderResults();
    });

    document.getElementById("cancelEditBtn").addEventListener("click", () => {
      editMode = false;
      renderResults();
    });

    document.getElementById("confirmChangesBtn").addEventListener("click", async () => {
      showErr("resultsError", "");
      const emptyClusters = state.plan.clusters.filter((c) => c.items.every((it) => it.decision === "delete"));
      if (emptyClusters.length > 0) {
        if (!confirm(`Warning: ${emptyClusters.length} group(s) have EVERY photo marked Remove. Continue anyway?`)) return;
      }
      try {
        editMode = false;
        await apiPost("/api/apply", {
          decisions: collectDecisions(),
          allow_empty_cluster: emptyClusters.length > 0,
        });
        clearTimeout(pollTimer);
        pollStatus();
      } catch (err) { showErr("resultsError", err.message); }
    });

    document.getElementById("undoBtn").addEventListener("click", async () => {
      showErr("startError", "");
      if (!confirm("Restore all removed photos back to their original folder?")) return;
      document.getElementById("undoBtn").disabled = true;
      try {
        state = await apiPost("/api/undo", {});
        lastResetVersion = state.version;
        showView("start");
        renderUndoBar();
      } catch (err) {
        showErr("startError", err.message);
        document.getElementById("undoBtn").disabled = false;
      }
    });

    document.getElementById("toggleBoxesBtn").addEventListener("click", (e) => {
      showBoxes = !showBoxes;
      e.target.textContent = `Face Boxes: ${showBoxes ? "ON" : "OFF"}`;
      renderResults();
    });

    document.getElementById("newScanBtn").addEventListener("click", () => {
      clearTimeout(pollTimer);
      showErr("startError", "");
      showErr("resultsError", "");
      showView("start");
    });

    document.getElementById("closeModalBtn").addEventListener("click", () => {
      document.getElementById("previewDialog").close();
    });

    pollStatus();
  </script>
</body>
</html>
"""


@dataclass
class _SessionState:
    phase: str = "idle"  # idle | running | backing_up | review | applied | restored | error
    progress_message: str = ""
    progress_done: int = 0
    progress_total: int = 0
    error_message: str | None = None
    plan: ActionPlan | None = None
    plan_path: Path | None = None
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
            "phase": self.phase,
            "progress_message": self.progress_message,
            "progress_done": self.progress_done,
            "progress_total": self.progress_total,
            "error_message": self.error_message,
            "plan": self.plan.to_dict() if self.plan else None,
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
        selected = filedialog.askdirectory(title="Select photo folder to clean")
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
    """Create the localhost-only unified web app server without starting the loop."""
    csrf_token = secrets.token_urlsafe(24)
    lock = threading.Lock()
    state = _SessionState()
    thumb_cache: dict[tuple[int, int, int, int], bytes] = {}

    def _run_apply_locked_safe(
        allow_empty_cluster: bool,
        *,
        force_backup: bool = False,
    ) -> None:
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
                state.progress_done = 0
                state.progress_total = 0
            else:
                state.phase = "removing"
                state.progress_message = "Moving unwanted photos to recoverable quarantine…"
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
                state.applied_count = result.processed_count
                state.applied_bytes = result.bytes_reclaimed
                state.phase = "applied"
                state.version += 1
        except Exception as exc:
            with lock:
                state.error_message = str(exc)
                state.phase = "review"
                state.version += 1

    def _run_scan_worker(
        root: Path,
        preset: PresetName,
        no_time_filter: bool,
        backup_enabled: bool,
        backup_dir: Path | None,
        auto_apply: bool,
    ) -> None:
        try:
            if backup_enabled and backup_dir is not None:
                resolved_bk = backup_dir.resolve()
                if resolved_bk == root:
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
                            progress=_face_prog,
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
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            plan_path = session_dir_for(f"plan_{run_id}") / "plan.json"
            plan.save(plan_path)

            with lock:
                state.plan = plan
                state.plan_path = plan_path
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
                state.phase = "review"

            if auto_apply and plan.total_delete_candidates > 0:
                _run_apply_locked_safe(allow_empty_cluster=False)
        except Exception as exc:
            with lock:
                state.error_message = str(exc)
                state.phase = "error"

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

        def _drain_request_body(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if 0 < length <= 1_048_576:
                    self.rfile.read(length)
            except Exception:
                return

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
                    state.phase = "running"
                    state.progress_message = "Starting…"
                    state.progress_done = 0
                    state.progress_total = 0
                    state.error_message = None

                threading.Thread(
                    target=_run_scan_worker,
                    args=(root, preset, no_time_filter, backup_enabled, backup_dir, auto_apply),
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
                        state.progress_message = "Moving unwanted photos to recoverable quarantine…"

                threading.Thread(
                    target=_run_apply_locked_safe,
                    args=(allow_empty,),
                    kwargs={"force_backup": force_backup},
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
