"""Localhost-only side-by-side review gallery for approving/overriding cleanup plans."""

from __future__ import annotations

import hmac
import io
import json
import secrets
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .config import DeleteMode
from .executor import apply_plan
from .planner import ActionPlan
from .scanner import load_rgb_image

_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>File Cleaner — Review Similar Photos</title>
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
      --del-bg: rgba(239, 68, 68, 0.15);
      --warn: #f59e0b;
      --accent: #60a5fa;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.4;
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
    .meta { color: var(--muted); font-size: 13px; margin-top: 2px; }
    .actions { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
    .stat-pill {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 5px 12px;
      font-size: 13px;
    }
    button {
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      border-radius: 8px;
      padding: 8px 14px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: transform 0.08s ease, background 0.15s ease, border-color 0.15s ease;
    }
    button:hover:not(:disabled) { border-color: #475569; background: #262e3c; }
    button:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn-danger { background: #dc2626; border-color: #dc2626; color: white; }
    .btn-danger:hover:not(:disabled) { background: #b91c1c; border-color: #b91c1c; }
    .btn-small { padding: 4px 10px; font-size: 12px; }
    main { max-width: 1440px; margin: 0 auto; padding: 20px 24px 64px; }
    .cluster {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      margin-bottom: 22px;
      overflow: hidden;
    }
    .cluster-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 12px 16px;
      border-bottom: 1px solid var(--border);
      gap: 12px;
      flex-wrap: wrap;
    }
    .cluster-title { font-weight: 650; font-size: 14px; }
    .cluster-sub { color: var(--muted); font-size: 12px; }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(290px, 1fr));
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
      transition: border-color 0.15s ease, opacity 0.15s ease;
    }
    .card.keep { border-color: rgba(34, 197, 94, 0.72); }
    .card.delete { border-color: rgba(239, 68, 68, 0.72); }
    .thumb-wrap {
      position: relative;
      width: 100%;
      background: #0a0c10;
      cursor: zoom-in;
      line-height: 0;
    }
    .thumb-wrap img {
      width: 100%;
      height: auto;
      display: block;
    }
    .card.delete .thumb-wrap img { opacity: 0.78; }
    .face-box {
      position: absolute;
      border: 2px solid var(--keep);
      border-radius: 4px;
      pointer-events: none;
      box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.55);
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
      line-height: 1.2;
      padding: 1px 4px;
      border-radius: 3px;
      color: #fff;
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
      color: white;
    }
    .badge.keep { background: rgba(22, 163, 74, 0.94); }
    .badge.delete { background: rgba(220, 38, 38, 0.94); }
    .badge.rank { background: rgba(15, 23, 42, 0.82); color: #e2e8f0; }
    .card-body { padding: 10px 12px 12px; display: flex; flex-direction: column; gap: 8px; flex: 1; }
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
    .bars { display: grid; grid-template-columns: 72px 1fr 34px; gap: 4px 8px; font-size: 11px; color: var(--muted); align-items: center; }
    .bar-bg { height: 6px; background: var(--bg); border-radius: 999px; overflow: hidden; }
    .bar-fill { height: 100%; background: var(--accent); border-radius: 999px; }
    .card-foot { margin-top: auto; display: flex; gap: 8px; align-items: center; justify-content: space-between; padding-top: 4px; }
    .toggle-btn { width: 100%; }
    .toggle-btn.keep { background: var(--del-bg); border-color: rgba(239, 68, 68, 0.5); color: #fecaca; }
    .toggle-btn.delete { background: var(--keep-bg); border-color: rgba(34, 197, 94, 0.5); color: #bbf7d0; }
    .toast {
      position: fixed;
      bottom: 20px;
      right: 24px;
      background: #1e293b;
      border: 1px solid var(--border);
      padding: 10px 16px;
      border-radius: 10px;
      font-size: 13px;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
      display: none;
      z-index: 40;
    }
    .toast.show { display: block; }
    .empty {
      text-align: center;
      color: var(--muted);
      padding: 64px 20px;
      background: var(--surface);
      border: 1px dashed var(--border);
      border-radius: 14px;
    }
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
    .modal-img-wrap { position: relative; max-height: calc(92vh - 54px); overflow: auto; background: #000; display: flex; justify-content: center; }
    .modal-img-wrap img { max-width: 90vw; max-height: calc(92vh - 58px); object-fit: contain; }
  </style>
</head>
<body>
  <header>
    <div>
      <div class="brand">File Cleaner — Similar Photo Review</div>
      <div class="meta" id="metaLine">Loading plan…</div>
    </div>
    <div class="actions">
      <span class="stat-pill" id="statSummary">—</span>
      <button id="toggleBoxesBtn" class="btn-small">Face Boxes: ON</button>
      <button id="saveBtn">Save Plan</button>
      <button id="applyBtn" class="btn-danger">Move Selected to Recycle Bin</button>
    </div>
  </header>
  <main id="content"></main>
  <div id="toast" class="toast"></div>
  <dialog id="previewDialog">
    <div class="modal-head">
      <div id="modalTitle" style="font-size:13px;font-weight:600;word-break:break-all;"></div>
      <button id="closeModalBtn" class="btn-small">Close (Esc)</button>
    </div>
    <div class="modal-img-wrap"><img id="modalImg" alt="Full preview" /></div>
  </dialog>
  <script>
    const CSRF_TOKEN = __CSRF_TOKEN__;
    let plan = __PLAN_JSON__;
    const DELETE_MODE = __DELETE_MODE__;
    let showBoxes = true;
    let dirty = false;

    const esc = (s) => String(s)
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

    const showToast = (msg, ms = 3400) => {
      const el = document.getElementById("toast");
      el.textContent = msg;
      el.classList.add("show");
      clearTimeout(el._timer);
      el._timer = setTimeout(() => el.classList.remove("show"), ms);
    };

    const updateSummary = () => {
      let delCount = 0;
      let delBytes = 0;
      for (const c of plan.clusters) {
        for (const item of c.items) {
          if (item.decision === "delete") {
            delCount++;
            delBytes += item.size_bytes;
          }
        }
      }
      document.getElementById("metaLine").textContent =
        `${plan.root_dir} · preset: ${plan.preset} · ${plan.total_scanned} scanned · AI: DINOv2 (${plan.device}) + ${plan.face_backend}`;
      document.getElementById("statSummary").textContent =
        `${plan.clusters.length} group(s) · ${delCount} to remove (${fmtBytes(delBytes)})${dirty ? " · unsaved" : ""}`;
      const applyBtn = document.getElementById("applyBtn");
      applyBtn.disabled = delCount === 0;
      const modeLabel = DELETE_MODE === "quarantine"
        ? "Move Selected to Quarantine"
        : (DELETE_MODE === "permanent" ? "Permanently Delete Selected" : "Move Selected to Recycle Bin");
      applyBtn.textContent = `${modeLabel} (${delCount})`;
    };

    const barRow = (label, value) => {
      const pct = Math.max(0, Math.min(100, Math.round((value || 0) * 100)));
      return `<span>${label}</span><div class="bar-bg"><div class="bar-fill" style="width:${pct}%"></div></div><span>${pct}%</span>`;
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
        return `<div class="face-box ${cls}" style="${style}"><span class="face-tag">${label}</span></div>`;
      }).join("");
    };

    const render = () => {
      updateSummary();
      const root = document.getElementById("content");
      if (!plan.clusters.length) {
        root.innerHTML = `<div class="empty"><h2>No similar photo groups found</h2><p>Try re-running with <code>--preset loose</code> or <code>--no-time-filter</code>.</p></div>`;
        return;
      }
      root.innerHTML = plan.clusters.map((cluster, ci) => {
        const cards = cluster.items.map((item, ii) => {
          const isKeep = item.decision === "keep";
          const sb = item.score_breakdown || {};
          const hasFaces = (sb.prominent_face_count || 0) > 0;
          const chips = (item.reasons || []).map((r) => {
            const bad = /closed|blur|soft|overexposed|crushed|squint|vanish|not clearly/i.test(r);
            const good = /best|open|sharpest/i.test(r);
            return `<span class="chip ${bad ? "bad" : (good ? "good" : "")}">${esc(r)}</span>`;
          }).join("");
          return `
            <article class="card ${item.decision}">
              <div class="thumb-wrap" data-ci="${ci}" data-ii="${ii}">
                <img loading="lazy" src="/api/thumb?c=${ci}&i=${ii}&s=640" alt="${esc(item.rel_path)}" />
                ${buildFaceOverlays(item)}
                <div class="badge-row">
                  <span class="badge ${item.decision}">${isKeep ? "Keep" : "Delete"}</span>
                  <span class="badge rank">#${item.rank} · ${item.score.toFixed(2)}</span>
                </div>
              </div>
              <div class="card-body">
                <div>
                  <div class="filename">${esc(item.rel_path)}</div>
                  <div class="dims">${item.width}×${item.height} · ${fmtBytes(item.size_bytes)}</div>
                </div>
                <div class="reasons">${chips}</div>
                <div class="bars">
                  ${hasFaces ? barRow("Eyes", sb.eye_openness) : ""}
                  ${hasFaces ? barRow("Face focus", sb.face_sharpness_norm) : ""}
                  ${barRow("Sharpness", sb.global_sharpness_norm)}
                  ${barRow("Exposure", sb.exposure_score)}
                </div>
                <div class="card-foot">
                  <button class="btn-small toggle-btn ${item.decision}" data-toggle-ci="${ci}" data-toggle-ii="${ii}">
                    ${isKeep ? "Mark Delete" : "Keep Instead"}
                  </button>
                </div>
              </div>
            </article>
          `;
        }).join("");

        return `
          <section class="cluster">
            <div class="cluster-head">
              <div>
                <div class="cluster-title">${cluster.cluster_id} · ${cluster.items.length} similar photos</div>
                <div class="cluster-sub">DINOv2 similarity avg ${cluster.avg_pair_sim.toFixed(3)} (min ${cluster.min_pair_sim.toFixed(3)}, max ${cluster.max_pair_sim.toFixed(3)})</div>
              </div>
              <button class="btn-small" data-keep-all="${ci}">Keep All in Group</button>
            </div>
            <div class="grid">${cards}</div>
          </section>
        `;
      }).join("");

      root.querySelectorAll("[data-toggle-ci]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const ci = Number(btn.dataset.toggleCi);
          const ii = Number(btn.dataset.toggleIi);
          const item = plan.clusters[ci].items[ii];
          item.decision = item.decision === "keep" ? "delete" : "keep";
          dirty = true;
          render();
        });
      });

      root.querySelectorAll("[data-keep-all]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const ci = Number(btn.dataset.keepAll);
          plan.clusters[ci].items.forEach((it) => { it.decision = "keep"; });
          dirty = true;
          render();
        });
      });

      root.querySelectorAll(".thumb-wrap").forEach((wrap) => {
        wrap.addEventListener("click", () => {
          const ci = Number(wrap.dataset.ci);
          const ii = Number(wrap.dataset.ii);
          const item = plan.clusters[ci].items[ii];
          document.getElementById("modalTitle").textContent = item.rel_path;
          document.getElementById("modalImg").src = `/api/thumb?c=${ci}&i=${ii}&s=1600`;
          document.getElementById("previewDialog").showModal();
        });
      });
    };

    const savePlan = async () => {
      const resp = await fetch("/api/save", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-CSRF-Token": CSRF_TOKEN },
        body: JSON.stringify({ plan }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Save failed");
      dirty = false;
      updateSummary();
      return data;
    };

    document.getElementById("toggleBoxesBtn").addEventListener("click", (e) => {
      showBoxes = !showBoxes;
      e.target.textContent = `Face Boxes: ${showBoxes ? "ON" : "OFF"}`;
      render();
    });

    document.getElementById("saveBtn").addEventListener("click", async () => {
      try {
        await savePlan();
        showToast("Plan saved.");
      } catch (err) {
        showToast("Error: " + err.message, 5000);
      }
    });

    document.getElementById("applyBtn").addEventListener("click", async () => {
      const emptyClusters = plan.clusters.filter((c) => c.items.every((it) => it.decision === "delete"));
      if (emptyClusters.length > 0) {
        const proceed = confirm(
          `Warning: ${emptyClusters.length} group(s) have EVERY photo marked Delete (${emptyClusters.map((c) => c.cluster_id).join(", ")}). Continue anyway?`
        );
        if (!proceed) return;
      } else {
        const delCount = plan.clusters.reduce((acc, c) => acc + c.items.filter((i) => i.decision === "delete").length, 0);
        if (!confirm(`Proceed to remove ${delCount} photo(s) using mode "${DELETE_MODE}"?`)) return;
      }

      try {
        await savePlan();
        const resp = await fetch("/api/apply", {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-CSRF-Token": CSRF_TOKEN },
          body: JSON.stringify({ plan, allow_empty_cluster: emptyClusters.length > 0 }),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || "Apply failed");
        showToast(`Done: ${data.processed_count} removed (${fmtBytes(data.bytes_reclaimed)}). Manifest: ${data.manifest_path}`, 7000);
        // Remove deleted items visually after apply.
        plan.clusters.forEach((c) => {
          c.items = c.items.filter((it) => it.decision === "keep");
        });
        plan.clusters = plan.clusters.filter((c) => c.items.length >= 2);
        render();
      } catch (err) {
        showToast("Error: " + err.message, 6000);
      }
    });

    document.getElementById("closeModalBtn").addEventListener("click", () => {
      document.getElementById("previewDialog").close();
    });

    render();
  </script>
</body>
</html>
"""


def _validate_updated_plan(original: ActionPlan, incoming: dict[str, Any]) -> ActionPlan:
    """Apply only allowed decision toggles from the client onto the trusted server plan."""
    by_cluster: dict[str, dict[str, str]] = {}
    for c in incoming.get("clusters", []):
        cid = str(c.get("cluster_id", ""))
        item_map: dict[str, str] = {}
        for it in c.get("items", []):
            dec = it.get("decision")
            if dec in ("keep", "delete"):
                item_map[str(it.get("path", ""))] = dec
        by_cluster[cid] = item_map

    for cluster in original.clusters:
        updates = by_cluster.get(cluster.cluster_id, {})
        for item in cluster.items:
            if item.path in updates:
                item.decision = updates[item.path]  # type: ignore[assignment]
    return original


def serve_review_ui(
    plan_path: Path,
    *,
    port: int = 8765,
    mode: DeleteMode = "recycle",
    quarantine_dir: Path | None = None,
    open_browser: bool = True,
) -> None:
    """Start the localhost-only review UI server until interrupted (Ctrl+C)."""
    plan = ActionPlan.load(plan_path)
    csrf_token = secrets.token_urlsafe(24)
    lock = threading.Lock()
    thumb_cache: dict[tuple[int, int, int], bytes] = {}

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
                html = (
                    _HTML_TEMPLATE.replace("__CSRF_TOKEN__", json.dumps(csrf_token))
                    .replace("__PLAN_JSON__", json.dumps(plan.to_dict()))
                    .replace("__DELETE_MODE__", json.dumps(mode))
                ).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html)
                return

            if parsed.path == "/api/thumb":
                qs = parse_qs(parsed.query)
                try:
                    ci = int(qs["c"][0])
                    ii = int(qs["i"][0])
                    size = int(qs.get("s", ["640"])[0])
                    size = 1600 if size >= 1200 else 640
                    item = plan.clusters[ci].items[ii]
                except (KeyError, ValueError, IndexError):
                    self.send_error(HTTPStatus.BAD_REQUEST, "Invalid thumbnail reference")
                    return

                cache_key = (ci, ii, size)
                with lock:
                    cached = thumb_cache.get(cache_key)
                if cached is None:
                    try:
                        rgb = load_rgb_image(item.path, max_side=size)
                        buf = io.BytesIO()
                        rgb.save(buf, format="JPEG", quality=86 if size <= 640 else 92)
                        cached = buf.getvalue()
                        if size <= 640:
                            with lock:
                                thumb_cache[cache_key] = cached
                    except Exception as exc:
                        self.send_error(HTTPStatus.NOT_FOUND, f"Could not load image: {exc}")
                        return

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(cached)))
                self.send_header("Cache-Control", "private, max-age=300")
                self.end_headers()
                self.wfile.write(cached)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_origin_and_csrf():
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

            if self.path == "/api/save":
                with lock:
                    _validate_updated_plan(plan, body.get("plan", {}))
                    plan.save(plan_path)
                self._send_json({"ok": True, "plan_path": str(plan_path)})
                return

            if self.path == "/api/apply":
                try:
                    with lock:
                        _validate_updated_plan(plan, body.get("plan", {}))
                        plan.save(plan_path)
                        result = apply_plan(
                            plan,
                            mode=mode,
                            quarantine_dir=quarantine_dir,
                            allow_empty_cluster=bool(body.get("allow_empty_cluster", False)),
                        )
                    self._send_json(
                        {
                            "ok": True,
                            "processed_count": result.processed_count,
                            "skipped_missing_count": result.skipped_missing_count,
                            "bytes_reclaimed": result.bytes_reclaimed,
                            "manifest_path": str(result.manifest_path) if result.manifest_path else None,
                        }
                    )
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Review UI running locally at {url} (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping review UI.")
    finally:
        server.server_close()
