"""End-to-end HTTP tests for the unified local web app (backup, remove, thumb, undo)."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageFilter

from file_cleaner.app_ui import create_app_server


def _write_scene_pair(folder: Path) -> tuple[Path, Path]:
    y, x = np.indices((240, 320))
    pat = (((x // 12) + (y // 12)) % 2) * 180 + 30
    rgb = np.stack([pat, np.clip(pat + 20, 0, 255), 255 - pat], axis=-1).astype(np.uint8)
    sharp = Image.fromarray(rgb, mode="RGB")
    blur = sharp.filter(ImageFilter.GaussianBlur(radius=3.5))
    p_sharp = folder / "sharp.jpg"
    p_blur = folder / "blur.jpg"
    sharp.save(p_sharp, quality=95)
    blur.save(p_blur, quality=90)
    return p_sharp, p_blur


def _post_json(url: str, body: dict, token: str) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-CSRF-Token": token},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_app_ui_full_flow_with_backup_and_undo(tmp_path: Path) -> None:
    folder = tmp_path / "trip"
    folder.mkdir()
    p_sharp, p_blur = _write_scene_pair(folder)
    orig_blur = p_blur.read_bytes()

    # Stub DinoEmbedder so the HTTP flow test runs instantaneously without GPU/model load.
    class FakeEmbedder:
        def __init__(self, **_kwargs) -> None:
            self.device = "cpu"

        def embed_images(self, images, cache=None, progress=None):
            embs = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(images), 1))
            thumbs = [np.full((64, 64), 120, dtype=np.uint8) for _ in images]
            return embs, thumbs

    server, token = create_app_server(port=0, face_backend="none")
    base = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. Home HTML renders cleanly
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "Clean Similar Photos" in html
            assert "Back Up All Photos & Remove Unwanted" in html
            assert "Remove Unwanted" in html
            assert "Allow Changes &amp; Proceed" in html
            assert "Undo Action" in html
            assert 'if (data.phase === "applied" || data.phase === "restored")' in html

        # 2. Rejects POST without CSRF token
        bad_req = urllib.request.Request(
            f"{base}/api/start",
            data=json.dumps({"folder": str(folder)}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_req, timeout=5)
            raise AssertionError("Expected 403 without CSRF token")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403

        # 3. Start scan with backup checkbox ON -> quick apply creates full backup
        with patch("file_cleaner.app_ui.DinoEmbedder", FakeEmbedder):
            _post_json(
                f"{base}/api/start",
                {
                    "folder": str(folder),
                    "preset": "balanced",
                    "backup_enabled": True,
                    "auto_apply": False,
                },
                token,
            )
            status = {}
            for _ in range(50):
                status = _get_json(f"{base}/api/status")
                if status["phase"] in ("review", "error"):
                    break
                time.sleep(0.05)

        assert status["phase"] == "review", status
        items = status["plan"]["clusters"][0]["items"]
        assert items[0]["rel_path"] == "sharp.jpg" and items[0]["decision"] == "keep"
        assert items[1]["rel_path"] == "blur.jpg" and items[1]["decision"] == "delete"

        # 4. Apply with backup enabled -> creates full backup, moves blur.jpg, thumbnail still serves removed photo
        _post_json(f"{base}/api/apply", {"force_backup": True}, token)
        for _ in range(50):
            status = _get_json(f"{base}/api/status")
            if status["phase"] in ("applied", "review"):
                break
            time.sleep(0.05)

        assert status["phase"] == "applied", status
        assert status["applied_count"] == 1
        assert status["backup_dir"] is not None
        bk_dir = Path(status["backup_dir"])
        assert bk_dir == folder / "backup"
        assert not (folder / ".file_cleaner").exists()
        assert (bk_dir / "sharp.jpg").exists() and (bk_dir / "blur.jpg").exists()
        assert p_sharp.exists() and not p_blur.exists()

        # /api/check-folder detects the existing backup folder
        chk = _post_json(f"{base}/api/check-folder", {"folder": str(folder)}, token)
        assert chk["existing_backup_dir"] == str(bk_dir.resolve())

        # Thumbnail of removed item (index 1) must still decode and return JPEG bytes
        with urllib.request.urlopen(
            f"{base}/api/thumb?c=0&i=1&s=640&v={status['version']}", timeout=5
        ) as resp:
            assert resp.status == 200
            assert resp.read()[:2] == b"\xff\xd8"

        # 5. Undo restores blur.jpg byte-for-byte while backup stays intact
        undone = _post_json(f"{base}/api/undo", {}, token)
        assert undone["phase"] == "restored"
        assert undone["restored_count"] == 1
        assert p_blur.exists() and p_blur.read_bytes() == orig_blur
        assert bk_dir.exists()

        # 6. Scan with backup_enabled=False -> quick apply (force_backup=False) creates NO backup
        with patch("file_cleaner.app_ui.DinoEmbedder", FakeEmbedder):
            _post_json(
                f"{base}/api/start",
                {
                    "folder": str(folder),
                    "preset": "balanced",
                    "backup_enabled": False,
                    "auto_apply": False,
                },
                token,
            )
            for _ in range(50):
                status = _get_json(f"{base}/api/status")
                if status["phase"] in ("review", "error"):
                    break
                time.sleep(0.05)

        assert status["phase"] == "review" and status["backup_enabled"] is False
        _post_json(f"{base}/api/apply", {"force_backup": False}, token)
        for _ in range(50):
            status = _get_json(f"{base}/api/status")
            if status["phase"] in ("applied", "review", "error"):
                break
            time.sleep(0.05)
        assert status["phase"] == "applied", status
        assert status["backup_dir"] is None
        assert not p_blur.exists()
        undone2 = _post_json(f"{base}/api/undo", {}, token)
        assert undone2["phase"] == "restored" and p_blur.exists()
    finally:
        server.shutdown()
        server.server_close()
