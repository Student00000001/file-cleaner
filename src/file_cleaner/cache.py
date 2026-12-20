"""SQLite cache for image embeddings, thumbnails, and quality evaluations."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from .scanner import ImageMetadata

THUMB_SIZE = 64


class ScanCache:
    """Persistent cache keyed by (path, size_bytes, mtime_ns, model/backend)."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.cache_path))
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embedding_cache (
                    path TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    model_name TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    thumb_gray BLOB NOT NULL,
                    PRIMARY KEY (path, size_bytes, mtime_ns, model_name)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS quality_cache (
                    path TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    backend_name TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (path, size_bytes, mtime_ns, backend_name)
                )
                """
            )

    def get_embedding(
        self, meta: ImageMetadata, model_name: str
    ) -> tuple[np.ndarray, np.ndarray] | None:
        row = self._conn.execute(
            """
            SELECT dim, embedding, thumb_gray
            FROM embedding_cache
            WHERE path = ? AND size_bytes = ? AND mtime_ns = ? AND model_name = ?
            """,
            (meta.path, meta.size_bytes, meta.mtime_ns, model_name),
        ).fetchone()
        if row is None:
            return None
        dim, emb_blob, thumb_blob = row
        emb = np.frombuffer(emb_blob, dtype=np.float32).copy()
        if emb.shape[0] != dim:
            return None
        thumb = np.frombuffer(thumb_blob, dtype=np.uint8).copy()
        if thumb.shape[0] != THUMB_SIZE * THUMB_SIZE:
            return None
        return emb, thumb.reshape((THUMB_SIZE, THUMB_SIZE))

    def put_embedding(
        self,
        meta: ImageMetadata,
        model_name: str,
        embedding: np.ndarray,
        thumb_gray: np.ndarray,
    ) -> None:
        emb_f32 = np.ascontiguousarray(embedding, dtype=np.float32)
        thumb_u8 = np.ascontiguousarray(thumb_gray, dtype=np.uint8)
        if thumb_u8.shape != (THUMB_SIZE, THUMB_SIZE):
            raise ValueError(f"Expected thumbnail {(THUMB_SIZE, THUMB_SIZE)}, got {thumb_u8.shape}")
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO embedding_cache
                    (path, size_bytes, mtime_ns, model_name, dim, embedding, thumb_gray)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    meta.path,
                    meta.size_bytes,
                    meta.mtime_ns,
                    model_name,
                    int(emb_f32.shape[0]),
                    emb_f32.tobytes(),
                    thumb_u8.tobytes(),
                ),
            )

    def get_quality(self, meta: ImageMetadata, backend_name: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            """
            SELECT payload_json
            FROM quality_cache
            WHERE path = ? AND size_bytes = ? AND mtime_ns = ? AND backend_name = ?
            """,
            (meta.path, meta.size_bytes, meta.mtime_ns, backend_name),
        ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def put_quality(
        self, meta: ImageMetadata, backend_name: str, payload: dict[str, Any]
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO quality_cache
                    (path, size_bytes, mtime_ns, backend_name, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    meta.path,
                    meta.size_bytes,
                    meta.mtime_ns,
                    backend_name,
                    json.dumps(payload),
                ),
            )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> ScanCache:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
