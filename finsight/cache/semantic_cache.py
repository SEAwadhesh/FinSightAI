"""Semantic cache (Module 6, Session 9).

If a new question is semantically near-identical (cosine >= threshold) to one
answered recently, return the stored answer and skip retrieval + generation.
SQLite + NumPy: free, file-based, no extra server.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np


class SemanticCache:
    def __init__(self, db_path: Path, threshold: float = 0.95, ttl_s: int = 86400):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.threshold = threshold
        self.ttl_s = ttl_s
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(db_path), check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS cache (id INTEGER PRIMARY KEY, scope TEXT, question TEXT, "
            "embedding BLOB, payload TEXT, created REAL)"
        )
        self._db.execute("CREATE INDEX IF NOT EXISTS idx_cache_scope_created ON cache(scope, created)")
        self._db.commit()

    @staticmethod
    def _norm(vec: list[float]) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float32)
        n = np.linalg.norm(v)
        return v / n if n else v

    def lookup(self, embedding: list[float], scope: str = "") -> tuple[dict, float] | None:
        """Return the closest unexpired payload in the requested scope, if above threshold."""
        query = self._norm(embedding)
        cutoff = time.time() - self.ttl_s
        with self._lock:
            rows = self._db.execute(
                "SELECT embedding, payload FROM cache WHERE scope = ? AND created >= ?",
                (scope, cutoff),
            ).fetchall()

        best_payload = None
        best_similarity = float("-inf")
        for stored_embedding, payload in rows:
            vector = np.frombuffer(stored_embedding, dtype=np.float32)
            similarity = float(np.dot(query, vector))
            if similarity > best_similarity:
                best_similarity = similarity
                best_payload = payload

        if best_payload is None or best_similarity < self.threshold:
            return None
        return json.loads(best_payload), best_similarity

    def store(self, question: str, embedding: list[float], payload: dict, scope: str = "") -> None:
        """Persist a payload with its normalized embedding and scope."""
        normalized = self._norm(embedding)
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            with self._db:
                self._db.execute(
                    "INSERT INTO cache (scope, question, embedding, payload, created) VALUES (?, ?, ?, ?, ?)",
                    (scope, question, normalized.tobytes(), serialized, time.time()),
                )

    def clear(self) -> int:
        with self._lock:
            n = self._db.execute("DELETE FROM cache").rowcount
            self._db.commit()
        return n

    def size(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
