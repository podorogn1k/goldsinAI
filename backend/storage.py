from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from .errors import AppError


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


class SceneStore:
    def __init__(self, data_dir: Path):
        self.directory = data_dir
        self.images = data_dir / "images"
        self.database = data_dir / "goldsin.sqlite3"

    @contextmanager
    def connection(self):
        connection = sqlite3.connect(self.database, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self):
        self.images.mkdir(parents=True, exist_ok=True)
        with self.connection() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS analyses ("
                "id TEXT PRIMARY KEY, created_at TEXT NOT NULL, saved_at TEXT, document TEXT NOT NULL)"
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_saved ON analyses(saved_at DESC, id)")

    @staticmethod
    def document(row):
        result = json.loads(row["document"])
        result["saved_at"] = row["saved_at"]
        result["saved"] = row["saved_at"] is not None
        return result

    def insert(self, scene):
        with self.connection() as connection:
            connection.execute(
                "INSERT INTO analyses(id, created_at, document) VALUES (?, ?, ?)",
                (scene["id"], scene["created_at"], json.dumps(scene, ensure_ascii=False, allow_nan=False)),
            )

    def get(self, scene_id: str, *, saved_only=False):
        with self.connection() as connection:
            row = connection.execute(
                "SELECT * FROM analyses WHERE id = ?" + (" AND saved_at IS NOT NULL" if saved_only else ""),
                (scene_id,),
            ).fetchone()
        if row is None:
            raise AppError(404, "not_found", "Запись не найдена.")
        return self.document(row)

    def save(self, analysis_id: str):
        with self.connection() as connection:
            cursor = connection.execute(
                "UPDATE analyses SET saved_at = COALESCE(saved_at, ?) WHERE id = ?",
                (now_iso(), analysis_id),
            )
            if not cursor.rowcount:
                raise AppError(404, "not_found", "Результат анализа не найден. Загрузите фотографию снова.")
        return self.get(analysis_id, saved_only=True)

    def list(self, limit=50, offset=0):
        with self.connection() as connection:
            total = connection.execute("SELECT COUNT(*) FROM analyses WHERE saved_at IS NOT NULL").fetchone()[0]
            rows = connection.execute(
                "SELECT * FROM analyses WHERE saved_at IS NOT NULL ORDER BY saved_at DESC, id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return {"items": [self.document(row) for row in rows], "total": total, "limit": limit, "offset": offset}

    def export(self, ids=None):
        if ids is not None:
            return [self.get(scene_id, saved_only=True) for scene_id in dict.fromkeys(ids)]
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT * FROM analyses WHERE saved_at IS NOT NULL ORDER BY saved_at DESC, id DESC"
            ).fetchall()
        return [self.document(row) for row in rows]
