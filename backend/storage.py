from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from .errors import AppError
from .nutrition import calculate_nutrition


def now_iso():
	return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


class SceneStore:
	def __init__(self, data_dir: Path):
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
			# Контекст sqlite3 завершает транзакцию, но не закрывает соединение.
			connection.close()

	def initialize(self):
		self.images.mkdir(parents=True, exist_ok=True)
		with self.connection() as connection:
			connection.execute("PRAGMA journal_mode=WAL")
			connection.execute(
				"CREATE TABLE IF NOT EXISTS analyses ("
				"id TEXT PRIMARY KEY, created_at TEXT NOT NULL, saved_at TEXT, document TEXT NOT NULL)"
			)
			connection.execute(
				"CREATE INDEX IF NOT EXISTS idx_saved ON analyses(saved_at DESC, id)"
			)

	@staticmethod
	def document(row):
		result = json.loads(row["document"])
		result["saved_at"] = row["saved_at"]
		result["saved"] = row["saved_at"] is not None
		result.setdefault("nutrition", None)

		return result

	def insert(self, scene):
		with self.connection() as connection:
			connection.execute(
				"INSERT INTO analyses(id, created_at, document) VALUES (?, ?, ?)",
				(
					scene["id"],
					scene["created_at"],
					json.dumps(scene, ensure_ascii=False, allow_nan=False),
				),
			)

	def get(self, scene_id: str, *, saved_only=False):
		with self.connection() as connection:
			row = connection.execute(
				"SELECT * FROM analyses WHERE id = ?"
				+ (" AND saved_at IS NOT NULL" if saved_only else ""),
				(scene_id,),
			).fetchone()

		if row is None:
			raise AppError(404, "not_found", "Запись не найдена.")

		return self.document(row)

	def save(self, analysis_id: str, masses_g=None, include_nutrients=None):
		with self.connection() as connection:
			# Повторное сохранение не должно затереть расчет из параллельного запроса.
			connection.execute("BEGIN IMMEDIATE")
			row = connection.execute(
				"SELECT * FROM analyses WHERE id = ?", (analysis_id,)
			).fetchone()
			if row is None:
				raise AppError(
					404, "not_found", "Результат анализа не найден. Загрузите фотографию снова."
				)

			scene = self.document(row)
			if (masses_g or include_nutrients) and scene["mode"] == "demo":
				raise AppError(
					422, "archived_demo", "Добавьте реальную фотографию для расчета калорий."
				)
			previous = scene["nutrition"] or {}
			nutrients_changed = include_nutrients is not None and include_nutrients != previous.get(
				"include_nutrients", False
			)
			if masses_g is not None or nutrients_changed:
				if masses_g is None:
					masses_g = {
						name: item["mass_g"] for name, item in previous.get("items", {}).items()
					}
				if include_nutrients is None:
					include_nutrients = previous.get("include_nutrients", False)
				scene["nutrition"] = calculate_nutrition(
					masses_g, scene["counts"], include_nutrients
				)

			# COALESCE сохраняет первую дату даже при повторном нажатии «Сохранить».
			connection.execute(
				"UPDATE analyses SET saved_at = COALESCE(saved_at, ?), document = ? WHERE id = ?",
				(now_iso(), json.dumps(scene, ensure_ascii=False, allow_nan=False), analysis_id),
			)

		return self.get(analysis_id, saved_only=True)

	def list(self, limit=50, offset=0):
		with self.connection() as connection:
			total = connection.execute(
				"SELECT COUNT(*) FROM analyses WHERE saved_at IS NOT NULL"
			).fetchone()[0]
			rows = connection.execute(
				"SELECT * FROM analyses WHERE saved_at IS NOT NULL ORDER BY saved_at DESC, id DESC LIMIT ? OFFSET ?",
				(limit, offset),
			).fetchall()

		return {
			"items": [self.document(row) for row in rows],
			"total": total,
			"limit": limit,
			"offset": offset,
		}

	def export(self, ids=None):
		if ids is not None:
			return [self.get(scene_id, saved_only=True) for scene_id in dict.fromkeys(ids)]

		with self.connection() as connection:
			rows = connection.execute(
				"SELECT * FROM analyses WHERE saved_at IS NOT NULL ORDER BY saved_at DESC, id DESC"
			).fetchall()

		return [self.document(row) for row in rows]
