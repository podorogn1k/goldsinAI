"""Подключение локальной модели через адаптер четырех фруктов."""

import hashlib
import json
import logging
import os
from threading import Lock

from ml import detector as detector_module
from ml.target_detector import Detector
from ml.release import PIN, verify

from .config import MODEL_RELEASE_DIR, Settings
from .errors import AppError

logger = logging.getLogger(__name__)


def verify_pinned_model(settings):
	if settings.weights_path != MODEL_RELEASE_DIR / "best.pt":
		return

	pin = json.loads(PIN.read_text(encoding="utf-8"))
	for name in ("best.pt", "frozen.json"):
		verify(MODEL_RELEASE_DIR / name, pin["sha256"][name])

	frozen = json.loads((MODEL_RELEASE_DIR / "frozen.json").read_text(encoding="utf-8"))
	actual = {
		"weights_sha256": pin["sha256"]["best.pt"],
		"threshold": settings.confidence_threshold,
		"image_size": detector_module.IMAGE_SIZE,
		"nms_iou": detector_module.NMS_IOU,
		"max_det": detector_module.MAX_DETECTIONS,
	}
	for name, value in actual.items():
		if frozen.get(name) != value:
			raise ValueError(f"Model release requires {name}={frozen.get(name)}, got {value}")


class DetectorRunner:
	def __init__(self, settings: Settings, detector=None):
		self.settings = settings
		self.instance = detector
		self.lock = Lock()
		self.message = "Модель еще не загружена."
		self.mode = "local"
		self.metadata = {
			"mode": self.mode,
			"device": settings.device,
			"confidence_threshold": settings.confidence_threshold,
		}

	def initialize(self):
		if self.instance is not None:
			self.message = "Детектор готов к работе."
			return

		if not self.settings.weights_path.is_file():
			self.message = (
				"Веса модели не найдены. Загрузите комплект модели и перезапустите приложение."
			)
			return

		try:
			verify_pinned_model(self.settings)
			os.environ.setdefault("YOLO_CONFIG_DIR", str(self.settings.data_dir))
			self.instance = Detector(
				weights_path=str(self.settings.weights_path),
				device=self.settings.device,
				confidence_threshold=self.settings.confidence_threshold,
			)

			with self.settings.weights_path.open("rb") as stream:
				digest = hashlib.file_digest(stream, "sha256").hexdigest()
			self.metadata.update(
				weights_name=self.settings.weights_path.name, weights_sha256=digest
			)
			self.metadata.update(self.instance.metadata())
			self.message = "Локальная модель готова к работе."
		except Exception:
			self.instance = None
			logger.exception("Cannot initialize the local detector")
			self.message = (
				"Не удалось подключить модель. Проверьте ML-модуль, зависимости и настройки весов."
			)

	def status(self):
		return {"ready": self.instance is not None, "mode": self.mode, "message": self.message}

	def predict(self, image):
		if self.instance is None:
			raise AppError(503, "detector_unavailable", self.message)

		try:
			# Один экземпляр модели обслуживает все запросы; инференс сериализуется.
			with self.lock:
				return self.instance.predict(image)
		except AppError:
			raise
		except Exception as error:
			logger.exception("Detector inference failed")
			raise AppError(
				502,
				"inference_failed",
				"Не удалось обработать фотографию. Попробуйте другую или проверьте модель.",
			) from error
