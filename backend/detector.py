"""The only bridge to the independently developed ML module."""

import hashlib
import importlib
import logging
from threading import Lock

from .config import Settings
from .errors import AppError

logger = logging.getLogger(__name__)


class DemoDetector:
    """Explicit UI-development fixture. Never selected as a fallback."""

    def predict(self, image):
        width, height = image.size
        boxes = [(0.08, 0.14, 0.38, 0.56), (0.48, 0.10, 0.88, 0.40),
                 (0.18, 0.62, 0.42, 0.92), (0.60, 0.50, 0.91, 0.90)]
        classes = ["apple", "banana", "pear", "orange"]
        return {
            "image": {"width": width, "height": height},
            "detections": [
                {"class_id": i + 1, "class_name": name, "confidence": 0.9,
                 "bbox_xyxy": [x1 * width, y1 * height, x2 * width, y2 * height]}
                for i, (name, (x1, y1, x2, y2)) in enumerate(zip(classes, boxes))
            ],
        }


class DetectorRunner:
    def __init__(self, settings: Settings, detector=None):
        self.settings = settings
        self.instance = detector
        self.lock = Lock()
        self.message = "Модель еще не загружена."
        self.mode = "demo" if settings.demo else "local"
        self.metadata = {"mode": self.mode, "device": settings.device,
                         "confidence_threshold": settings.confidence_threshold}

    def initialize(self):
        if self.instance is not None:
            self.message = "Детектор готов к работе."
            return
        if self.settings.demo:
            self.instance = DemoDetector()
            self.message = "Демонстрационный режим — результаты условные."
            return
        if not self.settings.weights_path.is_file():
            self.message = "Модель пока не подключена. История доступна; анализ появится после подключения весов."
            return
        try:
            module = importlib.import_module("ml.detector")
            # Keep constructor adaptation here when Ilya supplies the ML implementation.
            self.instance = module.Detector(
                weights_path=str(self.settings.weights_path),
                device=self.settings.device,
                confidence_threshold=self.settings.confidence_threshold,
            )
            with self.settings.weights_path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            self.metadata.update(weights_name=self.settings.weights_path.name, weights_sha256=digest)
            self.message = "Локальная модель готова к работе."
        except Exception:
            self.instance = None
            logger.exception("Cannot initialize the local detector")
            self.message = "Не удалось подключить модель. Проверьте ML-модуль, зависимости и настройки весов."

    def status(self):
        return {"ready": self.instance is not None, "mode": self.mode, "message": self.message}

    def predict(self, image):
        if self.instance is None:
            raise AppError(503, "detector_unavailable", self.message)
        try:
            # A single shared model instance is not assumed to be thread-safe.
            with self.lock:
                return self.instance.predict(image)
        except AppError:
            raise
        except Exception as error:
            logger.exception("Detector inference failed")
            raise AppError(502, "inference_failed", "Не удалось обработать фотографию. Попробуйте другую или проверьте модель.") from error
