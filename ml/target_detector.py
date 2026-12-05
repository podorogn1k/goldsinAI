"""Адаптер YOLO: сохраняет предсказания четырех фруктов по именам классов."""

import hashlib
import math
from pathlib import Path

from PIL import Image

from . import detector as published

TARGETS = {name: external_id for external_id, name in published.CLASSES.values()}


class Detector:
	def __init__(self, weights_path, device, confidence_threshold):
		if not math.isfinite(confidence_threshold) or not 0 < confidence_threshold <= 1:
			raise ValueError("confidence_threshold must be in (0, 1]")
		self.device = device
		self.confidence_threshold = confidence_threshold
		self.model = published.load_model(weights_path)
		self.names = self.model.names
		if isinstance(self.names, list):
			self.names = dict(enumerate(self.names))
		if not isinstance(self.names, dict) or any(
			type(index) is not int or index < 0 or not isinstance(name, str)
			for index, name in self.names.items()
		):
			raise ValueError("Invalid checkpoint class names")

		self.class_mapping = {}
		found = set()
		for model_id, name in self.names.items():
			name = name.strip().casefold()
			if name not in TARGETS:
				continue
			if name in found:
				raise ValueError(f"Ambiguous checkpoint class: {name}")
			found.add(name)
			self.class_mapping[model_id] = (TARGETS[name], name)
		if found != TARGETS.keys():
			raise ValueError(
				f"Checkpoint is missing target classes: {sorted(TARGETS.keys() - found)}"
			)

	def metadata(self):
		return {
			"adapter": "four-fruit-v1",
			"adapter_sha256": hashlib.sha256(
				Path(__file__).read_text(encoding="utf-8").encode()
			).hexdigest(),
			"class_mapping": {
				str(model_id): {"class_id": external_id, "class_name": name}
				for model_id, (external_id, name) in self.class_mapping.items()
			},
		}

	def predict(self, image):
		if not isinstance(image, Image.Image) or image.mode != "RGB":
			raise ValueError("Expected an EXIF-oriented PIL RGB image")
		image.load()
		width, height = image.size
		(result,) = self.model.predict(
			image,
			device=self.device,
			conf=self.confidence_threshold,
			imgsz=published.IMAGE_SIZE,
			iou=published.NMS_IOU,
			max_det=published.MAX_DETECTIONS,
			agnostic_nms=False,
			augment=False,
			verbose=False,
		)
		detections = []
		for x1, y1, x2, y2, score, model_id in result.boxes.data.cpu().tolist():
			if not all(map(math.isfinite, (x1, y1, x2, y2, score, model_id))):
				raise ValueError("Non-finite model output")
			if model_id not in self.names or not 0 <= score <= 1:
				raise ValueError("Invalid class or confidence from model")
			# Фильтр применяется после инференса: вызов YOLO и его NMS не меняются.
			if model_id not in self.class_mapping or score < self.confidence_threshold:
				continue
			x1, x2 = max(0.0, x1), min(float(width), x2)
			y1, y2 = max(0.0, y1), min(float(height), y2)
			if x1 >= x2 or y1 >= y2:
				continue
			class_id, class_name = self.class_mapping[model_id]
			detections.append(
				{
					"class_id": class_id,
					"class_name": class_name,
					"confidence": score,
					"bbox_xyxy": [x1, y1, x2, y2],
				}
			)
		return {"image": {"width": width, "height": height}, "detections": detections}
