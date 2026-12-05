"""Public detector contract. The model is loaded only on construction."""
import math
from pathlib import Path

from PIL import Image, ImageOps

CLASSES = {0: (1, "apple"), 1: (2, "banana"), 2: (3, "pear"), 3: (4, "orange")}
NAMES = {index: name for index, (_, name) in CLASSES.items()}
HOUDAS_NAMES = {
    **NAMES, 4: "grape", 5: "lemon", 6: "peach", 7: "strawberry", 8: "tomato", 9: "watermelon",
}
IMAGE_SIZE = 640
NMS_IOU = 0.7
MAX_DETECTIONS = 300


def load_rgb(path):
    with Image.open(path) as source:
        oriented = ImageOps.exif_transpose(source)
        rgba = oriented.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        background.alpha_composite(rgba)
        return background.convert("RGB")


def load_model(weights_path):
    weights = Path(weights_path).resolve(strict=True)
    if not weights.is_file() or weights.suffix.lower() != ".pt":
        raise ValueError(f"Expected local .pt weights: {weights}")
    from ultralytics import YOLO

    return YOLO(str(weights), task="detect")


class Detector:
    def __init__(self, weights_path, device, confidence_threshold):
        if not 0 < confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be in (0, 1]")
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.model = load_model(weights_path)
        if self.model.names not in (NAMES, HOUDAS_NAMES):
            raise ValueError(f"Unexpected checkpoint class mapping: {self.model.names}")
        self.class_filter = {"classes": list(CLASSES)} if self.model.names == HOUDAS_NAMES else {}

    def predict(self, image):
        if not isinstance(image, Image.Image) or image.mode != "RGB":
            raise ValueError("Expected an EXIF-oriented PIL RGB image")
        image.load()
        width, height = image.size
        result, = self.model.predict(
            image, device=self.device, conf=self.confidence_threshold,
            imgsz=IMAGE_SIZE, iou=NMS_IOU, max_det=MAX_DETECTIONS,
            agnostic_nms=False, augment=False, verbose=False,
            **self.class_filter,
        )
        detections = []
        for x1, y1, x2, y2, score, model_id in result.boxes.data.cpu().tolist():
            if not all(map(math.isfinite, (x1, y1, x2, y2, score, model_id))):
                raise ValueError("Non-finite model output")
            if model_id not in CLASSES or not 0 <= score <= 1:
                raise ValueError("Invalid class or confidence from model")
            if score < self.confidence_threshold:
                continue
            x1, x2 = max(0.0, x1), min(float(width), x2)
            y1, y2 = max(0.0, y1), min(float(height), y2)
            if x1 >= x2 or y1 >= y2:
                continue
            class_id, class_name = CLASSES[model_id]
            detections.append(dict(class_id=class_id, class_name=class_name,
                                   confidence=score, bbox_xyxy=[x1, y1, x2, y2]))
        return {"image": {"width": width, "height": height}, "detections": detections}
