from io import BytesIO
import logging
from pathlib import PurePosixPath
from time import perf_counter
import warnings
from uuid import uuid4

from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import ValidationError

from .errors import AppError
from .schemas import CLASSES, DetectorResult
from .storage import now_iso

logger = logging.getLogger(__name__)


def normalize_image(content, settings):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(content)) as opened:
                if opened.format not in {"JPEG", "PNG"}:
                    raise AppError(415, "unsupported_image", "Выберите фотографию в формате JPEG или PNG.")
                if opened.width * opened.height > settings.max_image_pixels:
                    raise AppError(413, "image_too_large", "Слишком большое разрешение фотографии. Уменьшите изображение.")
                opened.load()
                oriented = ImageOps.exif_transpose(opened)
                if "A" in oriented.getbands() or "transparency" in oriented.info:
                    rgba = oriented.convert("RGBA")
                    image = Image.new("RGB", rgba.size, "white")
                    image.paste(rgba, mask=rgba.getchannel("A"))
                else:
                    image = oriented.convert("RGB")
                image.info.clear()
                return image
    except AppError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise AppError(413, "image_too_large", "Слишком большое разрешение фотографии.") from error
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as error:
        raise AppError(400, "invalid_image", "Файл поврежден или не является изображением JPEG/PNG.") from error


class AnalysisService:
    def __init__(self, settings, runner, store):
        self.settings = settings
        self.runner = runner
        self.store = store

    def analyze(self, content: bytes, filename: str):
        image = normalize_image(content, self.settings)
        started = perf_counter()
        raw_result = self.runner.predict(image)
        elapsed = round((perf_counter() - started) * 1000, 2)
        try:
            result = DetectorResult.model_validate(raw_result)
            if (result.image.width, result.image.height) != image.size:
                raise ValueError("Detector image dimensions do not match normalized image")
        except (ValidationError, ValueError, TypeError) as error:
            logger.warning("Invalid detector result: %s", error)
            raise AppError(502, "invalid_detector_result", "Модель вернула некорректный результат. Запись не сохранена.") from error
        counts = dict.fromkeys(CLASSES.values(), 0)
        for detection in result.detections:
            counts[detection.class_name] += 1
        scene_id = str(uuid4())
        safe_filename = PurePosixPath((filename or "photo").replace("\\", "/")).name[:255] or "photo"
        scene = {
            "id": scene_id, "filename": safe_filename, "created_at": now_iso(), "saved_at": None,
            **result.model_dump(), "image_url": f"/api/images/{scene_id}", "counts": counts,
            "total_objects": sum(counts.values()), "mode": self.runner.mode,
            "duration_ms": elapsed, "saved": False, "detector": dict(self.runner.metadata),
        }
        image_path = self.store.images / f"{scene_id}.png"
        try:
            image.save(image_path, format="PNG")
            self.store.insert(scene)
        except Exception:
            image_path.unlink(missing_ok=True)
            raise
        return scene
