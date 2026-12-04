from dataclasses import dataclass
import math
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    data_dir: Path = PROJECT_ROOT / "var"
    weights_path: Path = PROJECT_ROOT / "models" / "best.pt"
    device: str = "cpu"
    confidence_threshold: float = 0.25
    demo: bool = False
    max_upload_bytes: int = 20 * 1024 * 1024
    max_image_pixels: int = 40_000_000

    def __post_init__(self):
        for field in ("data_dir", "weights_path"):
            path = Path(getattr(self, field))
            object.__setattr__(self, field, (path if path.is_absolute() else PROJECT_ROOT / path).resolve())
        if not math.isfinite(self.confidence_threshold) or not 0 <= self.confidence_threshold <= 1:
            raise ValueError("GOLDSIN_CONFIDENCE must be between 0 and 1")
        if self.max_upload_bytes <= 0 or self.max_image_pixels <= 0:
            raise ValueError("Image limits must be positive")

    @classmethod
    def from_env(cls):
        return cls(
            data_dir=Path(os.environ.get("GOLDSIN_DATA_DIR", PROJECT_ROOT / "var")),
            weights_path=Path(os.environ.get("GOLDSIN_WEIGHTS", PROJECT_ROOT / "models" / "best.pt")),
            device=os.environ.get("GOLDSIN_DEVICE", "cpu"),
            confidence_threshold=float(os.environ.get("GOLDSIN_CONFIDENCE", "0.25")),
            demo=os.environ.get("GOLDSIN_DEMO", "0").lower() in {"1", "true", "yes"},
            max_upload_bytes=int(os.environ.get("GOLDSIN_MAX_UPLOAD_BYTES", str(20 * 1024 * 1024))),
            max_image_pixels=int(os.environ.get("GOLDSIN_MAX_IMAGE_PIXELS", "40000000")),
        )
