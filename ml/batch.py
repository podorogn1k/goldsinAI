"""Run web-equivalent inference over a folder of JPEG and PNG images."""

import argparse
import json
from pathlib import Path

from .data import SUFFIXES
from .detector import Detector, IMAGE_SIZE, MAX_DETECTIONS, NMS_IOU, load_rgb
from .evaluate import digest, settings
from .target_detector import Detector as TargetDetector


def main():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--weights", type=Path, required=True)
	parser.add_argument("--images", type=Path, required=True)
	parser.add_argument(
		"--frozen", type=Path, help="Replay the published four-class evaluation settings"
	)
	parser.add_argument("--device", help="Device without --frozen (default: cpu)")
	parser.add_argument(
		"--confidence", type=float, help="Threshold without --frozen (default: 0.45)"
	)
	parser.add_argument("--out", type=Path, required=True)
	args = parser.parse_args()
	if args.out.exists():
		raise FileExistsError(args.out)
	if args.frozen:
		if args.device is not None or args.confidence is not None:
			parser.error("Do not override device or confidence together with --frozen")
		frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
		if settings(args.weights, frozen["device"], frozen["threshold"]) != frozen:
			raise ValueError("Runtime differs from frozen settings")
		detector = Detector(args.weights, frozen["device"], frozen["threshold"])
	else:
		detector = TargetDetector(
			args.weights,
			args.device or "cpu",
			args.confidence if args.confidence is not None else 0.45,
		)
		frozen = {
			"weights_sha256": digest(args.weights),
			"device": detector.device,
			"threshold": detector.confidence_threshold,
			"image_size": IMAGE_SIZE,
			"nms_iou": NMS_IOU,
			"max_det": MAX_DETECTIONS,
			**detector.metadata(),
		}
	paths = sorted(
		path
		for path in args.images.rglob("*")
		if path.is_file() and path.suffix.lower() in SUFFIXES
	)
	if not paths:
		raise ValueError(f"No images in {args.images}")
	results, errors = [], []
	for path in paths:
		name = path.relative_to(args.images).as_posix()
		try:
			results.append({"file": name, **detector.predict(load_rgb(path))})
		except Exception as error:
			errors.append({"file": name, "error": str(error)})
	with args.out.open("x", encoding="utf-8") as stream:
		json.dump(
			{"settings": frozen, "results": results, "errors": errors},
			stream,
			ensure_ascii=False,
			indent=2,
			allow_nan=False,
		)
	if errors:
		raise SystemExit(f"{len(errors)} files failed; see {args.out}")


if __name__ == "__main__":
	main()
