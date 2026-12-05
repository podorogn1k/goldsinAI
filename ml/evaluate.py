"""Evaluate the detector and freeze the operating point on validation."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import platform
from statistics import mean, median
from time import perf_counter

from . import detector as detector_module
from .data import check_limits, inspect, public_report, read_manifest
from .detector import CLASSES, IMAGE_SIZE, MAX_DETECTIONS, NMS_IOU, Detector, load_rgb

AP_FLOOR = 0.001
IOU_LEVELS = tuple(i / 100 for i in range(50, 100, 5))
CANDIDATES = tuple(i / 100 for i in range(5, 96, 5))


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2]-a[0]) * (a[3]-a[1]) + (b[2]-b[0]) * (b[3]-b[1]) - overlap
    return overlap / union


def match(predictions, targets, minimum_iou):
    matched = set()
    outcomes = []
    for score, frame, box in predictions:
        candidates = ((iou(box, truth), idx) for idx, truth in enumerate(targets[frame])
                      if (frame, idx) not in matched)
        overlap, idx = max(candidates, default=(0, -1))
        hit = overlap >= minimum_iou
        if hit:
            matched.add((frame, idx))
        outcomes.append((score, hit))
    return outcomes


def average_precision(outcomes, support):
    if not support:
        return None
    curve = [0.0] * 101
    tp = 0
    for rank, (_, hit) in enumerate(outcomes, 1):
        tp += hit
        if hit:
            for index in range(tp * 100 // support + 1):
                curve[index] = max(curve[index], tp / rank)
    return mean(curve)


def targets_for(row, width, height):
    return [(CLASSES[index][0],
             [(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height])
            for index, x, y, w, h in row["boxes"]]


def outcomes_for(frames):
    result = {}
    for class_id, name in CLASSES.values():
        targets = [[box for cid, box in truth if cid == class_id] for truth, _ in frames]
        predictions = sorted(
            ((d["confidence"], frame, d["bbox_xyxy"])
             for frame, (_, detections) in enumerate(frames)
             for d in detections if d["class_id"] == class_id),
            key=lambda item: -item[0],
        )
        result[name] = (sum(map(len, targets)), [
            match(predictions, targets, minimum_iou) for minimum_iou in IOU_LEVELS
        ])
    return result


def operating_point(outcomes, threshold):
    classes = {}
    for name, (support, levels) in outcomes.items():
        selected = [hit for score, hit in levels[0] if score >= threshold]
        tp = sum(selected)
        fp, fn = len(selected) - tp, support - tp
        classes[name] = {
            "support": support, "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / support if support else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        }
    return {"by_class": classes, "macro_f1": mean(item["f1"] for item in classes.values())}


def count_mae(frames):
    errors = {name: [] for _, name in CLASSES.values()}
    totals = []
    for truth, detections in frames:
        totals.append(abs(len(truth) - len(detections)))
        for class_id, name in CLASSES.values():
            errors[name].append(abs(sum(cid == class_id for cid, _ in truth) -
                                    sum(d["class_id"] == class_id for d in detections)))
    return {"total": mean(totals), "by_class": {name: mean(values) for name, values in errors.items()}}


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def settings(weights, device, threshold):
    from importlib.metadata import version

    return {"weights_sha256": digest(weights), "device": device, "threshold": threshold,
            "image_size": IMAGE_SIZE, "nms_iou": NMS_IOU, "max_det": MAX_DETECTIONS,
            "ap_floor": AP_FLOOR,
            "detector_sha256": sha256(Path(detector_module.__file__).read_text(
                encoding="utf-8").encode()).hexdigest(),
            "versions": {name: version(name) for name in (
                "ultralytics", "torch", "torchvision", "Pillow", "opencv-python", "numpy"
            )}}


def collect(rows, detector, timed=False):
    frames, durations = [], []
    if timed:
        detector.predict(load_rgb(rows[0]["image"]))
    for row in rows:
        start = perf_counter()
        image = load_rgb(row["image"])
        detections = detector.predict(image)["detections"]
        durations.append(perf_counter() - start)
        frames.append((targets_for(row, *image.size), detections))
    return frames, durations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["val", "test", "organizer"])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--roboflow-only", action="store_true")
    parser.add_argument("--comparison", type=Path, help="Frozen model selection required for Roboflow test")
    args = parser.parse_args()
    if args.split == "test" and (not args.roboflow_only or args.comparison is None):
        parser.error("test requires --roboflow-only and --comparison")
    if args.split != "test" and args.comparison is not None:
        parser.error("--comparison only applies to test")
    if args.split == "organizer" and args.roboflow_only:
        parser.error("organizer uses its own manifest")
    if args.out.exists() or args.out.resolve() == args.frozen.resolve():
        parser.error("--out must be a new file distinct from --frozen")
    if args.split != "val":
        frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
        if settings(args.weights, args.device, frozen["threshold"]) != frozen:
            raise ValueError("Runtime differs from frozen validation settings")
        if args.split == "test":
            comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
            if comparison["settings"] != frozen or comparison.get("validation_source") != "roboflow":
                raise ValueError("Test requires the Roboflow validation winner and its frozen settings")
    elif args.frozen.exists():
        raise FileExistsError(args.frozen)
    all_rows = read_manifest(args.manifest)
    if args.split == "val" and any(row["split"] == "organizer" for row in all_rows):
        raise ValueError("Keep organizer data separate from validation")
    inspect(all_rows, roboflow_only=args.roboflow_only)
    rows = [row for row in all_rows if row["split"] == args.split]
    if args.roboflow_only:
        public_report(all_rows, ("test",) if args.split == "test" else ("train", "val"))
    else:
        check_limits(rows if args.split == "organizer" else all_rows, organizer=args.split == "organizer")
    detector = Detector(args.weights, args.device, AP_FLOOR)
    frames, _ = collect(rows, detector)
    outcomes = outcomes_for(frames)
    ap = {name: [average_precision(level, support) for level in levels]
          for name, (support, levels) in outcomes.items()}
    if args.split == "val":
        threshold = max(CANDIDATES, key=lambda x: (operating_point(outcomes, x)["macro_f1"], x))
        frozen = settings(args.weights, args.device, threshold)
    detector.confidence_threshold = frozen["threshold"]
    actual, seconds = collect(rows, detector, timed=True)
    import torch

    gpu = None if str(args.device).lower() in {"cpu", "mps"} else torch.cuda.get_device_name()
    report = {
        "split": args.split, "settings": frozen, "images": len(rows),
        "map50": mean(levels[0] for levels in ap.values()),
        "map50_95": mean(value for levels in ap.values() for value in levels),
        **operating_point(outcomes_for(actual), frozen["threshold"]),
        "count_mae": count_mae(actual), "speed": {
            "median_ms": 1000 * median(seconds),
            "mean_ms": 1000 * mean(seconds), "images_per_second": 1 / mean(seconds),
            "system": platform.platform(), "cpu": platform.processor() or platform.machine(),
            "gpu": gpu, "cuda": torch.version.cuda,
        },
        "predictions": [{"image": row.get("original_image", Path(row["image"]).name),
                         "detections": detections}
                        for row, (_, detections) in zip(rows, actual)],
    }
    if args.split == "val":
        report["validation_source"] = "roboflow" if args.roboflow_only else "own"
        report["validation_samples"] = [
            {"image": digest(row["image"]), "label": digest(row["label"])} for row in rows
        ]
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    if args.split == "val":
        with args.frozen.open("x", encoding="utf-8") as stream:
            json.dump(frozen, stream, indent=2)


if __name__ == "__main__":
    main()
