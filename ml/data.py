"""Validate and materialize an explicitly sourced YOLO detection dataset."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import shutil
import tempfile

from .detector import NAMES, load_rgb

SUFFIXES = {".png", ".jpg", ".jpeg"}
PARTS = {"train", "val", "organizer"}
ROBOFLOW = "roboflow-fruit-detection-and-classification-v2"
HOUDAS = "roboflow-houdas-fruit-cokfu-v1-four-class"
PUBLIC_PARTS = ("train", "val", "test")


def read_manifest(path):
    path = Path(path).resolve()
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            row = json.loads(line)
            for key in ("image", "label"):
                row[key] = str((path.parent / row[key]).resolve())
            rows.append(row)
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


def write_manifest(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")


def labels(path):
    return parse_labels(Path(path).read_text(encoding="utf-8-sig"), path)


def parse_labels(text, path, mapping=NAMES):
    result = []
    for number, line in enumerate(text.splitlines(), 1):
        try:
            index, x, y, w, h = line.split()
            index = int(index)
            x, y, w, h = map(float, (x, y, w, h))
            if index not in mapping or not all(math.isfinite(v) for v in (x, y, w, h)):
                raise ValueError
            if (not 0 < w <= 1 or not 0 < h <= 1 or
                    not 0 <= x <= 1 or not 0 <= y <= 1 or
                    min(x - w / 2, y - h / 2) < -1e-6 or
                    max(x + w / 2, y + h / 2) > 1 + 1e-6):
                raise ValueError
            box = (index, x, y, w, h)
            if box in result:
                raise ValueError
            result.append(box)
        except ValueError as error:
            raise ValueError(f"{path}:{number}: invalid or duplicate YOLO box") from error
    return result


def pixel_digest(image):
    return sha256(f"{image.width}x{image.height}:".encode() + image.tobytes()).hexdigest()


def inspect(rows, *, unassigned=False, roboflow_only=False):
    if roboflow_only and {row.get("source") for row in rows} not in ({ROBOFLOW}, {HOUDAS}):
        raise ValueError("This mode requires a single supported public Roboflow source")
    parts = PUBLIC_PARTS if roboflow_only else PARTS
    hashes, series = {}, defaultdict(set)
    for row in rows:
        path = Path(row["image"])
        if path.suffix.lower() not in SUFFIXES:
            raise ValueError(f"Expected JPEG or PNG: {path}")
        image = load_rgb(path)
        # Ultralytics training reads stored pixels. Require normalized inputs.
        from PIL import Image
        with Image.open(path) as source:
            if source.format not in {"JPEG", "PNG"} or source.getexif().get(274, 1) != 1:
                raise ValueError(f"Save oriented JPEG/PNG pixels and update labels: {path}")
            if source.mode != "RGB" or "transparency" in source.info:
                raise ValueError(f"Save RGB pixels with transparency on white: {path}")
        if min(image.size) < 10:
            raise ValueError(f"Image smaller than YOLO minimum: {path}")
        row["boxes"] = labels(row["label"])
        if not isinstance(row.get("series"), str) or not row["series"].strip():
            raise ValueError(f"Missing series: {path}")
        if not isinstance(row.get("source"), str) or not row["source"].strip():
            raise ValueError(f"Missing source: {path}")
        part = row.get("split")
        if not (part in parts or (unassigned and part is None)):
            raise ValueError(f"Invalid split: {path}: {part}")
        if not roboflow_only and row["source"] not in {"own", "organizer"} and part != "train":
            raise ValueError(f"External images are train-only: {path}")
        if (row["source"] == "organizer") != (part == "organizer"):
            raise ValueError(f"Organizer images require separate source and split: {path}")
        series[(row["source"], row["series"])].add(part)
        digest = pixel_digest(image)
        if digest in hashes:
            raise ValueError(f"Duplicate decoded image: {path} and {hashes[digest]}")
        hashes[digest] = path
    if any(len(parts) > 1 for parts in series.values()):
        raise ValueError("A capture series spans multiple splits")


def stats(rows):
    boxes = Counter(index for row in rows for index, *_ in row["boxes"])
    negatives = sum(not row["boxes"] for row in rows)
    return (len(rows), len(rows) - negatives, negatives, *(boxes[i] for i in NAMES))


MINIMUM = {
    "total": (200, 160, 40, 60, 60, 60, 60),
    "train": (150, 0, 30, 40, 40, 40, 40),
    "val": (50, 0, 10, 15, 15, 15, 15),
    "organizer": (100, 0, 20, 50, 50, 50, 50),
}
STAT_NAMES = ("images", "positive", "negative", *NAMES.values())


def deficit(actual, minimum):
    return sum(max(0, need - found) for found, need in zip(actual, minimum))


def check_limits(rows, organizer=False):
    own = [row for row in rows if row["source"] == "own"]
    groups = {"total": own, **{
        split: [row for row in own if row.get("split") == split] for split in ("train", "val")
    }}
    if organizer:
        groups = {"organizer": [row for row in rows if row["source"] == "organizer"]}
    report = {name: dict(zip(STAT_NAMES, stats(group))) for name, group in groups.items()}
    for name, group in groups.items():
        minimum = MINIMUM[name]
        if deficit(stats(group), minimum):
            raise ValueError(f"{name}: {report[name]} below required {dict(zip(STAT_NAMES, minimum))}")
    return report


def assign_series(rows, seed, attempts):
    if any(row["source"] != "own" or row.get("split") is not None for row in rows):
        raise ValueError("split expects unassigned own rows")
    if attempts < 1:
        raise ValueError("attempts must be positive")
    if deficit(stats(rows), MINIMUM["total"]):
        raise ValueError(f"Own collection below overall minima: {dict(zip(STAT_NAMES, stats(rows)))}")
    groups = defaultdict(list)
    for row in rows:
        groups[row["series"]].append(row)
    totals = stats(rows)
    counts = {key: stats(group) for key, group in groups.items()}
    rng = random.Random(seed)
    keys = sorted(groups)
    best = math.inf
    for _ in range(attempts):
        rng.shuffle(keys)
        val = (0,) * len(totals)
        for end, key in enumerate(keys, 1):
            val = tuple(a + b for a, b in zip(val, counts[key]))
            train = tuple(a - b for a, b in zip(totals, val))
            score = deficit(val, MINIMUM["val"]) + deficit(train, MINIMUM["train"])
            best = min(best, score)
            if not score:
                selected = set(keys[:end])
                for row in rows:
                    row["split"] = "val" if row["series"] in selected else "train"
                return
    raise ValueError(f"No valid split found in {attempts} shuffles (minimum deficit {best}); "
                     "increase attempts, assign whole series manually or collect more data")


def public_report(rows, parts):
    if {row["split"] for row in rows} != set(parts):
        raise ValueError(f"Expected exactly these Roboflow splits: {', '.join(parts)}")
    report = {}
    for part in parts:
        counts = dict(zip(STAT_NAMES, stats([row for row in rows if row["split"] == part])))
        if any(not counts[name] for name in NAMES.values()):
            raise ValueError(f"Roboflow {part} requires all four classes: {counts}")
        report[part] = counts
    return report


def assign_roboflow(rows, seed, attempts):
    if attempts < 1:
        raise ValueError("attempts must be positive")
    groups = defaultdict(list)
    for row in rows:
        if row.get("split") is not None:
            raise ValueError("Import with --all-splits to create unassigned Roboflow rows")
        groups[row["series"]].append(row)
    classes = {key: {box[0] for row in group for box in row["boxes"]}
               for key, group in groups.items()}
    negatives = {key for key, group in groups.items() if any(not row["boxes"] for row in group)}
    if any(sum(index in group for group in classes.values()) < 3 for index in NAMES):
        raise ValueError("Need at least three independent groups for every class")
    keys = sorted(groups)
    holdout = max(min(4, len(keys) // 3), round(0.15 * len(keys)))
    rng = random.Random(seed)
    for _ in range(attempts):
        rng.shuffle(keys)
        partitions = (keys[2 * holdout:], keys[:holdout], keys[holdout:2 * holdout])
        if all(set().union(*(classes[key] for key in part)) == NAMES.keys() and
               (len(negatives) < 3 or not negatives.isdisjoint(part))
               for part in partitions):
            for split, part in zip(PUBLIC_PARTS, partitions):
                for key in part:
                    for row in groups[key]:
                        row["split"] = split
            return
    raise ValueError("Could not put all four classes in each split; review group coverage")


def materialize(rows, output, *, separate_test=False):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        records = []
        for number, row in enumerate(rows):
            split = row["split"]
            source = Path(row["image"])
            stem = f"{number:07d}"
            image = Path("images") / split / (stem + source.suffix.lower())
            label = Path("labels") / split / (stem + ".txt")
            for path in (image, label):
                (stage / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, stage / image)
            (stage / label).write_text("".join(" ".join(map(str, box)) + "\n"
                                               for box in row["boxes"]), encoding="ascii")
            records.append({**{k: row[k] for k in ("split", "source", "series")},
                            "image": image.as_posix(), "label": label.as_posix(),
                            "original_image": row.get("original_image", source.name)})
            if "provenance" in row:
                records[-1]["provenance"] = row["provenance"]
        if separate_test:
            write_manifest(stage / "test.jsonl", [row for row in records if row["split"] == "test"])
            records = [row for row in records if row["split"] != "test"]
        write_manifest(stage / "manifest.jsonl", records)
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["validate", "split", "merge"])
    parser.add_argument("manifest", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attempts", type=int, default=10000)
    parser.add_argument("--organizer", action="store_true")
    parser.add_argument("--roboflow-only", action="store_true",
                        help="Split the audited dataset into train/val and a separate test manifest")
    args = parser.parse_args()
    if args.action != "validate" and not args.out:
        parser.error("--out is required")
    if args.organizer and args.action != "validate":
        parser.error("--organizer only applies to validate")
    if args.roboflow_only and args.action != "split":
        parser.error("--roboflow-only applies to split")
    rows = [row for path in args.manifest for row in read_manifest(path)]
    if args.roboflow_only:
        if args.action != "split" or args.organizer or args.attempts < 1:
            parser.error("--roboflow-only requires split with positive --attempts")
        inspect(rows, unassigned=True, roboflow_only=True)
        assign_roboflow(rows, args.seed, args.attempts)
        report = public_report(rows, PUBLIC_PARTS)
        materialize(rows, args.out, separate_test=True)
        print(json.dumps(report, indent=2))
        return
    inspect(rows, unassigned=args.action == "split")
    if args.action == "split":
        assign_series(rows, args.seed, args.attempts)
    report = check_limits(rows, args.organizer)
    if args.action == "split":
        with args.out.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps({k: v for k, v in row.items() if k != "boxes"},
                                        ensure_ascii=False) + "\n")
    if args.action == "merge":
        if any(row["split"] == "organizer" for row in rows):
            parser.error("keep organizer data separate")
        materialize(rows, args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
