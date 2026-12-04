"""Fetch small, deterministic public train subsets from official hosts."""
import argparse
from collections import defaultdict
import csv
import io
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

from PIL import Image

from .data import labels, write_manifest

KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/mbkinaci/fruit-images-for-object-detection"
OPEN_BOXES = "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv"
OPEN_IDS = {"/m/014j1m": 0, "/m/09qck": 1, "/m/061_f": 2, "/m/0cyhj_": 3}
KAGGLE_IDS = {"apple": 0, "banana": 1, "orange": 3}


def save(stage, records, name, data, boxes, source):
    with Image.open(io.BytesIO(data)) as original:
        if original.getexif().get(274, 1) != 1:
            return False
        rgb = original.convert("RGB")
    image = f"images/{name}.png"
    label = f"labels/{name}.txt"
    rgb.save(stage / image)
    (stage / label).write_text("".join(" ".join(map(str, box)) + "\n" for box in boxes),
                              encoding="ascii")
    labels(stage / label)
    records.append(dict(image=image, label=label, series=name, source=source,
                        split="train", original_image=name))
    return True


def kaggle(stage, records, archive):
    if archive is None:
        archive = stage / "fruit.zip"
        with urlopen(KAGGLE, timeout=90) as response, archive.open("wb") as stream:
            shutil.copyfileobj(response, stream)
    with ZipFile(archive) as dataset:
        paths = sorted(path for path in dataset.namelist()
                       if path.startswith("train_zip/train/") and path.endswith(".xml"))
        for path in paths:
            annotation = ElementTree.fromstring(dataset.read(path))
            width, height = (int(annotation.findtext(f"size/{axis}"))
                             for axis in ("width", "height"))
            name = PurePosixPath(path).with_suffix(".jpg")
            raw = dataset.read(name.as_posix())
            with Image.open(io.BytesIO(raw)) as image:
                if (width, height) == (0, 0):
                    width, height = image.size
                if image.size != (width, height):
                    print(f"Skipped inconsistent annotation size: {path}")
                    continue
            boxes = []
            for item in annotation.findall("object"):
                index = KAGGLE_IDS[item.findtext("name")]
                x1, y1, x2, y2 = (int(item.findtext(f"bndbox/{key}"))
                                   for key in ("xmin", "ymin", "xmax", "ymax"))
                x1, y1 = x1 - 1, y1 - 1  # VOC coordinates are inclusive and 1-based.
                if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    print(f"Skipped out-of-bounds annotation: {path}")
                    break
                boxes.append((index, (x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                              (x2 - x1) / width, (y2 - y1) / height))
            if len(boxes) != len(annotation.findall("object")):
                continue
            if boxes:
                save(stage, records, "kaggle-" + name.stem, raw, list(dict.fromkeys(boxes)),
                     "kaggle-fruit")
    if archive.parent == stage:
        archive.unlink()


def open_images(stage, records, limit):
    grouped = defaultdict(list)
    excluded = set()
    with urlopen(OPEN_BOXES, timeout=90) as response:
        for record in csv.DictReader(io.TextIOWrapper(response, encoding="utf-8-sig")):
            index = OPEN_IDS.get(record["LabelName"])
            if index is None:
                continue
            image_id = record["ImageID"]
            if not re.fullmatch(r"[a-f0-9]{16}", image_id):
                raise ValueError(f"Unexpected Open Images ID: {image_id}")
            if any(record[key] == "1" for key in ("IsGroupOf", "IsDepiction", "IsInside")):
                excluded.add(image_id)
                continue
            x1, x2, y1, y2 = (float(record[key]) for key in ("XMin", "XMax", "YMin", "YMax"))
            grouped[image_id].append((index, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    counts = dict.fromkeys(OPEN_IDS.values(), 0)
    for image_id in sorted(grouped.keys() - excluded):
        boxes = grouped[image_id]
        classes = {box[0] for box in boxes}
        if all(counts[index] >= limit for index in classes):
            continue
        url = f"https://open-images-dataset.s3.amazonaws.com/validation/{image_id}.jpg"
        with urlopen(url, timeout=90) as response:
            if save(stage, records, "oid-" + image_id, response.read(), boxes, "open-images"):
                for index in classes:
                    counts[index] += 1
        if min(counts.values()) >= limit:
            break
    if not all(counts.values()):
        raise ValueError(f"Missing Open Images classes: {counts}")
    print(f"Open Images images per class: {counts}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["kaggle", "open-images", "roboflow-fruits"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Official local Kaggle or Roboflow ZIP")
    parser.add_argument("--version", type=int, choices=[1], help="Version of 572_FRUITS_VEGETABLES")
    parser.add_argument("--approved", type=Path, help="Reviewed Roboflow member list and archive SHA-256")
    parser.add_argument("--per-class", type=int, default=25)
    args = parser.parse_args()
    roboflow = args.source == "roboflow-fruits"
    if roboflow and (args.archive is None or args.version is None):
        parser.error("roboflow-fruits requires --archive and --version")
    if not roboflow and (args.version is not None or args.approved is not None):
        parser.error("--version and --approved only apply to roboflow-fruits")
    if args.archive is not None and args.source == "open-images":
        parser.error("--archive only applies to kaggle and roboflow-fruits")
    output = args.out.resolve()
    if args.per_class <= 0 or output.exists():
        parser.error("--per-class must be positive and --out must be new")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        (stage / "images").mkdir(parents=True)
        (stage / "labels").mkdir()
        records = []
        if args.source == "kaggle":
            kaggle(stage, records, args.archive)
        elif args.source == "open-images":
            open_images(stage, records, args.per_class)
        else:
            from .roboflow import import_fruits

            import_fruits(stage, records, args.archive, args.version, args.approved)
        if roboflow and args.approved is None:
            print("Review audit.json, images and labels before generating a train manifest")
        else:
            if not records:
                raise ValueError("No matching public images")
            write_manifest(stage / "manifest.jsonl", records)
        stage.rename(output)
    if records:
        print(f"{args.source}: {len(records)} images")


if __name__ == "__main__":
    main()
