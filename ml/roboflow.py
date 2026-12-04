"""Review and import the official ML DataTrain 572_FRUITS_VEGETABLES export."""
from collections import Counter
from hashlib import file_digest
import io
import json
from pathlib import PurePosixPath
import re
from zipfile import ZipFile

from PIL import Image
import yaml

from .data import ROBOFLOW, SUFFIXES, parse_labels, pixel_digest
from .detector import NAMES

PROJECT = "https://universe.roboflow.com/ml-datatrain/572_fruits_vegetables"


def export_mapping(dataset, version):
    config = yaml.safe_load(dataset.read("data.yaml"))
    expected = {"workspace": "ml-datatrain", "project": "572_fruits_vegetables",
                "version": version, "license": "MIT", "url": f"{PROJECT}/dataset/{version}"}
    metadata = config.get("roboflow", {})
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("data.yaml must identify the ML DataTrain 572_FRUITS_VEGETABLES export")
    names = config["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    by_name = {name: index for index, name in NAMES.items()}
    normalized = {index: name.strip().casefold() for index, name in names.items()}
    if (set(normalized) != set(range(len(normalized))) or
            len(set(normalized.values())) != len(normalized) or "" in normalized.values() or
            not by_name.keys() <= set(normalized.values()) or
            config.get("nc", len(normalized)) != len(normalized)):
        raise ValueError("Expected unique class names including Apple, Banana, Pear and Orange")
    mapping = {index: by_name[name] for index, name in normalized.items() if name in by_name}
    return normalized, mapping, expected


def candidate(dataset, member, names, mapping, *, allow_negative=False):
    image_path = PurePosixPath(member)
    label = f"{image_path.parts[0]}/labels/{image_path.stem}.txt"
    raw = dataset.read(label).decode("utf-8-sig")
    original_boxes = parse_labels(raw.strip(), label, names)
    boxes = [(mapping[index], *box) for index, *box in original_boxes if index in mapping]
    if not boxes and (not allow_negative or not original_boxes):
        raise ValueError("No target boxes; excluded from the positive public subset")
    excluded = Counter(names[index] for index, *_ in original_boxes if index not in mapping)
    image = Image.open(io.BytesIO(dataset.read(member)))
    with image:
        if (image.format not in {"JPEG", "PNG"} or image.getexif().get(274, 1) != 1
                or min(image.size) < 10 or "transparency" in image.info or "A" in image.getbands()):
            raise ValueError("Unsupported image format, orientation, size or transparency")
        rgb = image.convert("RGB")
    return rgb, boxes, excluded


def import_fruits(stage, records, archive, version, approval, *, all_splits=False):
    source_parts = {"train", "valid", "val", "test"} if all_splits else {"train"}
    with archive.open("rb") as stream:
        archive_sha = file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        with ZipFile(stream) as dataset:
            paths = dataset.namelist()
            if len(paths) != len(set(paths)):
                raise ValueError("Duplicate ZIP member names")
            names, mapping, provenance = export_mapping(dataset, version)
            provenance.update(archive_sha256=archive_sha, format="YOLO11 detect")
            selected = None
            if approval:
                review = json.loads(approval.read_text(encoding="utf-8-sig"))
                if review["archive_sha256"] != archive_sha:
                    raise ValueError("Approval belongs to a different archive")
                approved = review["approved"]
                if not approved or len(approved) != len(set(approved)):
                    raise ValueError("Supply unique approved archive member paths")
                selected = set(approved)
            entries, pixels, groups = [], set(), set()
            for member in sorted(paths):
                path = PurePosixPath(member)
                if (len(path.parts) != 3 or path.parts[0] not in source_parts or
                        path.parts[1] != "images" or path.suffix.lower() not in SUFFIXES):
                    continue
                if selected is not None and member not in selected:
                    continue
                # RF export suffixes identify variants of the same original filename.
                group = re.split(r"\.rf\.", path.stem, maxsplit=1, flags=re.IGNORECASE)[0].casefold()
                entry = {"member": member, "group": group}
                entries.append(entry)
                try:
                    rgb, boxes, excluded = candidate(
                        dataset, member, names, mapping, allow_negative=all_splits
                    )
                except (KeyError, ValueError, OSError) as exc:
                    entry["rejected"] = str(exc)
                    continue
                fingerprint = pixel_digest(rgb)
                if selected is not None and (fingerprint in pixels or group in groups):
                    raise ValueError(f"Approved exact duplicate or filename-group variant: {member}")
                pixels.add(fingerprint)
                groups.add(group)
                name = f"roboflow-{len(entries):06d}"
                image, label = f"images/{name}.png", f"labels/{name}.txt"
                rgb.save(stage / image)
                (stage / label).write_text(
                    "".join(" ".join(map(str, box)) + "\n" for box in boxes), encoding="ascii")
                entry.update(image=image, label=label, pixel_sha256=fingerprint,
                             excluded_labels=dict(excluded), negative_candidate=not boxes)
                if selected is not None:
                    records.append(dict(image=image, label=label, series=group,
                                        source=ROBOFLOW, split=None if all_splits else "train",
                                        original_image=member, provenance=provenance))
            if selected is not None and selected != {row["original_image"] for row in records}:
                raise ValueError("Approval includes missing, rejected or excluded split members")
    group_counts = Counter(entry["group"] for entry in entries if "image" in entry)
    pixel_counts = Counter(entry["pixel_sha256"] for entry in entries if "image" in entry)
    for entry in entries:
        if "image" in entry:
            entry["filename_group_size"] = group_counts[entry["group"]]
            entry["exact_pixel_copies"] = pixel_counts[entry["pixel_sha256"]]
    audit = {**provenance, "source_classes": names, "entries": entries}
    (stage / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
