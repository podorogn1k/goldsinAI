"""Prepare a frame-separated research split for the audited Roboflow export."""
import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path, PurePosixPath
import re
import tempfile
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageOps

from .data import PUBLIC_PARTS, ROBOFLOW, inspect, materialize, public_report
from .roboflow import VERSION, candidate, export_mapping

ARCHIVE_SHA256 = "fe314dfb629fc507f6765da0c997ffa276fcdc7e384631ddf0e967feef1dd7f6"
# Contiguous holdouts have all four classes in the original, unaugmented exports.
HOLDS = {"val": (1688, 1810), "test": (2090, 2310)}
GUARD = 40
HASH_DISTANCE = 10
FRAME = re.compile(r"(\d+)_jpg\.rf\.[0-9a-f]+\.jpg")


def image_hash(image):
    thumbnail = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    low = cv2.dct(np.asarray(thumbnail, dtype=np.float32))[:8, :8].ravel()[1:]
    return int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")


def orientation_hashes(image):
    return {image_hash(rotation) for side in (image, ImageOps.mirror(image))
            for rotation in (side, side.transpose(Image.Transpose.ROTATE_90),
                             side.transpose(Image.Transpose.ROTATE_180),
                             side.transpose(Image.Transpose.ROTATE_270))}


def near(fingerprint, references):
    return bool(np.any(np.bitwise_count(references ^ np.uint64(fingerprint)) <= HASH_DISTANCE))


def collect_members(dataset):
    groups = defaultdict(list)
    for member in sorted(dataset.namelist()):
        path = PurePosixPath(member)
        if len(path.parts) != 3 or path.parts[1] != "images":
            continue
        match = FRAME.fullmatch(path.name)
        if not match:
            raise ValueError(f"Unexpected member filename: {member}")
        groups[int(match[1])].append(member)
    return groups


def prepare(archive, output):
    with archive.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    if checksum != ARCHIVE_SHA256:
        raise ValueError("The fixed intervals apply only to the audited Roboflow export")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as dataset, tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        _, mapping, provenance = export_mapping(dataset, VERSION)
        provenance.update(archive_sha256=checksum, format="YOLO11 detect")
        groups = collect_members(dataset)
        rows = []

        def append(number, split, member, image, boxes):
            image_path = stage / f"{number}.png"
            label_path = stage / f"{number}.txt"
            image.save(image_path)
            label_path.write_text("".join(" ".join(map(str, box)) + "\n" for box in boxes),
                                  encoding="ascii")
            rows.append(dict(image=str(image_path), label=str(label_path), split=split,
                             source=ROBOFLOW, series=f"frame-{number}",
                             original_image=member, provenance=provenance))

        hold_hashes = set()
        skipped = {"val": 0, "test": 0, "train": 0}
        for split, (start, stop) in HOLDS.items():
            earlier = np.array(sorted(hold_hashes), dtype=np.uint64)
            for number in range(start, stop + 1):
                original = next((name for name in groups.get(number, ())
                                 if name.startswith(("valid/", "test/"))), None)
                if original is None:
                    continue
                image, boxes = candidate(dataset, original, mapping)
                if near(image_hash(image), earlier):
                    skipped[split] += 1
                    continue
                append(number, split, original, image, boxes)
                hold_hashes.update(orientation_hashes(image))

        references = np.array(sorted(hold_hashes), dtype=np.uint64)
        for number, members in sorted(groups.items()):
            if any(start - GUARD <= number <= stop + GUARD for start, stop in HOLDS.values()):
                continue
            variants = [(member, *candidate(dataset, member, mapping)) for member in members]
            if any(near(image_hash(image), references) for _, image, _ in variants):
                skipped["train"] += 1
                continue
            # Prefer the source's unaugmented sample when one was exported.
            member, image, boxes = min(variants, key=lambda variant: variant[0].startswith("train/"))
            append(number, "train", member, image, boxes)

        inspect(rows, roboflow_only=True)
        report = public_report(rows, PUBLIC_PARTS)
        materialize(rows, output, separate_test=True)
    print(json.dumps({"splits": report, "near_exclusions": skipped,
                      "holdout_intervals": HOLDS, "guard_frames": GUARD,
                      "hash_distance": HASH_DISTANCE, "archive_sha256": checksum}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.out)


if __name__ == "__main__":
    main()
