from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

from PIL import Image

from ml.compare import compare
from ml.data import inspect, materialize, read_manifest
from ml.roboflow import PROJECT, export_mapping


class FruitsImportTests(unittest.TestCase):
    def test_requires_exact_project(self):
        with ZipFile(io.BytesIO(), "w") as export:
            export.writestr("data.yaml", json.dumps({
                "names": ["apple", "banana", "orange", "pear"],
                "roboflow": {"workspace": "another-workspace", "project": "572_fruits_vegetables",
                             "version": 1, "license": "MIT", "url": f"{PROJECT}/dataset/1"},
            }))
            with self.assertRaisesRegex(ValueError, "ML DataTrain"):
                export_mapping(export, 1)

    def test_review_and_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "fruits.zip"
            first = "train/images/photo_jpg.rf.aaa.png"
            second = "train/images/photo_jpg.rf.bbb.png"
            invalid = "train/images/invalid.png"
            duplicate = "train/images/copy.png"
            non_target = "train/images/tomato.png"
            with ZipFile(archive, "w") as export:
                export.writestr("data.yaml", json.dumps({
                    "names": ["Tomato", "PEAR", "Apple", "Banana", "oren", "Orange"], "nc": 6,
                    "roboflow": {"workspace": "ml-datatrain", "project": "572_fruits_vegetables",
                                 "version": 1, "license": "MIT", "url": f"{PROJECT}/dataset/1"},
                }))
                fixtures = ((first, "red"), (second, "blue"), (duplicate, "red"), (invalid, "green"),
                            (non_target, "black"), ("valid/images/held-out.png", "white"))
                for member, color in fixtures:
                    image = io.BytesIO()
                    Image.new("RGB", (16, 16), color).save(image, format="PNG")
                    export.writestr(member, image.getvalue())
                    boxes = {invalid: "9 0.5 0.5 0.4 0.4", non_target: "0 0.5 0.5 0.4 0.4"}
                    mixed = "5 0.5 0.5 0.4 0.4\n0 0.2 0.2 0.1 0.1\n4 0.7 0.7 0.1 0.1"
                    export.writestr(member.replace("/images/", "/labels/")[:-4] + ".txt",
                                    boxes.get(member, mixed))
            command = [sys.executable, "-B", "-m", "ml.download", "roboflow-fruits",
                       "--version", "1", "--archive", str(archive)]
            review_dir = root / "review"
            subprocess.run([*command, "--out", str(review_dir)], check=True, capture_output=True)
            self.assertFalse((review_dir / "manifest.jsonl").exists())
            audit = json.loads((review_dir / "audit.json").read_text())
            entries = {entry["member"]: entry for entry in audit["entries"]}
            self.assertEqual(set(entries), {first, second, invalid, duplicate, non_target})
            self.assertIn("rejected", entries[invalid])
            self.assertIn("No target boxes", entries[non_target]["rejected"])
            self.assertEqual(entries[first]["excluded_labels"], {"tomato": 1, "oren": 1})
            self.assertEqual(entries[first]["filename_group_size"], 2)
            self.assertEqual(entries[first]["exact_pixel_copies"], 2)

            approved = root / "approved.json"
            output = root / "imported"
            approval_run = [*command, "--out", str(output), "--approved", str(approved)]
            checksum = sha256(archive.read_bytes()).hexdigest()
            rejected = ((checksum, [first, second], "duplicate"),
                        (checksum, [first, duplicate], "duplicate"),
                        (checksum, [first, invalid], "rejected"),
                        ("different", [first], "different archive"))
            for archive_hash, members, expected in rejected:
                approved.write_text(json.dumps({"archive_sha256": archive_hash, "approved": members}))
                result = subprocess.run(approval_run, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(expected, result.stderr)
                self.assertFalse(output.exists())

            approved.write_text(json.dumps({"archive_sha256": checksum, "approved": [first]}))
            subprocess.run(approval_run, check=True, capture_output=True)
            rows = read_manifest(output / "manifest.jsonl")
            inspect(rows)
            self.assertEqual(rows[0]["boxes"], [(3, 0.5, 0.5, 0.4, 0.4)])
            self.assertEqual(rows[0]["split"], "train")
            self.assertEqual(rows[0]["original_image"], first)
            materialize(rows, root / "merged")
            merged = read_manifest(root / "merged" / "manifest.jsonl")
            self.assertEqual(merged[0]["provenance"]["archive_sha256"], checksum)


class ComparisonTests(unittest.TestCase):
    def test_same_validation_and_frozen_winner(self):
        baseline = dict(split="val", validation_samples=[{"image": "image", "label": "label"}],
                        settings={"threshold": 0.25, "weights_sha256": "n", "device": "cpu"},
                        map50=0.8, map50_95=0.6, by_class={"pear": {"f1": 0.7}},
                        macro_f1=0.7, count_mae={"total": 0.5}, speed={"mean_ms": 10})
        candidate = deepcopy(baseline)
        candidate["settings"].update(threshold=0.40, weights_sha256="s")
        reports = {"yolo11n": baseline, "yolo11s": candidate}
        self.assertEqual(compare(reports)["selected_model"], "yolo11n")
        candidate["macro_f1"] = 0.76
        comparison = compare(reports)
        self.assertEqual(comparison["selected_model"], "yolo11s")
        self.assertEqual(comparison["settings"]["threshold"], 0.40)
        self.assertEqual(comparison["models"]["yolo11n"]["by_class"]["pear"]["f1"], 0.7)
        candidate["validation_samples"][0]["label"] = "different"
        with self.assertRaisesRegex(ValueError, "samples differ"):
            compare(reports)
        candidate["split"] = "organizer"
        with self.assertRaisesRegex(ValueError, "own validation"):
            compare(reports)
