import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from ml.data import assign_series, check_limits, inspect, labels, materialize, read_manifest
from ml.detector import Detector, HOUDAS_NAMES, NAMES, load_rgb
from ml.evaluate import average_precision, count_mae, operating_point, outcomes_for


class DetectorTests(unittest.TestCase):
    def test_houdas_checkpoint_keeps_public_ids(self):
        prediction = SimpleNamespace(boxes=SimpleNamespace(
            data=SimpleNamespace(cpu=lambda: SimpleNamespace(
                tolist=lambda: [[1, 2, 20, 25, 0.9, 3]]))))
        with patch("ml.detector.load_model") as load_model:
            load_model.return_value.names = HOUDAS_NAMES
            load_model.return_value.predict.return_value = [prediction]
            detector = Detector("weights.pt", "cpu", 0.45)
            result = detector.predict(Image.new("RGB", (40, 35)))
            self.assertEqual(load_model.return_value.predict.call_args.kwargs["classes"], [0, 1, 2, 3])
        self.assertEqual(result["detections"][0]["class_id"], 4)
        self.assertEqual(result["detections"][0]["class_name"], "orange")

    def test_contract(self):
        rows = [[-1, 0, 50, 30, 0.9, 2], [0, 0, 2, 2, 0.2, 3]]
        model = SimpleNamespace(names=NAMES)
        model.predict = lambda *a, **k: [SimpleNamespace(boxes=SimpleNamespace(
            data=SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: rows))))]
        with patch("ml.detector.load_model", return_value=model):
            detector = Detector("weights.pt", "cpu", 0.5)
        image = Image.new("RGB", (40, 35))
        result = detector.predict(image)
        self.assertEqual(result["image"], {"width": 40, "height": 35})
        self.assertEqual(result["detections"], [
            dict(class_id=3, class_name="pear", confidence=0.9, bbox_xyxy=[0, 0, 40, 30])
        ])
        json.dumps(result, allow_nan=False)
        rows.clear()
        self.assertEqual(detector.predict(image)["detections"], [])
        rows.append([0, 0, 2, 2, 0.9, 4])
        with self.assertRaises(ValueError):
            detector.predict(image)
        with self.assertRaises(ValueError):
            detector.predict(image.convert("L"))

    def test_decode_orientation_and_alpha(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Image.new("RGBA", (16, 24), (20, 40, 60, 0))
            exif = image.getexif()
            exif[274] = 6
            path = Path(tmp) / "rotated.png"
            image.save(path, exif=exif)
            result = load_rgb(path)
            self.assertEqual(result.size, (24, 16))
            self.assertEqual(result.getpixel((0, 0)), (255, 255, 255))

    def test_missing_weights_fail_before_model_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                Detector(Path(tmp) / "missing.pt", "cpu", 0.5)


class DataTests(unittest.TestCase):
    def test_invalid_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.txt"
            for row in ("4 .5 .5 .1 .1", "0 nan .5 .1 .1", "0 .9 .5 .9 .9",
                        "0 .5 .5 .1 0", "0 .5 .5 .1 .1\n0 .5 .5 .1 .1"):
                path.write_text(row)
                with self.assertRaises(ValueError):
                    labels(path)
            path.write_text("")
            self.assertEqual(labels(path), [])

    def test_series_and_minima(self):
        rows = []
        for series in range(4):
            rows.extend(dict(source="own", series=str(series), boxes=(
                [] if i < 10 else [(index, .5, .5, .2, .2) for index in NAMES]
            )) for i in range(50))
        assign_series(rows, 42, 100)
        self.assertEqual(check_limits(rows)["val"]["images"], 50)
        self.assertTrue(all(len({r["split"] for r in rows if r["series"] == str(group)}) == 1
                            for group in range(4)))

    def test_materialize_and_reject_leaks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for n in range(2):
                image, label = root / f"{n}.png", root / f"{n}.txt"
                Image.new("RGB", (16, 16), (n, 0, 0)).save(image)
                label.write_text("")
                rows.append(dict(image=str(image), label=str(label), source="own", series="same",
                                 split=("train", "val")[n]))
            with self.assertRaisesRegex(ValueError, "series"):
                inspect(rows)
            rows[1]["series"] = "different"
            Path(rows[1]["image"]).write_bytes(Path(rows[0]["image"]).read_bytes())
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                inspect(rows)
            Image.new("RGB", (16, 16), (1, 0, 0)).save(rows[1]["image"])
            inspect(rows)
            materialize(rows, root / "merged")
            copied = read_manifest(root / "merged" / "manifest.jsonl")
            inspect(copied)
            self.assertEqual(copied[1]["boxes"], [])


class MetricsTests(unittest.TestCase):
    def test_duplicate_predictions_and_negative_frames(self):
        truth = [0, 0, 10, 10]
        apple = dict(class_id=1, confidence=.9, bbox_xyxy=truth)
        frames = [([(1, truth)], [apple, {**apple, "confidence": .8}]), ([], [apple])]
        outcomes = outcomes_for(frames)
        scores = operating_point(outcomes, .5)
        self.assertEqual(scores["by_class"]["apple"]["precision"], 1 / 3)
        self.assertEqual(scores["macro_f1"], .125)
        self.assertEqual(count_mae(frames)["total"], 1)
        support, levels = outcomes["apple"]
        self.assertEqual(average_precision(levels[0], support), 1)
        self.assertIsNone(average_precision([], 0))


if __name__ == "__main__":
    unittest.main()
