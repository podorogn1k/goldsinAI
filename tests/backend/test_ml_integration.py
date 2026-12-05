"""Мост HTTP -> настоящий ML v2 Detector без загрузки Torch, весов и сети."""

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import detector as web_detector
from backend.app import create_app
from backend.config import PROJECT_ROOT, Settings
from ml import detector as ml_detector
from ml import target_detector


class ModelRows:
	def __init__(self, rows):
		self.rows = rows

	def cpu(self):
		return self

	def tolist(self):
		return self.rows


class LocalModelDouble:
	def __init__(self, names):
		self.names = names
		self.calls = []

	def predict(self, image, **kwargs):
		self.calls.append((image.copy(), kwargs))
		width, height = image.size
		rows = [
			[1.0, 1.0, width / 2, height / 2, 0.94, 0],
			[2.0, 2.0, width / 2, height / 2, 0.89, 1],
			[3.0, 3.0, width / 2, height / 2, 0.83, 2],
			[4.0, 4.0, width / 2, height / 2, 0.76, 3],
			[5.0, 5.0, width / 2, height / 2, 0.30, 0],
		]
		return [SimpleNamespace(boxes=SimpleNamespace(data=ModelRows(rows)))]


def test_web_uses_actual_ml_v2_detector_and_records_its_configuration(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
	checkpoint = tmp_path / "checkpoint.pt"
	checkpoint_bytes = b"local checkpoint stand-in for the bridge test"
	checkpoint.write_bytes(checkpoint_bytes)
	model = LocalModelDouble(dict(ml_detector.NAMES))
	loaded_paths = []

	def fake_load_model(weights_path):
		loaded_paths.append(Path(weights_path))
		return model

	monkeypatch.setattr(ml_detector, "load_model", fake_load_model)
	monkeypatch.setenv("GOLDSIN_WEIGHTS", str(checkpoint))
	monkeypatch.setenv("GOLDSIN_DATA_DIR", str(tmp_path / "storage"))
	monkeypatch.setenv("GOLDSIN_DEVICE", "cpu")
	monkeypatch.setenv("GOLDSIN_CONFIDENCE", "0.65")
	monkeypatch.setenv("GOLDSIN_DEMO", "1")
	settings = Settings.from_env()
	app = create_app(settings)

	source = Image.new("RGB", (80, 40), "green")
	exif = source.getexif()
	exif[274] = 6
	payload = io.BytesIO()
	source.save(payload, format="JPEG", exif=exif)

	with TestClient(app) as client:
		health = client.get("/api/health").json()
		assert health["detector"]["ready"] is True
		assert health["detector"]["mode"] == "local"
		response = client.post(
			"/api/analyze", files={"file": ("oriented.jpg", payload.getvalue(), "image/jpeg")}
		)
		assert response.is_success, response.text
		analysis = response.json()
		assert analysis["image"] == {"width": 40, "height": 80}
		assert analysis["counts"] == {"apple": 1, "banana": 1, "pear": 1, "orange": 1}
		assert analysis["total_objects"] == 4
		assert [(d["class_id"], d["class_name"]) for d in analysis["detections"]] == [
			(1, "apple"),
			(2, "banana"),
			(3, "pear"),
			(4, "orange"),
		]
		assert analysis["mode"] == "local"
		expected_metadata = {
			"mode": "local",
			"device": "cpu",
			"confidence_threshold": 0.65,
			"weights_name": checkpoint.name,
			"weights_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
			"adapter": "four-fruit-v1",
			"adapter_sha256": hashlib.sha256(
				Path(target_detector.__file__).read_text(encoding="utf-8").encode()
			).hexdigest(),
			"class_mapping": {
				"0": {"class_id": 1, "class_name": "apple"},
				"1": {"class_id": 2, "class_name": "banana"},
				"2": {"class_id": 3, "class_name": "pear"},
				"3": {"class_id": 4, "class_name": "orange"},
			},
		}
		assert analysis["detector"] == expected_metadata

		saved = client.post("/api/scenes", json={"analysis_id": analysis["id"]})
		assert saved.is_success, saved.text
		assert saved.json()["detector"] == expected_metadata
		exported = client.get("/api/export", params={"format": "json"}).json()["records"]
		assert exported[0]["mode"] == "local"
		assert exported[0]["detector"] == expected_metadata

	assert loaded_paths == [checkpoint.resolve()]
	assert len(model.calls) == 1
	image, kwargs = model.calls[0]
	assert image.mode == "RGB"
	assert image.size == (40, 80)
	assert kwargs == {
		"device": "cpu",
		"conf": 0.65,
		"imgsz": 640,
		"iou": 0.7,
		"max_det": 300,
		"agnostic_nms": False,
		"augment": False,
		"verbose": False,
	}


@pytest.mark.parametrize(
	"names",
	[
		{0: "apple", 1: "banana", 2: "orange", 3: "grape"},
		{**ml_detector.NAMES, 4: " Apple "},
		{"0": "apple", 1: "banana", 2: "pear", 3: "orange"},
		{0: "apple", 1: "banana", 2: "pear", 3: None},
	],
	ids=["missing-pear", "ambiguous-apple", "invalid-id", "invalid-name"],
)
def test_invalid_checkpoint_mapping_cannot_produce_mislabeled_fruits(
	tmp_path: Path, monkeypatch, names
):
	checkpoint = tmp_path / "other.pt"
	checkpoint.write_bytes(b"checkpoint stand-in")
	monkeypatch.setattr(ml_detector, "load_model", lambda path: LocalModelDouble(names))
	settings = Settings(data_dir=tmp_path / "storage", weights_path=checkpoint)
	with TestClient(create_app(settings)) as client:
		assert client.get("/api/health").json()["detector"]["ready"] is False
		payload = io.BytesIO()
		Image.new("RGB", (80, 40), "green").save(payload, "PNG")
		assert (
			client.post(
				"/api/analyze", files={"file": ("fruit.png", payload.getvalue(), "image/png")}
			).status_code
			== 503
		)
		assert client.get("/api/scenes").json()["total"] == 0


def test_extra_classes_are_hidden_and_target_ids_are_mapped_by_name(tmp_path, monkeypatch):
	names = {0: "BANANA", 1: "grape", 2: " Apple ", 3: "lemon", 4: "orange", 5: "pear"}
	rows = [
		[1.0, 2.0, 20.0, 25.0, 0.91, 0],
		[2.0, 2.0, 21.0, 25.0, 0.99, 1],
		[3.0, 2.0, 22.0, 25.0, 0.86, 2],
		[4.0, 2.0, 23.0, 25.0, 0.97, 3],
		[5.0, 2.0, 24.0, 25.0, 0.82, 4],
		[6.0, 2.0, 25.0, 25.0, 0.71, 5],
	]
	model = LocalModelDouble(names)
	calls = []

	def predict(image, **kwargs):
		calls.append(kwargs)
		return [SimpleNamespace(boxes=SimpleNamespace(data=ModelRows(rows)))]

	model.predict = predict
	monkeypatch.setattr(ml_detector, "load_model", lambda path: model)
	checkpoint = tmp_path / "six-classes.pt"
	checkpoint.write_bytes(b"checkpoint stand-in")
	settings = Settings(data_dir=tmp_path / "storage", weights_path=checkpoint)
	payload = io.BytesIO()
	Image.new("RGB", (80, 40), "green").save(payload, "PNG")
	with TestClient(create_app(settings)) as client:
		assert client.get("/api/health").json()["detector"]["ready"] is True
		response = client.post(
			"/api/analyze", files={"file": ("fruit.png", payload.getvalue(), "image/png")}
		)
		assert response.is_success, response.text
		scene = response.json()
		assert scene["counts"] == {"apple": 1, "banana": 1, "pear": 1, "orange": 1}
		expected = [
			{
				"class_id": external_id,
				"class_name": name,
				"confidence": rows[index][4],
				"bbox_xyxy": rows[index][:4],
			}
			for index, external_id, name in [
				(0, 2, "banana"),
				(2, 1, "apple"),
				(4, 4, "orange"),
				(5, 3, "pear"),
			]
		]
		assert scene["detections"] == expected
		saved = client.post("/api/scenes", json={"analysis_id": scene["id"]}).json()
		assert saved["detections"] == expected
		exported = client.get("/api/export").json()["records"][0]
		assert exported["detections"] == expected
		assert exported["detector"]["class_mapping"]["0"] == {"class_id": 2, "class_name": "banana"}
	assert "classes" not in calls[0]
	assert calls[0]["conf"] == settings.confidence_threshold == 0.25
	assert calls[0]["iou"] == 0.7
	assert calls[0]["max_det"] == 300


@pytest.mark.parametrize("only_extra", [False, True])
def test_ten_class_model_counts_all_targets_or_returns_empty_for_only_extras(
	tmp_path, monkeypatch, only_extra
):
	names = [
		"apple",
		"banana",
		"pear",
		"orange",
		"grape",
		"lemon",
		"peach",
		"strawberry",
		"tomato",
		"watermelon",
	]
	rows = [
		[1.0, 1.0, 20.0, 25.0, 0.9, index]
		for index in range(10)
		for _ in range(12 if index < 4 else 1)
		if not only_extra or index >= 4
	]
	model = SimpleNamespace(
		names=names,
		predict=lambda image, **kwargs: [
			SimpleNamespace(boxes=SimpleNamespace(data=ModelRows(rows)))
		],
	)
	monkeypatch.setattr(ml_detector, "load_model", lambda path: model)
	checkpoint = tmp_path / "ten-classes.pt"
	checkpoint.write_bytes(b"checkpoint stand-in")
	payload = io.BytesIO()
	Image.new("RGB", (80, 40), "green").save(payload, "PNG")
	with TestClient(
		create_app(Settings(data_dir=tmp_path / "storage", weights_path=checkpoint))
	) as client:
		response = client.post(
			"/api/analyze", files={"file": ("fruit.png", payload.getvalue(), "image/png")}
		)
		assert response.is_success, response.text
		scene = response.json()
		assert scene["total_objects"] == (0 if only_extra else 48)
		assert scene["counts"] == dict.fromkeys(
			("apple", "banana", "pear", "orange"), 0 if only_extra else 12
		)


def test_default_model_settings_match_new_four_class_release(monkeypatch: pytest.MonkeyPatch):
	for name in ("GOLDSIN_WEIGHTS", "GOLDSIN_CONFIDENCE"):
		monkeypatch.delenv(name, raising=False)
	release = json.loads(
		(PROJECT_ROOT / "configs" / "ml" / "release.json").read_text(encoding="utf-8")
	)
	settings = Settings.from_env()
	assert release["tag"] == "ml-houdas-v1-four-class-yolo11s-preview"
	assert (
		settings.weights_path
		== (PROJECT_ROOT / ".model-artifacts" / release["tag"] / "best.pt").resolve()
	)
	assert settings.confidence_threshold == 0.25


@pytest.mark.parametrize("threshold", [0.0, -0.01, 1.01, float("nan"), float("inf"), -float("inf")])
def test_invalid_confidence_cannot_reach_the_detector(tmp_path: Path, threshold: float):
	with pytest.raises(ValueError):
		Settings(
			data_dir=tmp_path / "storage",
			weights_path=tmp_path / "missing.pt",
			confidence_threshold=threshold,
		)


@pytest.mark.parametrize("threshold", [0.0001, 0.45, 1.0])
def test_positive_confidence_boundaries_are_accepted(tmp_path: Path, threshold: float):
	settings = Settings(
		data_dir=tmp_path / "storage",
		weights_path=tmp_path / "missing.pt",
		confidence_threshold=threshold,
	)
	assert settings.confidence_threshold == threshold


@pytest.mark.parametrize("value", ["0", "nan"])
def test_invalid_confidence_environment_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str):
	monkeypatch.setenv("GOLDSIN_CONFIDENCE", value)
	with pytest.raises(ValueError):
		Settings.from_env()


@pytest.mark.parametrize(
	"case", ["valid", "corrupt-weights", "corrupt-frozen", "wrong-threshold", "wrong-image-size"]
)
def test_pinned_release_is_verified_before_loading_the_model(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
):
	release_dir = tmp_path / "ml-yolo11s-roboflow-v2-test-01"
	release_dir.mkdir()
	weights = release_dir / "best.pt"
	frozen = release_dir / "frozen.json"
	weights.write_bytes(b"checkpoint stand-in for pinned release validation")
	frozen.write_text(
		json.dumps(
			{
				"threshold": 0.65,
				"weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
				"image_size": 320 if case == "wrong-image-size" else 640,
				"nms_iou": 0.7,
				"max_det": 300,
			}
		),
		encoding="utf-8",
	)
	pin = tmp_path / "release.json"
	pin.write_text(
		json.dumps(
			{
				"tag": release_dir.name,
				"sha256": {
					path.name: hashlib.sha256(path.read_bytes()).hexdigest()
					for path in (weights, frozen)
				},
			}
		),
		encoding="utf-8",
	)
	monkeypatch.setattr(web_detector, "MODEL_RELEASE_DIR", release_dir)
	monkeypatch.setattr(web_detector, "PIN", pin)

	if case == "corrupt-weights":
		weights.write_bytes(weights.read_bytes() + b"changed")
	elif case == "corrupt-frozen":
		# JSON и порог остаются корректными, но байты больше не соответствуют пину.
		frozen.write_bytes(frozen.read_bytes() + b"\n")

	settings = Settings(
		data_dir=tmp_path / "storage",
		weights_path=weights,
		confidence_threshold=0.45 if case == "wrong-threshold" else 0.65,
	)
	if case == "valid":
		web_detector.verify_pinned_model(settings)
	else:
		with pytest.raises(ValueError):
			web_detector.verify_pinned_model(settings)

	model = LocalModelDouble(dict(ml_detector.NAMES))
	loaded_paths = []

	def fake_load_model(weights_path):
		loaded_paths.append(Path(weights_path))
		return model

	monkeypatch.setattr(ml_detector, "load_model", fake_load_model)
	payload = io.BytesIO()
	Image.new("RGB", (80, 40), "green").save(payload, format="PNG")
	with TestClient(create_app(settings)) as client:
		health = client.get("/api/health").json()["detector"]
		assert health["ready"] is (case == "valid")
		assert health["mode"] == "local"
		response = client.post(
			"/api/analyze", files={"file": ("fruit.png", payload.getvalue(), "image/png")}
		)
		if case == "valid":
			assert response.is_success, response.text
			assert response.json()["total_objects"] == 4
			assert loaded_paths == [weights.resolve()]
		else:
			assert response.status_code == 503
			assert response.json()["error"]["code"] == "detector_unavailable"
			assert loaded_paths == []
			assert model.calls == []
			assert client.get("/api/export").json()["records"] == []
