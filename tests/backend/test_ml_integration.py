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
		{**ml_detector.NAMES, 4: "grape"},
		{0: "banana", 1: "apple", 2: "pear", 3: "orange"},
	],
	ids=["extra-class", "wrong-class-ids"],
)
def test_incompatible_checkpoint_cannot_expand_or_remap_web_classes(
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


def test_default_model_settings_match_committed_v2_release(monkeypatch: pytest.MonkeyPatch):
	for name in ("GOLDSIN_WEIGHTS", "GOLDSIN_CONFIDENCE"):
		monkeypatch.delenv(name, raising=False)
	release = json.loads(
		(PROJECT_ROOT / "configs" / "ml" / "release.json").read_text(encoding="utf-8")
	)
	settings = Settings.from_env()
	assert release["tag"] == "ml-yolo11s-roboflow-v2-test-01"
	assert (
		settings.weights_path
		== (PROJECT_ROOT / ".model-artifacts" / release["tag"] / "best.pt").resolve()
	)
	assert settings.confidence_threshold == 0.65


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
	"case", ["valid", "corrupt-weights", "corrupt-frozen", "wrong-threshold", "wrong-detector"]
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
				"detector_sha256": (
					"0" * 64
					if case == "wrong-detector"
					else hashlib.sha256(
						Path(ml_detector.__file__).read_text(encoding="utf-8").encode()
					).hexdigest()
				),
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
