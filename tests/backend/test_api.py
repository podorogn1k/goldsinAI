"""Интеграционные проверки API без реальных весов, обучения и сетевых запросов."""

from __future__ import annotations

import copy
import csv
import io
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import create_app
from backend.config import Settings
from backend.storage import SceneStore


class RecordingDetector:
	def __init__(self, build_result: Callable | None = None):
		self.images: list[Image.Image] = []
		self.build_result = build_result or detection_result

	def predict(self, image: Image.Image) -> dict:
		self.images.append(image.copy())
		return self.build_result(image)


def detection_result(image: Image.Image) -> dict:
	return {
		"image": {"width": image.width, "height": image.height},
		"detections": [
			{
				"class_id": 1,
				"class_name": "apple",
				"confidence": 0.91,
				"bbox_xyxy": [2.0, 3.0, 20.0, 25.0],
			},
			{
				"class_id": 1,
				"class_name": "apple",
				"confidence": 0.79,
				"bbox_xyxy": [25.0, 5.0, 45.0, 30.0],
			},
			{
				"class_id": 2,
				"class_name": "banana",
				"confidence": 0.88,
				"bbox_xyxy": [50.0, 4.0, 75.0, 35.0],
			},
		],
	}


def empty_result(image: Image.Image) -> dict:
	return {
		"image": {"width": image.width, "height": image.height},
		"detections": [],
	}


def image_bytes(
	*,
	format: str = "PNG",
	size: tuple[int, int] = (80, 40),
	mode: str = "RGB",
	orientation: int | None = None,
) -> bytes:
	image = Image.new(mode, size, (50, 180, 90, 0) if mode == "RGBA" else (50, 180, 90))
	output = io.BytesIO()
	kwargs = {}
	if orientation is not None:
		exif = image.getexif()
		exif[274] = orientation
		kwargs["exif"] = exif
	image.save(output, format=format, **kwargs)
	return output.getvalue()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
	return Settings(data_dir=tmp_path / "storage", weights_path=tmp_path / "missing.pt")


@pytest.fixture
def detector() -> RecordingDetector:
	return RecordingDetector()


@pytest.fixture
def client(settings: Settings, detector: RecordingDetector):
	with TestClient(create_app(settings, detector=detector)) as active_client:
		yield active_client


def analyze(client: TestClient, filename: str = "фрукты.png") -> dict:
	response = client.post("/api/analyze", files={"file": (filename, image_bytes(), "image/png")})
	assert response.is_success, response.text
	return response.json()


def save(client: TestClient, analysis: dict) -> dict:
	response = client.post("/api/scenes", json={"analysis_id": analysis["id"]})
	assert response.is_success, response.text
	return response.json()


def assert_error(response, status: int) -> None:
	assert response.status_code == status, response.text
	error = response.json()["error"]
	assert isinstance(error["code"], str) and error["code"]
	assert isinstance(error["message"], str) and error["message"]


def test_nutrition_catalog_is_local_and_identifies_usda_records(client: TestClient):
	response = client.get("/api/nutrition")
	assert response.status_code == 200
	catalog = response.json()
	assert catalog["mass_basis"] == "edible_portion"
	assert {
		name: (food["fdc_id"], food["kcal_per_100g"]) for name, food in catalog["foods"].items()
	} == {
		"apple": (171688, 52),
		"banana": (173944, 89),
		"pear": (169118, 57),
		"orange": (169097, 47),
	}
	assert all(str(food["fdc_id"]) in food["source_url"] for food in catalog["foods"].values())


def test_calories_use_total_category_mass_and_survive_restart(settings: Settings):
	with TestClient(create_app(settings, detector=RecordingDetector())) as client:
		analysis = analyze(client)
		assert analysis["nutrition"] is None
		response = client.post(
			"/api/scenes",
			json={"analysis_id": analysis["id"], "masses_g": {"apple": 200, "banana": 150}},
		)
		assert response.is_success, response.text
		scene = response.json()
		nutrition = scene["nutrition"]
		# Два яблока суммарной массой 200 г дают 104 ккал, а не 208.
		assert scene["counts"]["apple"] == 2
		assert nutrition["items"]["apple"]["kcal"] == 104
		assert nutrition["items"]["banana"]["kcal"] == 133.5
		assert nutrition["total_kcal"] == 237.5
		assert nutrition["complete"] is True
		assert nutrition["missing_classes"] == []
		assert nutrition["items"]["apple"]["fdc_id"] == 171688
		assert scene["detections"] == analysis["detections"]
		assert save(client, analysis)["nutrition"] == nutrition

	with TestClient(create_app(settings, detector=RecordingDetector())) as restarted:
		assert restarted.get(f'/api/scenes/{scene["id"]}').json()["nutrition"] == nutrition
		assert restarted.get("/api/scenes").json()["items"][0]["nutrition"] == nutrition


def test_partial_calories_do_not_treat_missing_mass_as_zero(client: TestClient):
	analysis = analyze(client)
	scene = client.post(
		"/api/scenes", json={"analysis_id": analysis["id"], "masses_g": {"apple": 200}}
	).json()
	assert scene["nutrition"]["total_kcal"] == 104
	assert scene["nutrition"]["complete"] is False
	assert scene["nutrition"]["missing_classes"] == ["banana"]
	assert "banana" not in scene["nutrition"]["items"]


def test_saved_calories_can_be_updated_or_cleared_without_rerunning_detection(
	client: TestClient, detector: RecordingDetector
):
	analysis = analyze(client)
	scene = save(client, analysis)
	updated = client.post(
		"/api/scenes",
		json={"analysis_id": scene["id"], "masses_g": {"apple": 250, "banana": 150}},
	).json()
	assert updated["nutrition"]["total_kcal"] == 263.5
	assert updated["saved_at"] == scene["saved_at"]
	assert updated["counts"] == scene["counts"]
	assert updated["detections"] == scene["detections"]
	assert len(detector.images) == 1
	cleared = client.post("/api/scenes", json={"analysis_id": scene["id"], "masses_g": {}}).json()
	assert cleared["nutrition"] is None
	assert cleared["saved_at"] == scene["saved_at"]
	assert client.get("/api/scenes").json()["total"] == 1


@pytest.mark.parametrize(
	("masses", "expected"),
	[
		({"apple": 0, "banana": 0.5}, 0.4),
		({"apple": 100000, "banana": 0}, 52000),
	],
)
def test_zero_mass_and_rounding_are_explicit(client: TestClient, masses: dict, expected: float):
	analysis = analyze(client)
	scene = client.post(
		"/api/scenes",
		json={
			"analysis_id": analysis["id"],
			"masses_g": masses,
		},
	).json()
	assert scene["nutrition"]["complete"] is True
	assert scene["nutrition"]["total_kcal"] == expected


@pytest.mark.parametrize("masses", [{"pear": 100}, {"orange": 0}, {"apple": 200, "pear": 100}])
def test_undetected_category_mass_cannot_replace_saved_calories(client: TestClient, masses: dict):
	analysis = analyze(client)
	saved = client.post(
		"/api/scenes", json={"analysis_id": analysis["id"], "masses_g": {"apple": 200}}
	).json()
	response = client.post("/api/scenes", json={"analysis_id": analysis["id"], "masses_g": masses})
	assert_error(response, 422)
	assert response.json()["error"]["code"] == "undetected_category"
	assert client.get(f'/api/scenes/{saved["id"]}').json() == saved


@pytest.mark.parametrize(
	"masses",
	[
		{"apple": -1},
		{"apple": 100000.1},
		{"apple": 0.01},
		{"apple": "200"},
		{"apple": True},
		{"apple": None},
		{"bread": 100},
		{"apple": float("inf")},
		{"apple": float("nan")},
	],
)
def test_invalid_masses_are_rejected_without_saving(client: TestClient, masses: dict):
	import json

	analysis = analyze(client)
	response = client.post(
		"/api/scenes",
		content=json.dumps({"analysis_id": analysis["id"], "masses_g": masses}),
		headers={"Content-Type": "application/json"},
	)
	assert_error(response, 422)
	assert client.get("/api/scenes").json()["total"] == 0


def test_calorie_snapshot_and_export_keep_original_reference(client: TestClient, monkeypatch):
	from backend.nutrition import FOODS

	analysis = analyze(client)
	scene = client.post(
		"/api/scenes",
		json={"analysis_id": analysis["id"], "masses_g": {"apple": 200, "banana": 150}},
	).json()
	monkeypatch.setitem(FOODS, "apple", {**FOODS["apple"], "kcal_per_100g": 999})
	exported = client.get("/api/export", params={"format": "json", "ids": scene["id"]}).json()
	assert exported["records"][0]["nutrition"] == scene["nutrition"]
	assert exported["records"][0]["nutrition"]["items"]["apple"]["kcal_per_100g"] == 52
	response = client.get("/api/export", params={"format": "csv", "ids": scene["id"]})
	rows = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
	assert len(rows) == 3
	for row in rows:
		assert float(row["apple_mass_g"]) == 200
		assert float(row["apple_kcal"]) == 104
		assert float(row["total_kcal"]) == 237.5
		assert row["pear_mass_g"] == ""
		assert row["nutrition_complete"] == "True"


def test_old_scene_without_nutrition_remains_readable(client: TestClient, settings: Settings):
	analysis = analyze(client)
	legacy = dict(analysis)
	del legacy["nutrition"]
	legacy["id"] = str(uuid4())
	SceneStore(settings.data_dir).insert(legacy)
	scene = save(client, legacy)
	assert scene["nutrition"] is None
	assert client.get(f'/api/scenes/{scene["id"]}').json()["nutrition"] is None
	response = client.get("/api/export", params={"format": "csv", "ids": scene["id"]})
	rows = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
	assert rows[0]["total_kcal"] == ""


def test_analyze_save_and_history_survive_restart(settings: Settings):
	with TestClient(create_app(settings, detector=RecordingDetector())) as client:
		analysis = analyze(client)
		UUID(analysis["id"])
		assert analysis["image"] == {"width": 80, "height": 40}
		assert analysis["counts"] == {"apple": 2, "banana": 1, "pear": 0, "orange": 0}
		assert analysis["total_objects"] == 3
		assert analysis["saved"] is False
		assert analysis["saved_at"] is None
		assert analysis["duration_ms"] >= 0
		assert analysis["mode"] == "local"
		assert client.get("/api/scenes").json()["total"] == 0
		assert_error(client.get(f'/api/scenes/{analysis["id"]}'), 404)

		image_response = client.get(analysis["image_url"])
		assert image_response.status_code == 200
		assert image_response.headers["content-type"].startswith("image/png")
		with Image.open(io.BytesIO(image_response.content)) as normalized:
			assert normalized.size == (80, 40)
			assert normalized.mode == "RGB"

		scene = save(client, analysis)
		assert scene["id"] == analysis["id"]
		assert scene["saved"] is True
		assert scene["saved_at"]
		assert scene["detections"] == analysis["detections"]
		assert scene["counts"] == analysis["counts"]
		repeated_save = save(client, analysis)
		assert repeated_save["saved_at"] == scene["saved_at"]
		assert client.get("/api/scenes").json()["total"] == 1

	# Новый экземпляр приложения проверяет сохранность данных, а не состояние в памяти.
	with TestClient(create_app(settings, detector=RecordingDetector())) as restarted:
		history = restarted.get("/api/scenes").json()
		assert history["total"] == 1
		assert history["items"][0]["id"] == scene["id"]
		persisted = restarted.get(f'/api/scenes/{scene["id"]}').json()
		assert persisted["counts"] == scene["counts"]
		assert persisted["detections"] == scene["detections"]
		assert persisted["filename"] == "фрукты.png"
		assert restarted.get(persisted["image_url"]).content == image_response.content


def test_saving_does_not_accept_client_replacement_predictions(client: TestClient):
	analysis = analyze(client)
	response = client.post(
		"/api/scenes",
		json={
			"analysis_id": analysis["id"],
			"counts": {"apple": 999},
			"detections": [],
		},
	)
	# При отклонении или игнорировании лишних полей предсказания остаются серверными.
	if response.status_code == 422:
		scene = save(client, analysis)
	else:
		assert response.is_success, response.text
		scene = response.json()
	assert scene["counts"] == analysis["counts"]
	assert scene["detections"] == analysis["detections"]


def test_json_export_selects_saved_records_and_excludes_unsaved(client: TestClient):
	first = save(client, analyze(client, "first.png"))
	second = save(client, analyze(client, "second.png"))
	analyze(client, "not-saved.png")

	response = client.get("/api/export", params={"format": "json", "ids": first["id"]})
	assert response.status_code == 200
	assert "attachment" in response.headers["content-disposition"]
	exported = response.json()
	assert exported["schema_version"] == 1
	assert exported["exported_at"]
	assert [record["id"] for record in exported["records"]] == [first["id"]]
	assert exported["records"][0]["detections"] == first["detections"]

	all_records = client.get("/api/export", params={"format": "json"}).json()["records"]
	assert {record["id"] for record in all_records} == {first["id"], second["id"]}
	selected = client.get(
		"/api/export", params={"format": "json", "ids": f'{first["id"]},{second["id"]}'}
	).json()["records"]
	assert {record["id"] for record in selected} == {first["id"], second["id"]}


def test_csv_export_preserves_counts_boxes_and_unicode(client: TestClient):
	scene = save(client, analyze(client))
	response = client.get("/api/export", params={"format": "csv", "ids": scene["id"]})
	assert response.status_code == 200
	assert response.content.startswith(b"\xef\xbb\xbf")
	rows = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
	assert len(rows) == len(scene["detections"])
	assert {row["scene_id"] for row in rows} == {scene["id"]}
	assert {row["filename"] for row in rows} == {"фрукты.png"}
	for row, detection in zip(rows, scene["detections"], strict=True):
		assert [int(row[name]) for name in ("apple", "banana", "pear", "orange")] == [2, 1, 0, 0]
		assert row["class_name"] == detection["class_name"]
		assert float(row["confidence"]) == detection["confidence"]
		assert [float(row[key]) for key in ("x_min", "y_min", "x_max", "y_max")] == detection[
			"bbox_xyxy"
		]


def test_empty_detection_is_a_valid_saved_scene_and_csv_row(settings: Settings):
	with TestClient(create_app(settings, detector=RecordingDetector(empty_result))) as client:
		scene = save(client, analyze(client))
		assert scene["detections"] == []
		assert scene["counts"] == {"apple": 0, "banana": 0, "pear": 0, "orange": 0}
		assert scene["total_objects"] == 0
		assert_error(
			client.post(
				"/api/scenes", json={"analysis_id": scene["id"], "masses_g": {"apple": 100}}
			),
			422,
		)
		response = client.get("/api/export", params={"format": "csv"})
		rows = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
		assert len(rows) == 1
		assert rows[0]["scene_id"] == scene["id"]
		assert rows[0]["class_name"] == ""
		assert [int(rows[0][name]) for name in ("apple", "banana", "pear", "orange")] == [
			0,
			0,
			0,
			0,
		]


def test_history_pagination_does_not_repeat_or_lose_records(client: TestClient):
	expected_ids = {save(client, analyze(client, f"scene-{i}.png"))["id"] for i in range(3)}
	first = client.get("/api/scenes", params={"limit": 2, "offset": 0}).json()
	second = client.get("/api/scenes", params={"limit": 2, "offset": 2}).json()
	assert first["total"] == second["total"] == 3
	assert len(first["items"]) == 2
	assert len(second["items"]) == 1
	actual_ids = [record["id"] for page in (first, second) for record in page["items"]]
	assert len(set(actual_ids)) == 3
	assert set(actual_ids) == expected_ids


def test_missing_model_is_reported_in_health_and_not_a_successful_empty_result(settings: Settings):
	with TestClient(create_app(settings)) as client:
		health = client.get("/api/health").json()
		assert health["status"] == "ok"
		assert health["detector"]["ready"] is False
		assert health["detector"]["mode"] == "local"
		assert health["detector"]["message"]
		assert health["limits"]["max_upload_bytes"] == settings.max_upload_bytes
		assert health["limits"]["max_image_pixels"] == settings.max_image_pixels
		response = client.post(
			"/api/analyze", files={"file": ("fruit.png", image_bytes(), "image/png")}
		)
		assert_error(response, 503)
		assert client.get("/api/scenes").json()["total"] == 0


@pytest.mark.parametrize(
	("payload", "filename", "mime", "status"),
	[
		(b"not an image", "broken.png", "image/png", 400),
		(b"", "empty.png", "image/png", 400),
		(image_bytes(format="GIF"), "unsupported.gif", "image/gif", 415),
	],
	ids=["corrupt", "empty", "unsupported-format"],
)
def test_invalid_uploads_are_rejected_without_calling_detector(
	client: TestClient,
	detector: RecordingDetector,
	payload: bytes,
	filename: str,
	mime: str,
	status: int,
):
	response = client.post("/api/analyze", files={"file": (filename, payload, mime)})
	assert_error(response, status)
	assert detector.images == []


@pytest.mark.parametrize("limit", ["bytes", "pixels"])
def test_upload_limits_are_enforced_before_inference(tmp_path: Path, limit: str):
	options = {"max_upload_bytes": 10} if limit == "bytes" else {"max_image_pixels": 100}
	settings = Settings(
		data_dir=tmp_path / "storage", weights_path=tmp_path / "missing.pt", **options
	)
	detector = RecordingDetector()
	with TestClient(create_app(settings, detector=detector)) as client:
		response = client.post(
			"/api/analyze", files={"file": ("large.png", image_bytes(), "image/png")}
		)
		assert_error(response, 413)
		assert detector.images == []


@pytest.mark.parametrize(
	("payload", "mime", "expected_size"),
	[
		(image_bytes(format="JPEG", orientation=6), "image/jpeg", (40, 80)),
		(image_bytes(mode="RGBA"), "image/png", (80, 40)),
	],
	ids=["exif-rotation", "rgba-to-rgb"],
)
def test_detector_and_saved_image_use_same_oriented_rgb_coordinates(
	settings: Settings, payload: bytes, mime: str, expected_size: tuple[int, int]
):
	detector = RecordingDetector(empty_result)
	with TestClient(create_app(settings, detector=detector)) as client:
		response = client.post("/api/analyze", files={"file": ("image", payload, mime)})
		assert response.is_success, response.text
		scene = response.json()
		assert detector.images[0].mode == "RGB"
		assert detector.images[0].size == expected_size
		assert scene["image"] == {"width": expected_size[0], "height": expected_size[1]}
		with Image.open(io.BytesIO(client.get(scene["image_url"]).content)) as stored:
			assert stored.size == expected_size
			assert stored.mode == "RGB"


@pytest.mark.parametrize(
	"damage",
	[
		lambda r: r["image"].update(width=999),
		lambda r: r["detections"][0].update(class_id=99),
		lambda r: r["detections"][0].update(class_name="pear"),
		lambda r: r["detections"][0].update(confidence=float("nan")),
		lambda r: r["detections"][0].update(confidence=1.1),
		lambda r: r["detections"][0].update(bbox_xyxy=[-1.0, 3.0, 20.0, 25.0]),
		lambda r: r["detections"][0].update(bbox_xyxy=[2.0, 3.0, 81.0, 25.0]),
		lambda r: r["detections"][0].update(bbox_xyxy=[20.0, 3.0, 2.0, 25.0]),
		lambda r: r["detections"][0].update(bbox_xyxy=[2.0, 3.0, float("nan"), 25.0]),
	],
	ids=[
		"wrong-size",
		"unknown-class",
		"class-mismatch",
		"nan-confidence",
		"confidence-range",
		"negative-box",
		"outside-box",
		"reversed-box",
		"nan-box",
	],
)
def test_invalid_model_output_is_rejected_instead_of_stored(settings: Settings, damage: Callable):
	def malformed(image):
		result = copy.deepcopy(detection_result(image))
		damage(result)
		return result

	with TestClient(create_app(settings, detector=RecordingDetector(malformed))) as client:
		response = client.post(
			"/api/analyze", files={"file": ("fruit.png", image_bytes(), "image/png")}
		)
		assert_error(response, 502)
		assert client.get("/api/scenes").json()["total"] == 0


@pytest.mark.parametrize(
	"url",
	["/api/scenes?limit=0", "/api/scenes?offset=-1", "/api/export?format=xml"],
)
def test_invalid_query_parameters_return_structured_validation_error(client: TestClient, url: str):
	assert_error(client.get(url), 422)


def test_unknown_records_cannot_be_opened_saved_or_exported(client: TestClient):
	unknown = str(uuid4())
	assert_error(client.get(f"/api/scenes/{unknown}"), 404)
	assert_error(client.get(f"/api/images/{unknown}"), 404)
	assert_error(client.post("/api/scenes", json={"analysis_id": unknown}), 404)
	assert_error(client.get("/api/export", params={"format": "json", "ids": unknown}), 404)


def test_legacy_demo_env_cannot_enable_a_fake_detector(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
	monkeypatch.setenv("GOLDSIN_DEMO", "1")
	monkeypatch.setenv("GOLDSIN_WEIGHTS", str(tmp_path / "missing.pt"))
	monkeypatch.setenv("GOLDSIN_DATA_DIR", str(tmp_path / "storage"))
	settings = Settings.from_env()
	assert not hasattr(settings, "demo")

	with TestClient(create_app(settings)) as client:
		health = client.get("/api/health").json()
		assert health["detector"]["ready"] is False
		assert health["detector"]["mode"] == "local"
		response = client.post(
			"/api/analyze", files={"file": ("fruit.png", image_bytes(), "image/png")}
		)
		assert_error(response, 503)
		assert client.get("/api/scenes").json()["total"] == 0


@pytest.fixture
def archived_demo_scene(settings: Settings):
	store = SceneStore(settings.data_dir)
	store.initialize()
	scene_id = str(uuid4())
	scene = {
		"id": scene_id,
		"filename": "archived-demo.png",
		"created_at": "2026-12-04T12:00:00Z",
		"saved_at": None,
		"image": {"width": 80, "height": 40},
		"image_url": f"/api/images/{scene_id}",
		"detections": [],
		"counts": {"apple": 0, "banana": 0, "pear": 0, "orange": 0},
		"total_objects": 0,
		"mode": "demo",
		"detector": {"mode": "demo"},
		"duration_ms": 1,
		"saved": False,
	}
	(store.images / f"{scene_id}.png").write_bytes(image_bytes())
	store.insert(scene)
	return store.save(scene_id)


def test_archived_demo_scenes_remain_marked_without_a_runtime_demo_detector(
	settings: Settings, archived_demo_scene: dict
):
	scene = archived_demo_scene
	with TestClient(create_app(settings)) as client:
		health = client.get("/api/health").json()
		assert health["detector"]["ready"] is False
		assert health["detector"]["mode"] == "local"
		assert client.get(f'/api/scenes/{scene["id"]}').json()["mode"] == "demo"
		assert client.get("/api/scenes").json()["items"][0]["mode"] == "demo"
		assert client.get(scene["image_url"]).status_code == 200
		exported = client.get("/api/export", params={"format": "json"}).json()
		assert exported["records"][0]["mode"] == "demo"
		csv_response = client.get("/api/export", params={"format": "csv"})
		rows = list(csv.DictReader(io.StringIO(csv_response.content.decode("utf-8-sig"))))
		assert rows and {row["mode"] for row in rows} == {"demo"}
		assert_error(
			client.post(
				"/api/scenes", json={"analysis_id": scene["id"], "masses_g": {"apple": 200}}
			),
			422,
		)


def test_inference_exception_is_an_error_and_creates_no_exportable_scene(settings: Settings):
	def fail(_image):
		raise RuntimeError("Intentional detector failure")

	detector = RecordingDetector(fail)
	with TestClient(create_app(settings, detector=detector)) as client:
		response = client.post(
			"/api/analyze", files={"file": ("fruit.png", image_bytes(), "image/png")}
		)
		assert_error(response, 502)
		assert len(detector.images) == 1
		assert client.get("/api/scenes").json()["total"] == 0
		assert client.get("/api/export", params={"format": "json"}).json()["records"] == []


@pytest.mark.parametrize("declared_length", [True, False], ids=["content-length", "chunked"])
def test_oversized_multipart_body_is_rejected_with_or_without_content_length(
	tmp_path: Path, declared_length: bool
):
	settings = Settings(
		data_dir=tmp_path / "storage", weights_path=tmp_path / "missing.pt", max_upload_bytes=1024
	)
	detector = RecordingDetector()
	boundary = "goldsin-api-boundary"
	body = (
		(
			f"--{boundary}\r\n"
			'Content-Disposition: form-data; name="file"; filename="large.png"\r\n'
			"Content-Type: image/png\r\n\r\n"
		).encode()
		+ b"x" * (70 * 1024)
		+ f"\r\n--{boundary}--\r\n".encode()
	)
	headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
	with TestClient(create_app(settings, detector=detector)) as client:
		if declared_length:
			request = client.build_request("POST", "/api/analyze", headers=headers, content=body)
			assert "content-length" in request.headers
		else:
			chunks = (body[index : index + 4096] for index in range(0, len(body), 4096))
			request = client.build_request("POST", "/api/analyze", headers=headers, content=chunks)
			assert "content-length" not in request.headers
		assert_error(client.send(request), 413)
		assert detector.images == []
		assert client.get("/api/scenes").json()["total"] == 0


def test_previously_analyzed_scene_can_be_saved_after_restart_without_detector(settings: Settings):
	with TestClient(create_app(settings, detector=RecordingDetector())) as client:
		existing = save(client, analyze(client, "already-saved.png"))
		pending = analyze(client, "save-after-restart.png")

	with TestClient(create_app(settings)) as restarted:
		assert restarted.get("/api/health").json()["detector"]["ready"] is False
		assert restarted.get(f'/api/scenes/{existing["id"]}').json()["counts"] == existing["counts"]
		scene = save(restarted, pending)
		assert scene["saved"] is True
		assert scene["detections"] == pending["detections"]
		assert scene["counts"] == pending["counts"]
		assert restarted.get(scene["image_url"]).status_code == 200
		exported = restarted.get("/api/export", params={"format": "json"}).json()["records"]
		assert {record["id"] for record in exported} == {existing["id"], pending["id"]}


def test_slow_analysis_does_not_block_health_or_history(settings: Settings):
	started = Event()
	finish = Event()

	def slow_result(image):
		started.set()
		if not finish.wait(timeout=10):
			raise RuntimeError("Test did not release the detector")
		return empty_result(image)

	with TestClient(create_app(settings, detector=RecordingDetector(slow_result))) as client:
		with ThreadPoolExecutor(max_workers=2) as requests:
			analysis = requests.submit(analyze, client)
			try:
				assert started.wait(timeout=5)
				for endpoint in ("/api/health", "/api/scenes"):
					response = requests.submit(client.get, endpoint).result(timeout=5)
					assert response.status_code == 200
			finally:
				finish.set()

			assert analysis.result(timeout=5)["total_objects"] == 0
