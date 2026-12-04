from contextlib import asynccontextmanager
import csv
from io import StringIO
import json
from typing import Annotated, Literal
from uuid import UUID

from fastapi import FastAPI, File, Query, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from .config import PROJECT_ROOT, Settings
from .detector import DetectorRunner
from .errors import AppError
from .schemas import CLASSES, SaveScene
from .service import AnalysisService
from .storage import SceneStore, now_iso


class WebApplication(FastAPI):
    async def __call__(self, scope, receive, send):
        # FastAPI's outer body limiter can return plain text before exception
        # handlers run. Keep that early rejection in the same API error format.
        replaced = False

        async def normalized_send(message):
            nonlocal replaced
            if message["type"] == "http.response.start" and message["status"] == 413:
                content_type = dict(message.get("headers", [])).get(b"content-type", b"")
                if b"application/json" not in content_type:
                    replaced = True
                    response = JSONResponse({"error": {"code": "upload_too_large", "message": "Уменьшите размер или разрешение изображения."}}, status_code=413)
                    await response(scope, receive, send)
                    return
            if not replaced:
                await send(message)

        await super().__call__(scope, receive, normalized_send)


def csv_export(records):
    output = StringIO(newline="")
    columns = ["scene_id", "created_at", "saved_at", "filename", "mode", "image_url", "width", "height",
               *CLASSES.values(), "class_id", "class_name", "confidence", "x_min", "y_min", "x_max", "y_max"]
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    for scene in records:
        filename = scene["filename"]
        # A filename must not become a spreadsheet formula when CSV is opened in Excel.
        if filename.lstrip().startswith(("=", "+", "-", "@")):
            filename = "'" + filename
        base = {"scene_id": scene["id"], "created_at": scene["created_at"], "saved_at": scene["saved_at"],
                "filename": filename, "mode": scene["mode"], "image_url": scene["image_url"],
                "width": scene["image"]["width"], "height": scene["image"]["height"], **scene["counts"]}
        for detection in scene["detections"] or [None]:
            row = dict(base)
            if detection is not None:
                row.update({key: detection[key] for key in ("class_id", "class_name", "confidence")})
                row.update(zip(("x_min", "y_min", "x_max", "y_max"), detection["bbox_xyxy"]))
            writer.writerow(row)
    return output.getvalue().encode("utf-8-sig")


def create_app(settings: Settings | None = None, detector=None):
    settings = settings or Settings.from_env()
    store = SceneStore(settings.data_dir)
    runner = DetectorRunner(settings, detector)
    service = AnalysisService(settings, runner, store)

    @asynccontextmanager
    async def lifespan(app):
        await run_in_threadpool(store.initialize)
        await run_in_threadpool(runner.initialize)
        yield

    app = WebApplication(title="goldsinAI", version="0.1.0", lifespan=lifespan,
                  docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None,
                  max_body_size=64 * 1024, form_limits={"max_files": 1, "max_fields": 0})
    app.state.settings = settings
    app.state.store = store
    app.state.detector = runner

    @app.exception_handler(AppError)
    async def app_error(request, error):
        return JSONResponse({"error": {"code": error.code, "message": error.message}}, status_code=error.status)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, error):
        return JSONResponse({"error": {"code": "invalid_request", "message": "Проверьте параметры запроса или выберите файл."}}, status_code=422)

    @app.exception_handler(HTTPException)
    async def http_error(request, error):
        if error.status_code == 413:
            return JSONResponse({"error": {"code": "upload_too_large", "message": "Файл слишком большой. Уменьшите его размер."}}, status_code=413)
        message = "Запись или страница не найдена." if error.status_code == 404 else "Не удалось выполнить запрос."
        return JSONResponse({"error": {"code": "not_found" if error.status_code == 404 else "request_failed", "message": message}}, status_code=error.status_code)

    @app.get("/api/health")
    def health():
        return {"status": "ok", "detector": runner.status(), "limits": {
            "max_upload_bytes": settings.max_upload_bytes, "max_image_pixels": settings.max_image_pixels}}

    @app.post("/api/analyze", max_body_size=settings.max_upload_bytes + 64 * 1024)
    async def analyze(file: Annotated[UploadFile, File()]):
        try:
            content = await file.read(settings.max_upload_bytes + 1)
            if len(content) > settings.max_upload_bytes:
                raise AppError(413, "upload_too_large", "Файл слишком большой. Уменьшите его размер.")
            return await run_in_threadpool(service.analyze, content, file.filename or "photo")
        finally:
            await file.close()

    @app.post("/api/scenes")
    def save_scene(payload: SaveScene):
        return store.save(str(payload.analysis_id))

    @app.get("/api/scenes")
    def scenes(limit: Annotated[int, Query(ge=1, le=100)] = 50,
               offset: Annotated[int, Query(ge=0)] = 0):
        return store.list(limit, offset)

    @app.get("/api/scenes/{scene_id}")
    def scene(scene_id: str):
        return store.get(scene_id, saved_only=True)

    @app.get("/api/images/{scene_id}")
    def image(scene_id: str):
        record = store.get(scene_id)
        path = store.images / f"{record['id']}.png"
        if not path.is_file():
            raise AppError(404, "image_not_found", "Изображение этой записи не найдено.")
        return FileResponse(path, media_type="image/png", headers={"X-Content-Type-Options": "nosniff"})

    @app.get("/api/export")
    def export(format: Literal["json", "csv"] = "json", ids: str | None = None):
        selected = None
        if ids is not None:
            try:
                selected = [str(UUID(part.strip())) for part in ids.split(",") if part.strip()]
                if not selected or len(selected) > 500:
                    raise ValueError("Invalid selection size")
            except ValueError as error:
                raise AppError(422, "invalid_selection", "Выберите от 1 до 500 сохраненных записей.") from error
        records = store.export(selected)
        filename = f"goldsin-history.{format}"
        headers = {"Content-Disposition": f'attachment; filename="{filename}"', "Cache-Control": "no-store"}
        if format == "csv":
            return Response(csv_export(records), media_type="text/csv; charset=utf-8", headers=headers)
        content = json.dumps({"schema_version": 1, "exported_at": now_iso(), "records": records}, ensure_ascii=False, allow_nan=False, indent=2)
        return Response(content, media_type="application/json", headers=headers)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(PROJECT_ROOT / "web" / "index.html", media_type="text/html")

    app.mount("/", StaticFiles(directory=PROJECT_ROOT / "web", check_dir=False), name="web")
    return app


app = create_app()
