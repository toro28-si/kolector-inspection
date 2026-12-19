import base64
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from starlette.concurrency import run_in_threadpool

from database import clear_history, get_history, get_stats, init_db, save_inspection
from inference import (
    DEFAULT_MIN_PX,
    DEFAULT_PROB_TH,
    DEFAULT_REVIEW_TH,
    InspectorEngine,
    decode_image_bytes,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "unet_resnet18_clahe.onnx"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "application/octet-stream",
}


def encode_rgb_to_b64_png(rgb_img: np.ndarray) -> str:
    bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".png", bgr_img)
    if not ok:
        raise RuntimeError("No se pudo codificar la visualización en PNG.")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def encode_all_images(images: dict[str, np.ndarray]) -> dict[str, str]:
    return {name: encode_rgb_to_b64_png(arr) for name, arr in images.items()}


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    app.state.engine = InspectorEngine(MODEL_PATH)
    yield


app = FastAPI(
    title="Kolector Inspection API",
    description="Servicio de inspección de calidad con U-Net (ResNet18) + CLAHE en ONNX Runtime (CPU) y trazabilidad en SQLite.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["Sistema"])
def health() -> dict[str, Any]:
    engine_loaded = getattr(app.state, "engine", None) is not None
    return {
        "status": "ok" if engine_loaded else "error",
        "model_loaded": engine_loaded,
        "model_file": MODEL_PATH.name,
    }


@app.post("/inspect", tags=["Inspección"])
async def inspect_image(
    file: Annotated[UploadFile, File(description="Imagen del conmutador (PNG o JPG)")],
    prob_th: Annotated[float, Form(ge=0.05, le=0.99)] = DEFAULT_PROB_TH,
    review_th: Annotated[float, Form(ge=0.01, le=0.99)] = DEFAULT_REVIEW_TH,
    min_px: Annotated[int, Form(ge=1, le=1000)] = DEFAULT_MIN_PX,
    include_images: Annotated[
        bool,
        Form(description="Si es true, incluye las 4 imágenes codificadas en Base64"),
    ] = False,
    source: Annotated[str, Form(max_length=50)] = "api",
) -> dict[str, Any]:
    if review_th > prob_th:
        raise HTTPException(
            status_code=400,
            detail="review_th no puede ser mayor que prob_th.",
        )

    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Formato no soportado: {file.content_type}. Usa PNG o JPG.",
        )

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="El archivo enviado está vacío.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="La imagen supera el límite permitido de 10 MB.",
        )

    try:
        img_bgr = decode_image_bytes(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    safe_filename = Path(file.filename or "imagen.png").name
    engine: InspectorEngine = app.state.engine

    result = await run_in_threadpool(
        engine.inspect,
        img_bgr,
        filename=safe_filename,
        prob_th=prob_th,
        review_th=review_th,
        min_px=min_px,
    )

    metrics = result["metrics"]
    clean_source = source.strip() or "api"
    row_id = await run_in_threadpool(save_inspection, metrics, source=clean_source)

    payload: dict[str, Any] = {"id": row_id, "source": clean_source, **metrics}
    if include_images:
        payload["images_b64"] = await run_in_threadpool(encode_all_images, result["images"])

    return payload


@app.get("/history", tags=["Historial"])
def history(
    limit: Annotated[int, Query(ge=1, le=1000)] = 200,
    verdict: Annotated[Literal["PASS", "REVISAR", "FAIL"] | None, Query()] = None,
) -> dict[str, Any]:
    rows = get_history(limit=limit, verdict=verdict)
    return {"count": len(rows), "items": rows}


@app.get("/stats", tags=["Historial"])
def stats() -> dict[str, Any]:
    data = get_stats()
    total = data["total"]
    return {
        **data,
        "pass_pct": round((data["pass_count"] / total) * 100, 2) if total else 0.0,
        "review_pct": round((data["review_count"] / total) * 100, 2) if total else 0.0,
        "fail_pct": round((data["fail_count"] / total) * 100, 2) if total else 0.0,
    }


@app.delete("/history", tags=["Historial"])
def delete_history() -> dict[str, str]:
    clear_history()
    return {"status": "cleared"}