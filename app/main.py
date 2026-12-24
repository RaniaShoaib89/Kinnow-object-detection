"""FastAPI app: upload a kinnow photo, get boxes, classes and confidence (CPU)."""
import io
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError

from app.detector import Detector

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT.parent / "models" / "best.pt"))
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 50_000_000  # a small file can still decode to a huge image
FORMATS = ("JPEG", "PNG", "WEBP")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.detector = None
    if MODEL_PATH.is_file():
        app.state.detector = Detector(MODEL_PATH)
    else:
        logging.getLogger("uvicorn.error").warning("No model at %s. /predict will return 503.", MODEL_PATH)
    yield


app = FastAPI(title="Kinnow condition detector", lifespan=lifespan)


def read_image(data: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data), formats=FORMATS)
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(413, "Image has too many pixels (limit 50 megapixels).")
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Could not read that file. Upload a JPEG, PNG or WebP image.")
    # Phones store rotation as metadata. Apply it so boxes match what is shown.
    return ImageOps.exif_transpose(image).convert("RGB")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": app.state.detector is not None}


# A plain def: FastAPI runs it in a worker thread, so inference doesn't block the server.
@app.post("/predict")
def predict(file: UploadFile = File(...), conf: float = Query(0.25, ge=0.01, le=1.0)):
    if app.state.detector is None:
        raise HTTPException(503, "The model is not installed. Put best.pt in models/ and restart.")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is too large (limit 10 MB).")
    image = read_image(data)
    start = time.perf_counter()
    detections = app.state.detector.predict(image, conf)
    return {
        "width": image.width,
        "height": image.height,
        "inference_ms": round((time.perf_counter() - start) * 1000, 1),
        "detections": detections,
    }
