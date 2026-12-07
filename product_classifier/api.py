from pathlib import Path
from functools import lru_cache
from threading import Lock
import json, os, time
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import FileResponse
from .photos import image_input, suggest

app = FastAPI(title="Product classification review", version="0.1.0")
lock = Lock()


@app.get("/")
def home():
    return FileResponse(Path(__file__).parents[1] / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_available": (
            Path(os.getenv("PHOTO_MODEL_DIR", "models/clip")) / "config.json"
        ).exists(),
    }


@app.post("/predict")
def predict(file: UploadFile):
    try:
        image = image_input(file.file.read(5 * 1024 * 1024 + 1))
    except Exception:
        raise HTTPException(400, "Upload a valid image up to 5 MB and 20 megapixels")
    try:
        with lock:
            start = time.perf_counter()
            result = suggest(image)
        return {
            **result,
            "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
        }
    except FileNotFoundError:
        raise HTTPException(503, "Model unavailable. Run python -m product_classifier.photos first.")
