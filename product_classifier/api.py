from pathlib import Path
from functools import lru_cache
from threading import Lock
import json, os, time
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import FileResponse
from .model import preprocess, decision

app = FastAPI(title="Product classification review", version="0.1.0")
lock = Lock()


@lru_cache(maxsize=1)
def load():
    import tensorflow as tf

    root = Path(os.getenv("MODEL_DIR", "artifacts"))
    if not (root / "model.keras").exists():
        raise FileNotFoundError("Train the model first")
    return tf.keras.models.load_model(root / "model.keras", safe_mode=True), json.loads(
        (root / "config.json").read_text()
    )


@app.get("/")
def home():
    return FileResponse(Path(__file__).parents[1] / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_available": (
            Path(os.getenv("MODEL_DIR", "artifacts")) / "model.keras"
        ).exists(),
    }


@app.post("/predict")
def predict(file: UploadFile):
    try:
        array = preprocess(file.file.read(5 * 1024 * 1024 + 1))
    except Exception:
        raise HTTPException(400, "Upload a valid image up to 5 MB and 20 megapixels")
    try:
        with lock:
            model, config = load()
            start = time.perf_counter()
            p = model(array, training=False).numpy()[0]
        return {
            **decision(p, config["threshold"], domain="product-photo"),
            "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
        }
    except FileNotFoundError:
        raise HTTPException(503, "Model unavailable. Run the training command first.")
