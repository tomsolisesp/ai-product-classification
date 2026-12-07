"""Model, preprocessing and explicit human-review policy."""

from io import BytesIO
import numpy as np
from PIL import Image, ImageOps

LABELS = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def preprocess(data):
    if len(data) > 5 * 1024 * 1024:
        raise ValueError("Image exceeds 5 MB")
    with Image.open(BytesIO(data)) as image:
        if image.width * image.height > 20_000_000:
            raise ValueError("Image too large")
        image = (
            ImageOps.exif_transpose(image)
            .convert("L")
            .resize((28, 28), Image.Resampling.LANCZOS)
        )
        a = np.asarray(image, dtype=np.float32) / 255.0
    return a[None, ..., None]


def decision(probabilities, threshold=0.9, domain="product-photo"):
    p = np.asarray(probabilities, dtype=float)
    if (
        not 0 <= threshold <= 1
        or p.shape != (10,)
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not np.isclose(p.sum(), 1, atol=1e-4)
    ):
        raise ValueError("Invalid probabilities or threshold")
    i = int(p.argmax())
    review = domain != "fashion-mnist" or float(p[i]) < threshold
    return {
        "label": LABELS[i],
        "confidence": float(p[i]),
        "needs_review": review,
        "reason": "domain_shift"
        if domain != "fashion-mnist"
        else ("low_confidence" if review else "threshold_passed"),
        "scores": dict(zip(LABELS, map(float, p))),
    }


def build():
    import tensorflow as tf

    return tf.keras.Sequential(
        [
            tf.keras.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(32, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(10, activation="softmax"),
        ]
    )
