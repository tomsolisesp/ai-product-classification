"""Zero-shot catalog suggestions; comparative scores are not calibrated accuracy."""
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import os
from PIL import Image, ImageOps
from .model import LABELS
MODEL_ID = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
PROMPTS = ["a product photo of a " + label.lower() for label in LABELS]


def image_input(data):
    if len(data) > 5 * 1024 * 1024:
        raise ValueError("Image exceeds 5 MB")
    with Image.open(BytesIO(data)) as image:
        if image.width * image.height > 20_000_000:
            raise ValueError("Image too large")
        return ImageOps.exif_transpose(image).convert("RGB").copy()


@lru_cache(maxsize=1)
def load_photo_model():
    from transformers import CLIPModel, CLIPProcessor
    path = Path(os.getenv("PHOTO_MODEL_DIR", "models/clip"))
    if not (path / "config.json").exists():
        raise FileNotFoundError("Download the pinned CLIP model first")
    model = CLIPModel.from_pretrained(path, local_files_only=True)
    model.eval()
    return model, CLIPProcessor.from_pretrained(path, local_files_only=True, use_fast=False)


def suggest(image):
    import torch
    model, processor = load_photo_model()
    inputs = processor(text=PROMPTS, images=image, return_tensors="pt", padding=True)
    with torch.inference_mode():
        values = model(**inputs).logits_per_image.softmax(dim=1)[0].tolist()
    index = max(range(len(values)), key=values.__getitem__)
    return {"label": LABELS[index], "relative_score": values[index],
            "needs_review": True, "reason": "uncalibrated_catalog_suggestion",
            "scores": dict(zip(LABELS, values)), "model": MODEL_ID,
            "model_revision": REVISION}


def download():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_ID, revision=REVISION,
        local_dir=os.getenv("PHOTO_MODEL_DIR", "models/clip"),
        allow_patterns=["config.json", "preprocessor_config.json", "tokenizer*",
                        "special_tokens_map.json", "vocab.json", "merges.txt", "pytorch_model.bin"])

if __name__ == "__main__":
    download()
