"""Reproduce the licensed catalog subset and measure title-derived label agreement."""

from pathlib import Path
import argparse, json, hashlib
from urllib.request import urlopen
from .model import preprocess, decision


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    root = Path("data/abo")
    manifest = json.loads((root / "manifest.json").read_text())
    import tensorflow as tf

    model = tf.keras.models.load_model("artifacts/model.keras", safe_mode=True)
    threshold = json.loads(Path("artifacts/config.json").read_text())["threshold"]
    rows = []
    for item in manifest["images"]:
        path = root / item["file"]
        if not path.exists() and args.download:
            path.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(item["source_url"], timeout=30) as response:
                path.write_bytes(response.read())
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError("Dataset checksum mismatch: " + item["item_id"])
        result = decision(
            model(preprocess(data), training=False).numpy()[0],
            threshold,
            domain="product-photo",
        )
        rows.append(
            {
                "item_id": item["item_id"],
                "title_derived_label": item["label"],
                "predicted": result["label"],
                "confidence": result["confidence"],
                "needs_review": result["needs_review"],
                "matches_title_label": result["label"] == item["label"],
            }
        )
    report = {
        "source": manifest["source"],
        "count": len(rows),
        "title_label_agreement": sum(r["matches_title_label"] for r in rows)
        / len(rows),
        "human_review_fraction": sum(r["needs_review"] for r in rows) / len(rows),
        "limitation": "Four classes, convenience sample, title-derived labels; not a representative benchmark. No tuning or retraining on these examples.",
        "rows": rows,
    }
    Path("artifacts/real-photo-evaluation.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
