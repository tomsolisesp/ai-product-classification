"""Train, export and evaluate a reproducible Fashion-MNIST baseline."""

import argparse, json, hashlib, time
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from .model import build, LABELS


def main():
    import tensorflow as tf

    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--output", default="artifacts")
    a = p.parse_args()
    tf.keras.utils.set_random_seed(28)
    (X, y), (test, truth) = tf.keras.datasets.fashion_mnist.load_data()
    X = X.astype("float32")[..., None] / 255
    test = test.astype("float32")[..., None] / 255
    train, val, yt, yv = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=28
    )
    model = build()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    start = time.perf_counter()
    history = model.fit(
        train, yt, validation_data=(val, yv), epochs=a.epochs, batch_size=64, verbose=2
    )
    vp = model.predict(val, verbose=0)
    threshold = 0.99
    target_met = False
    for t in np.arange(0.5, 1, 0.01):
        mask = vp.max(1) >= t
        if mask.sum() >= 100 and (vp.argmax(1)[mask] == yv[mask]).mean() >= 0.95:
            threshold = float(t)
            target_met = True
            break
    out = Path(a.output)
    out.mkdir(exist_ok=True, parents=True)
    model.save(out / "model.keras")
    pred = model.predict(test, verbose=0)
    labels = pred.argmax(1)
    accepted = pred.max(1) >= threshold
    metrics = {
        "seed": 28,
        "epochs": a.epochs,
        "tensorflow": tf.__version__,
        "train_rows": len(train),
        "validation_rows": len(val),
        "test_rows": len(test),
        "training_seconds": time.perf_counter() - start,
        "threshold": threshold,
        "validation_target_met": target_met,
        "test_coverage": float(accepted.mean()),
        "test_accepted_accuracy": float((labels[accepted] == truth[accepted]).mean())
        if accepted.any()
        else None,
        "classification": classification_report(
            truth, labels, target_names=LABELS, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(truth, labels).tolist(),
        "model_sha256": hashlib.sha256((out / "model.keras").read_bytes()).hexdigest(),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "config.json").write_text(
        json.dumps(
            {"threshold": threshold, "labels": LABELS, "domain": "fashion-mnist"}
        )
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(metrics["confusion_matrix"], cmap="Blues")
    ax.set_xticks(range(10), LABELS, rotation=90)
    ax.set_yticks(range(10), LABELS)
    ax.set(
        xlabel="Prediction",
        ylabel="Observed",
        title="New run: Fashion-MNIST confusion matrix",
    )
    fig.tight_layout()
    fig.savefig(out / "confusion.png")
    print(
        json.dumps(
            {
                k: v
                for k, v in metrics.items()
                if k not in ["classification", "confusion_matrix"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
