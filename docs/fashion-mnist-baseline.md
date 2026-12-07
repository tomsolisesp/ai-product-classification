# Product classification with human review

[![Tests](https://github.com/tomsolisesp/ai-product-classification/actions/workflows/tests.yml/badge.svg?branch=codex%2Fportfolio-improvements-2026-12-07)](https://github.com/tomsolisesp/ai-product-classification/actions/workflows/tests.yml)

Train a Fashion-MNIST CNN, export it as a Keras model and serve image classification through FastAPI. Product photos are always flagged for review because the training domain is 28×28 grayscale clothing images. Confidence is not a calibrated probability of correctness.

## Run

```bash
python3.11 -m venv .venv
. .venv/bin/activate
pip install -r requirements-dev.txt
python -m product_classifier.train --epochs 8
python -m pytest -q
uvicorn product_classifier.api:app --host 127.0.0.1 --port 8000
```

Open localhost:8000 to upload an image; `/docs` describes the API. Training exports `artifacts/model.keras`, its SHA-256, a confusion matrix, per-class precision/recall/F1, and a validation-selected confidence threshold. The test set is used only after threshold selection. Previous notebook scores are retained in [original study](docs/original-study.md), not reported as new results.

## Architecture

```mermaid
flowchart LR
 A[Fashion-MNIST] --> B[Stratified training / validation]
 B --> C[CNN and threshold selection]
 C --> D[Keras artifact and held-out metrics]
 D --> E[FastAPI image endpoint]
 E --> F[Suggested label and human review]
```

## Real product photos

A reproducible 40-photo Amazon Berkeley Objects catalog subset is included through its [manifest and attribution](data/abo/README.md). The official current release is CC BY 4.0; original images remain externally hosted and the downloader verifies SHA-256. Ten examples each cover Bag, Sandal, Sneaker and Ankle boot, with title-derived proxy labels.

Run `python -m product_classifier.real_photos --download`. The unchanged Fashion-MNIST model agreed with these proxy labels on **6/40 (15%)** examples and sent **40/40** to human review. This small, non-random four-class sample exposes domain shift; it does not establish general catalog accuracy. No threshold or model was tuned on these photos. See [individual measured predictions](artifacts/real-photo-evaluation.json).

## Container and limitations

After training, `docker build -t product-classifier .` and `docker run --rm -p 127.0.0.1:8000:8000 product-classifier`. The artifact is required; an absent model returns 503. Public hosting requires authentication, resource quotas and a deployment-specific review. The original notebook and figures are unchanged.

## Interface preview

![Actual local interface capture](docs/interface.png)

Captured from the running local app in Chrome; the empty upload state is shown.
