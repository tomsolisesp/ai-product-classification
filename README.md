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

The API accepts real images but does not claim production accuracy on them. A properly licensed, category-mapped commercial-photo evaluation set is still needed. Fashionpedia uses multiple image licenses; its annotation license must not be mistaken for a blanket image license. No unverified commercial photographs are redistributed. See [Fashionpedia](https://github.com/cvdfoundation/fashionpedia) and [Fashion-MNIST attribution](https://github.com/zalandoresearch/fashion-mnist).

## Container and limitations

After training, `docker build -t product-classifier .` and `docker run --rm -p 127.0.0.1:8000:8000 product-classifier`. The artifact is required; an absent model returns 503. Public hosting requires authentication, resource quotas and a deployment-specific review. The original notebook and figures are unchanged.

## Interface preview

![Actual local interface capture](docs/interface.png)

Captured from the running local app in Chrome; the empty upload state is shown.
