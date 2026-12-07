# Product classification with human review

[![Tests](https://github.com/tomsolisesp/ai-product-classification/actions/workflows/tests.yml/badge.svg)](https://github.com/tomsolisesp/ai-product-classification/actions/workflows/tests.yml)

A local catalog review app using pinned OpenAI CLIP image/text embeddings to suggest one of ten clothing/accessory categories. Product photographs retain RGB information. Every suggestion requires human review; the displayed relative score is not calibrated accuracy and unsupported categories can still receive a label.

## Run locally

```bash
python3.11 -m venv .venv
. .venv/bin/activate
pip install -r requirements-photo.txt
python -m product_classifier.photos
uvicorn product_classifier.api:app --host 127.0.0.1 --port 8000
```

The explicit model-download command fetches approximately 605 MB from Hugging Face at the pinned revision in `product_classifier/photos.py`. Requests load only local weights; no paid provider or remote image inference is used. `PHOTO_MODEL_DIR` overrides the local directory. Missing weights return 503, with no fallback to the unsuitable grayscale CNN. Docker includes the weights: `docker build -t catalog-review .` and `docker run --rm -p 127.0.0.1:8000:8000 catalog-review`.

## Measured improvement

The original Fashion-MNIST CNN and notebooks remain preserved; its accepted digitized-clothing accuracy was 94.36% at 89.84% coverage but it matched only 6/40 real catalog photos. See [baseline documentation](docs/fashion-mnist-baseline.md) and `artifacts/real-photo-evaluation.json`.

CLIP matched 39/40 on that development sample. A separate, pre-labeled sample produced 37/37 top-1 matches across bag, sandal, sneaker and ankle boot. Three ambiguous boots were excluded before inference. Labels were visually reviewed by the assistant, not independently by humans. Related product styles occur, only four candidate classes are represented, and overlap with CLIP pretraining is unknown. This is not a claim of 100% general commercial accuracy. No prompts, weights or thresholds were tuned after the separate evaluation.

Reproduce: `python -m product_classifier.photo_evaluation --download`. Manifest, inclusion decisions, source hashes, scores and per-class results are committed under `data/abo-holdout/` and `artifacts/clip-heldout.json`. The fixed acceptance gate was 80% overall and 50% per class, with human review mandatory.

## Architecture and checks

```mermaid
flowchart LR
 A[RGB image upload] --> B[Size validation and EXIF correction]
 B --> C[Pinned local CLIP model]
 D[Ten fixed category descriptions] --> C
 C --> E[Relative category scores]
 E --> F[Mandatory human review]
```

Run `pip install pytest==8.4.0 httpx==0.28.1` and `python -m pytest -q`. Tests cover validation, domain-review policy, RGB API input, score semantics and missing-model errors. GitHub Actions additionally builds the container, starts it and invokes actual CLIP inference. Local browser validation uploads a real photo and checks the displayed result. Public hosting would require authentication, quotas and operational controls.

## Attribution

[OpenAI CLIP](https://github.com/openai/CLIP) uses the MIT license; see `docs/CLIP-LICENSE.txt`. The [model card](https://huggingface.co/openai/clip-vit-base-patch32) describes intended uses and limitations. Amazon Berkeley Objects photographs retain CC BY 4.0 and attribution under `data/`; they are not relicensed. `LICENSE-NEW-CODE` covers the specified new application code only.

![Real catalog upload in Chromium](docs/catalog-demo.png)
