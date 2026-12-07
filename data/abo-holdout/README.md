# Separate catalog evaluation

40 new unique main-image IDs, excluding the earlier 40 development images, selected deterministically from Amazon Berkeley Objects. Same product families and near-duplicates may occur across samples. Before inference, the assistant reviewed image contact sheets without model predictions. Three tall-shaft boots were excluded as ambiguous for the ankle-boot label; the remaining 37 labels matched visible product categories. This is model-assisted annotation, not an independent human labeling study.

The inclusion decisions, labels, image URLs and checksums are in `manifest.json`. The gate was fixed before inference: at least 80% overall top-1 and 50% per class. Scores remain uncalibrated and every suggestion requires human review. Four of ten candidate classes are covered; unknown pretraining overlap prevents a claim of unseen training data.

Images are not committed. Source: [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html), Amazon.com and contributors, CC BY 4.0; see LICENSE-CC-BY-4.0.txt and the source manifest. Images are resized by the upstream small-image distribution, then processed by CLIP. No ownership of third-party assets is claimed.
