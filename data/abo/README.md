# Real catalog photograph evaluation subset

Source and image credit: Amazon.com, Amazon Berkeley Objects (ABO). Source: https://amazon-berkeley-objects.s3.amazonaws.com/index.html . License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ ; full license is included. The official current download page and archive license were checked on 2026-12-07. Earlier publications referenced a noncommercial license; this subset uses the current CC BY 4.0 release.

Dataset construction credits: Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora, Arnab Dhua, Xi (Brian) Zhang, Tomas Yago-Vicente (Amazon.com); Jasmine Collins, Shubham Goel and Jitendra Malik (UC Berkeley). Reference: Collins et al., ABO: Dataset and Benchmarks for Real-World 3D Object Understanding, CVPR 2022.

Forty existing downscaled catalog images are selected: ten each for Bag, Sandal, Sneaker and Ankle boot. Product titles provide proxy labels. Selection is deterministic by item ID with image deduplication, not a random or representative split. Images are fetched unchanged from the provider's small-image release; model preprocessing converts them to 28×28 grayscale. The model and thresholds were not tuned on this subset. No endorsement by Amazon or the dataset authors is implied.

Images are downloaded on demand and excluded from Git. The manifest preserves each source URL and SHA-256. Run `python -m product_classifier.real_photos --download` from the repository root to reproduce the recorded evaluation. Trademark and personality rights are not granted by the dataset license.
