from io import BytesIO
import numpy as np, pytest
from PIL import Image
from product_classifier.model import preprocess, decision
from product_classifier.api import app
from fastapi.testclient import TestClient


def test_image_shape():
    b = BytesIO()
    Image.new("RGB", (30, 40), "white").save(b, format="PNG")
    a = preprocess(b.getvalue())
    assert a.shape == (1, 28, 28, 1) and a.min() >= 0 and a.max() <= 1


def test_domain_shift_always_review():
    p = np.zeros(10)
    p[2] = 1
    assert decision(p)["needs_review"]
    assert not decision(p, domain="fashion-mnist")["needs_review"]


def test_low_confidence():
    assert decision(np.ones(10) / 10, domain="fashion-mnist")["needs_review"]


@pytest.mark.parametrize("p", [[1], np.ones(10), [float("nan")] * 10])
def test_bad_probabilities(p):
    with pytest.raises(ValueError):
        decision(p)


def test_bad_upload():
    assert (
        TestClient(app).post("/predict", files={"file": ("x.png", b"bad")}).status_code
        == 400
    )


def test_catalog_api_uses_rgb_and_labels_scores_honestly(monkeypatch):
    from product_classifier import api
    captured = []
    def predictor(image):
        captured.append(image.mode)
        return {"label": "Bag", "relative_score": .8, "needs_review": True}
    monkeypatch.setattr(api, "suggest", predictor)
    data = BytesIO(); Image.new("RGB", (30, 40), "red").save(data, format="PNG")
    result = TestClient(app).post("/predict", files={"file": ("red.png", data.getvalue())})
    assert result.status_code == 200
    assert captured == ["RGB"]
    assert result.json()["needs_review"] is True
    assert "confidence" not in result.json()


def test_missing_photo_model_is_service_unavailable(monkeypatch):
    from product_classifier import api
    def unavailable(image): raise FileNotFoundError()
    monkeypatch.setattr(api, "suggest", unavailable)
    data = BytesIO(); Image.new("RGB", (30, 40)).save(data, format="PNG")
    assert TestClient(app).post("/predict", files={"file": ("x.png", data.getvalue())}).status_code == 503
