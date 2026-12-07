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
