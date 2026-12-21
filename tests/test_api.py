import io
import os
import types

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main
from auth import get_current_user
from database import get_db


@pytest.fixture()
def client():
    fake_user = types.SimpleNamespace(id=1, email="t@example.com", full_name="Test", is_active=True)
    main.app.dependency_overrides[get_current_user] = lambda: fake_user
    main.app.dependency_overrides[get_db] = lambda: None
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _xray_like() -> Image.Image:
    """Smooth grayscale blob on dark background — scan-like, not a photo/noise."""
    yy, xx = np.mgrid[0:256, 0:256]
    blob = np.exp(-(((xx - 128) / 50.0) ** 2 + ((yy - 128) / 90.0) ** 2))
    return Image.fromarray((blob * 220).astype(np.uint8), "L")


def test_unknown_model_404(client):
    r = client.post("/predict/lungs", files={"file": ("a.png", _png(_xray_like()), "image/png")})
    assert r.status_code == 404


def test_not_an_image_422(client):
    r = client.post("/predict/fracture", files={"file": ("a.png", b"not an image", "image/png")})
    assert r.status_code == 422


def test_random_noise_rejected_by_gate(client):
    rng = np.random.default_rng(1)
    noise = Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8), "RGB")
    r = client.post("/predict/fracture", files={"file": ("n.png", _png(noise), "image/png")})
    assert r.status_code == 422
    assert r.json()["detail"]["error"] == "not_a_scan"


FIX = os.path.join(os.path.dirname(__file__), "fixtures")


def _fixture(name: str) -> bytes:
    with open(os.path.join(FIX, f"test-{name}.png"), "rb") as f:
        return f.read()


@pytest.mark.parametrize("model", ["fracture", "brain", "kidney"])
def test_predict_response_shape(client, model):
    r = client.post(f"/predict/{model}", files={"file": ("x.png", _fixture(model), "image/png")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["result"] in main.MODELS[model]["classes"]
    assert 0 <= d["confidence"] <= 100
    assert {"temperature", "learned_temperature", "calibrated"} <= set(d["calibration"])
    assert "inconclusive" in d["reliability"]
    assert d["modality_gate"]["source"] == "scan_check"
    assert d["scan_type_warning"] is None


@pytest.mark.parametrize("model,image", [
    ("fracture", "chest"), ("fracture", "brain"), ("brain", "eye"),
    ("brain", "kidney"), ("brain", "breast"), ("kidney", "fracture"), ("kidney", "chest"),
])
def test_wrong_scan_type_rejected(client, model, image):
    r = client.post(f"/predict/{model}", files={"file": ("x.png", _fixture(image), "image/png")})
    assert r.status_code == 422, r.text
    assert r.json()["detail"]["error"] == "wrong_scan_type"


def test_pdf_escapes_name_and_filename(client):
    r = client.post(
        "/generate-report",
        files={"file": ("x.png", _png(_xray_like()), "image/png")},
        data={"name": '<b>Ali</b> & "x"/../../etc', "age": "30", "gender": "M",
              "result": "Not Fractured", "confidence": "90"},
    )
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/pdf"
    cd = r.headers["content-disposition"]
    assert "/" not in cd.split("filename=")[1] and "<" not in cd


def test_rate_limiter_uses_forwarded_ip():
    from auth import client_ip_from
    assert client_ip_from("evil, 5.5.5.5", "10.0.0.1") == "5.5.5.5"
