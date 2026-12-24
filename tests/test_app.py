"""API tests. A stub replaces the model, so no weights are needed."""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app.main as main
from app.detector import box_to_original, fit_black


class StubDetector:
    def predict(self, image, conf):
        self.seen_size = image.size
        return [{"class": "Fungal", "confidence": 0.9, "box": [1, 2, 30, 40]}]


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "MODEL_PATH", tmp_path / "missing.pt")
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def ready(client):
    main.app.state.detector = StubDetector()
    return client


def picture(fmt="JPEG", size=(80, 60), **kw):
    buf = io.BytesIO()
    Image.new("RGB", size, "orange").save(buf, fmt, **kw)
    return buf.getvalue()


def upload(client, data, **params):
    return client.post("/predict", files={"file": ("x", data)}, params=params)


def test_page_and_health(client):
    assert "Kinnow condition detector" in client.get("/").text
    assert client.get("/health").json() == {"status": "ok", "model_loaded": False}


def test_missing_model_is_503(client):
    r = upload(client, picture())
    assert r.status_code == 503 and "best.pt" in r.json()["detail"]


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_predict(ready, fmt):
    body = upload(ready, picture(fmt)).json()
    assert (body["width"], body["height"]) == (80, 60)
    assert body["detections"][0]["class"] == "Fungal"


def test_exif_rotation_is_applied(ready):
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    body = upload(ready, picture(exif=exif)).json()
    assert (body["width"], body["height"]) == (60, 80)


@pytest.mark.parametrize("data", [b"", b"not an image", picture()[:300], picture("GIF")])
def test_bad_files_are_400(ready, data):
    assert upload(ready, data).status_code == 400


def test_limits(ready, monkeypatch):
    monkeypatch.setattr(main, "MAX_BYTES", 10)
    assert upload(ready, picture()).status_code == 413
    monkeypatch.setattr(main, "MAX_BYTES", 10**6)
    monkeypatch.setattr(main, "MAX_PIXELS", 100)
    assert upload(ready, picture()).status_code == 413


def test_confidence_range(ready):
    assert upload(ready, picture(), conf=2).status_code == 422


@pytest.mark.parametrize("size", [(1280, 720), (720, 1280), (300, 300)])
def test_boxes_map_back_to_original(size):
    square, scale, left, top = fit_black(Image.new("RGB", size, "orange"))
    assert square.size == (640, 640)
    w, h = size
    box = [w * .25, h * .25, w * .75, h * .75]
    padded = [v * scale + (left, top)[i % 2] for i, v in enumerate(box)]
    assert box_to_original(padded, scale, left, top, w, h) == pytest.approx(box, abs=1)
    assert box_to_original([0, 0, 640, 640], scale, left, top, w, h) == [0, 0, w, h]
