"""Automated tests for the Plant Disease Detection API and 38-class knowledge base."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from webapp import app as webapp_module

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASSES_PATH = PROJECT_ROOT / "models" / "exported" / "classes.json"
REMEDIES_PATH = PROJECT_ROOT / "backend" / "knowledge_base" / "remedies.json"
DEMO_DIR = PROJECT_ROOT / "Demo"

DEMO_EXPECTED_LABELS = {
    "Bacterial_spot": "Tomato___Bacterial_spot",
    "Early_blight": "Tomato___Early_blight",
    "Late_blight": "Tomato___Late_blight",
    "Leaf_Mold": "Tomato___Leaf_Mold",
    "Septoria_leaf_spot": "Tomato___Septoria_leaf_spot",
    "Spider_mites_Two-spotted_spider_mite": "Tomato___Spider_mites Two-spotted_spider_mite",
    "Target_Spot": "Tomato___Target_Spot",
    "Tomato_Yellow_Leaf_Curl_Virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato_mosaic_virus": "Tomato___Tomato_mosaic_virus",
    "healthy": "Tomato___healthy",
}


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(webapp_module.app)


def test_remedies_match_all_classes() -> None:
    classes = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    remedies = json.loads(REMEDIES_PATH.read_text(encoding="utf-8"))
    assert len(classes) == 38
    assert set(classes) == set(remedies.keys())
    required = {"crop", "disease", "name", "status", "organic", "chemical", "prevention"}
    for label, entry in remedies.items():
        assert required.issubset(entry.keys()), f"Missing keys for {label}"
        assert entry["status"] in {"healthy", "diseased"}
        for field in ("organic", "chemical", "prevention"):
            assert isinstance(entry[field], list) and len(entry[field]) >= 1


def test_preprocess_pil_aspect_ratio_and_size() -> None:
    wide = Image.new("RGB", (800, 400), (40, 140, 40))
    tall = Image.new("RGB", (300, 900), (40, 140, 40))
    assert webapp_module.preprocess_pil(wide).size == (224, 224)
    assert webapp_module.preprocess_pil(tall).size == (224, 224)


def test_health_and_classes_endpoints(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    data = health.json()
    assert data["status"] == "ok"
    assert data["num_classes"] == 38
    assert len(data["crops"]) == 14

    classes_resp = client.get("/classes")
    assert classes_resp.status_code == 200
    payload = classes_resp.json()
    assert payload["count"] == 38
    assert len(payload["classes"]) == 38


def test_home_page_served(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Plant Disease Detector" in resp.text
    demo_resp = client.get("/demo/healthy_1.jpg")
    assert demo_resp.status_code == 200
    assert demo_resp.headers["content-type"].startswith("image/")


def test_api_index_entrypoint_exports_app() -> None:
    from api.index import app as vercel_app

    assert vercel_app is webapp_module.app


@pytest.mark.parametrize("img_path", sorted(DEMO_DIR.glob("*.jpg")), ids=lambda p: p.name)
def test_predict_demo_images_fast(client: TestClient, img_path: Path) -> None:
    stem = img_path.stem.rsplit("_", 1)[0]
    expected_label = DEMO_EXPECTED_LABELS[stem]
    with img_path.open("rb") as f:
        resp = client.post("/predict?explain=false", files={"file": (img_path.name, f, "image/jpeg")})
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True, f"{img_path.name} rejected: {data}"
    assert data["label"] == expected_label, f"{img_path.name}: expected {expected_label}, got {data['label']}"
    assert data["confidence"] >= 0.70
    assert len(data["top3"]) == 3
    assert data["heatmap"] is None


def test_predict_includes_heatmap_when_explain_true(client: TestClient) -> None:
    sample = DEMO_DIR / "Early_blight_1.jpg"
    with sample.open("rb") as f:
        resp = client.post("/predict?explain=true", files={"file": (sample.name, f, "image/jpeg")})
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["heatmap"] is None or data["heatmap"].startswith("data:image/png;base64,")


def test_predict_rejects_non_leaf_image(client: TestClient) -> None:
    blue = Image.new("RGB", (300, 300), (30, 80, 220))
    buf = io.BytesIO()
    blue.save(buf, format="PNG")
    buf.seek(0)
    resp = client.post("/predict", files={"file": ("blue.png", buf, "image/png")})
    assert resp.status_code == 200
    assert resp.json()["ok"] is False


def test_predict_rejects_corrupt_file(client: TestClient) -> None:
    resp = client.post("/predict", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")})
    assert resp.status_code == 400


def test_predict_rejects_oversized_file(client: TestClient) -> None:
    big = b"\x00" * (10_000_001)
    resp = client.post("/predict", files={"file": ("big.jpg", big, "image/jpeg")})
    assert resp.status_code == 413
