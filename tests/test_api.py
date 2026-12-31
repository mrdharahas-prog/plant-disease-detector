"""Automated tests for the Plant Disease Detection API and multi-head v2 model."""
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

DEMO_EXPECTED_SUBSTRINGS = {
    "Bacterial_spot": "Bacterial_spot",
    "Early_blight": "Early_blight",
    "Late_blight": "Late_blight",
    "Leaf_Mold": "Leaf_Mold",
    "Septoria_leaf_spot": "Septoria_leaf_spot",
    "Spider_mites_Two-spotted_spider_mite": "Spider_mites",
    "Target_Spot": "Target_Spot",
    "Tomato_Yellow_Leaf_Curl_Virus": "Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato_mosaic_virus": "Tomato_mosaic_virus",
    "healthy": "healthy",
}


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(webapp_module.app)


def test_remedies_schema_complete() -> None:
    remedies = json.loads(REMEDIES_PATH.read_text(encoding="utf-8"))
    assert len(remedies) >= 38
    required = {"crop", "disease", "name", "status", "organic", "chemical", "prevention"}
    for label, entry in remedies.items():
        assert required.issubset(entry.keys()), f"Missing keys for {label}"
        assert entry["status"] in {"healthy", "diseased"}
        for field in ("organic", "chemical", "prevention"):
            assert isinstance(entry[field], list) and len(entry[field]) >= 1


def test_exported_classes_map_cleanly_to_remedies() -> None:
    classes = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    assert len(classes) == 66
    assert "Background___soil_or_other" in classes
    assert "Potato_root___dry_rot" in classes
    assert "Cinnamon_stem___RoughBark" in classes
    remedy = webapp_module.remedy_for("Tomato___Early_blight")
    assert remedy["crop"] == "Tomato"
    assert "mancozeb" in " ".join(remedy["chemical"]).lower()
    corn = webapp_module.remedy_for("Corn_(maize)___Common_rust_", part="fruit")
    assert corn["crop"] == "Corn (maize)"
    assert "Fruit" not in corn["name"]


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
    assert data["num_classes"] == 66
    assert data["multi_head"] is True
    assert "root" in data["part_classes"]
    assert "other_or_soil" in data["part_classes"]
    assert len(data["crops"]) >= 14

    classes_resp = client.get("/classes")
    assert classes_resp.status_code == 200
    payload = classes_resp.json()
    assert payload["count"] == 66
    assert len(payload["classes"]) == 66


def test_home_page_served(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Plant Disease Detector" in resp.text
    demo_resp = client.get("/demo/apple_scab_field.jpg")
    assert demo_resp.status_code == 200
    assert demo_resp.headers["content-type"].startswith("image/")


def test_api_index_entrypoint_exports_app() -> None:
    from api.index import app as vercel_app

    assert vercel_app is webapp_module.app


@pytest.mark.parametrize("img_path", sorted(DEMO_DIR.glob("*.jpg")), ids=lambda p: p.name)
def test_predict_demo_images_fast(client: TestClient, img_path: Path) -> None:
    stem = img_path.stem.rsplit("_", 1)[0]
    expected_token = DEMO_EXPECTED_SUBSTRINGS[stem]
    with img_path.open("rb") as f:
        resp = client.post("/predict?explain=false", files={"file": (img_path.name, f, "image/jpeg")})
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True, f"{img_path.name} rejected: {data}"
    assert expected_token.lower() in data["label"].lower(), (
        f"{img_path.name}: expected '{expected_token}' in '{data['label']}'"
    )
    assert data["part"] == "leaf"
    assert data["part_confidence"] >= 0.80
    assert data["confidence"] >= 0.60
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


def test_predict_rejects_blank_non_plant_image(client: TestClient) -> None:
    blue = Image.new("RGB", (300, 300), (30, 80, 220))
    buf = io.BytesIO()
    blue.save(buf, format="PNG")
    buf.seek(0)
    resp = client.post("/predict", files={"file": ("blue.png", buf, "image/png")})
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["ok"] is False
    assert "top3" not in payload


def test_predict_rejects_corrupt_file(client: TestClient) -> None:
    resp = client.post("/predict", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")})
    assert resp.status_code == 400


def test_predict_rejects_oversized_file(client: TestClient) -> None:
    big = b"\x00" * (10_000_001)
    resp = client.post("/predict", files={"file": ("big.jpg", big, "image/jpeg")})
    assert resp.status_code == 413


def test_predict_multi_combines_two_images(client: TestClient) -> None:
    p1 = DEMO_DIR / "Early_blight_1.jpg"
    p2 = DEMO_DIR / "Early_blight_2.jpg"
    with p1.open("rb") as f1, p2.open("rb") as f2:
        resp = client.post(
            "/predict-multi?explain=false",
            files=[
                ("files", (p1.name, f1, "image/jpeg")),
                ("files", (p2.name, f2, "image/jpeg")),
            ],
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["num_images"] == 2
    assert data["images_used"] == 2
    assert len(data["per_image"]) == 2
    assert "early_blight" in data["label"].lower()
    assert data["agreement"] == "2/2"


def test_favicon_exists() -> None:
    assert (PROJECT_ROOT / "public" / "favicon.svg").is_file()
