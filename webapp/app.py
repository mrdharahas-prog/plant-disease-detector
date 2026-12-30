"""Plant disease & multi-part detection API: FastAPI -> ONNX Runtime (CPU) -> remedy JSON.

Supports both:
  * Single-head ONNX (`logits`) — current 38-class PlantVillage leaf model.
  * Multi-head ONNX (`logits`, `part_logits`) — real-world leaf/stem/root/fruit/soil model.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("plant_disease_api")

APP_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = APP_ROOT.parent

MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "models" / "exported" / "model.onnx"))
CLASSES_PATH = Path(os.getenv("CLASSES_PATH", PROJECT_ROOT / "models" / "exported" / "classes.json"))
PART_CLASSES_PATH = Path(os.getenv("PART_CLASSES_PATH", PROJECT_ROOT / "models" / "exported" / "part_classes.json"))
REMEDIES_PATH = Path(os.getenv("REMEDIES_PATH", PROJECT_ROOT / "backend" / "knowledge_base" / "remedies.json"))
PUBLIC_DIR = PROJECT_ROOT / "public"

IMAGE_SIZE = 224
RESIZE_SHORT_SIDE = round(IMAGE_SIZE * 256 / 224)  # matches src/ml/data/dataset.py (256 -> crop 224)
MAX_UPLOAD_BYTES = 10_000_000
MIN_CONF = float(os.getenv("MIN_CONF", "0.60"))
BORDERLINE_CONF = float(os.getenv("BORDERLINE_CONF", "0.35"))
MIN_LEAF = float(os.getenv("MIN_LEAF", "0.15"))
REJECT_PART_CONF = float(os.getenv("REJECT_PART_CONF", "0.60"))

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_classes(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "classes" in data:
        data = data["classes"]
    if isinstance(data, list):
        return data
    if all(str(k).isdigit() for k in data):
        return [data[k] for k in sorted(data, key=int)]
    return sorted(data, key=data.get)


def _strip_source_prefix(label: str) -> str:
    return label.removeprefix("datasets___")


_CROP_KEYWORDS = (
    ("bell_pepper", "Bell pepper"),
    ("pepper", "Bell pepper"),
    ("apple", "Apple"),
    ("blueberry", "Blueberry"),
    ("cherry", "Cherry"),
    ("corn", "Corn (maize)"),
    ("grape", "Grape"),
    ("orange", "Orange (citrus)"),
    ("peach", "Peach"),
    ("potato", "Potato"),
    ("raspberry", "Raspberry"),
    ("soyabean", "Soybean"),
    ("soybean", "Soybean"),
    ("squash", "Squash"),
    ("strawberry", "Strawberry"),
    ("tomato", "Tomato"),
    ("roughbark", "Cinnamon (stem)"),
    ("stripecanker", "Cinnamon (stem)"),
)


def _infer_crop_from_label(clean: str, part: str | None = None) -> str:
    low = clean.lower().replace(" ", "_")
    for key, crop_name in _CROP_KEYWORDS:
        if key in low:
            return crop_name
    if part == "fruit" or clean.lower() in {"blossom", "buck", "catfaced", "crack", "anthracnose", "mold", "spot"}:
        return "Tomato (fruit)"
    return "Plant"


def fallback_remedy(label: str, part: str | None = None) -> dict:
    """Build a clean remedy entry when a Kaggle class has no custom entry in remedies.json."""
    clean = _strip_source_prefix(label)
    if "___" in clean:
        crop_raw, disease_raw = clean.split("___", 1)
        crop = crop_raw.replace("_", " ").strip()
    else:
        crop = _infer_crop_from_label(clean, part=part)
        disease_raw = clean
    disease = disease_raw.replace("_", " ").strip()
    if disease.lower() == "blossom":
        crop, disease = "Tomato (fruit)", "Blossom-end rot"
    elif disease.lower() == "roughbark":
        crop, disease = "Cinnamon (stem)", "Rough bark disease"
    elif disease.lower() == "stripecanker":
        crop, disease = "Cinnamon (stem)", "Stripe canker"
    elif disease.lower() == "buck":
        crop, disease = "Tomato (fruit)", "Buckeye rot"
    elif disease.lower() == "catfaced":
        crop, disease = "Tomato (fruit)", "Catfacing disorder"
    elif disease.lower() == "crack":
        crop, disease = "Tomato (fruit)", "Fruit cracking"
    elif disease.lower() == "anthracnose":
        crop, disease = "Tomato (fruit)", "Anthracnose"
    is_healthy = "healthy" in disease.lower()
    return {
        "crop": crop,
        "disease": disease,
        "name": f"{crop} — {disease}",
        "status": "healthy" if is_healthy else "diseased",
        "organic": ["No treatment needed."] if is_healthy else [
            "Isolate and remove severely affected plant tissue where practical.",
            "Improve airflow, drainage, and field sanitation.",
        ],
        "chemical": ["Do not spray."] if is_healthy else [
            "Consult your local agriculture officer for a labeled treatment matched to this crop and plant part."
        ],
        "prevention": [
            "Inspect leaves, stems, roots, and fruits weekly.",
            "Rotate crops and use certified disease-free planting material.",
        ],
    }


for required in (MODEL_PATH, CLASSES_PATH, REMEDIES_PATH):
    if not required.is_file():
        raise SystemExit(f"Missing required file: {required}")

CLASS_NAMES = load_classes(CLASSES_PATH)
REMEDIES: dict[str, dict] = json.loads(REMEDIES_PATH.read_text(encoding="utf-8"))

SESSION = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
INPUT_META = SESSION.get_inputs()[0]
INPUT_NAME = INPUT_META.name
OUTPUT_COUNT = len(SESSION.get_outputs())
MULTI_HEAD = OUTPUT_COUNT >= 2
DYNAMIC_BATCH = not isinstance(INPUT_META.shape[0], int) or INPUT_META.shape[0] != 1

if MULTI_HEAD and PART_CLASSES_PATH.is_file():
    PART_NAMES = load_classes(PART_CLASSES_PATH)
elif MULTI_HEAD:
    PART_NAMES = ["leaf", "stem", "root", "fruit", "other_or_soil"]
else:
    PART_NAMES = []

missing_remedies = [c for c in CLASS_NAMES if c not in REMEDIES]
if missing_remedies:
    logger.warning("No custom remedy entries for %d classes (fallback enabled): %s", len(missing_remedies), missing_remedies[:5])


def preprocess_pil(img: Image.Image) -> Image.Image:
    """Resize shorter side to 256 (preserving aspect ratio) then center-crop to 224x224."""
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError("Invalid image dimensions")
    scale = RESIZE_SHORT_SIDE / min(w, h)
    new_w = max(IMAGE_SIZE, round(w * scale))
    new_h = max(IMAGE_SIZE, round(h * scale))
    resized = img.resize((new_w, new_h), Image.BILINEAR)
    left = (new_w - IMAGE_SIZE) // 2
    top = (new_h - IMAGE_SIZE) // 2
    return resized.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))


def to_tensor_batch(images: list[np.ndarray]) -> np.ndarray:
    arr = np.stack(images, axis=0).astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(0, 3, 1, 2).astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    if logits.ndim == 1:
        if logits.min() >= 0.0 and abs(float(logits.sum()) - 1.0) < 1e-3:
            return logits
        shifted = logits - logits.max()
        exp = np.exp(shifted)
        return exp / exp.sum()
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def run_model_batch(images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray | None]:
    batch = to_tensor_batch(images)
    outputs = SESSION.run(None, {INPUT_NAME: batch})
    disease_out = outputs[0]
    if disease_out.shape[0] == 1 and disease_out[0].min() >= 0.0 and abs(float(disease_out[0].sum()) - 1.0) < 1e-3:
        disease_probs = disease_out
    else:
        disease_probs = softmax(disease_out)
    part_probs = softmax(outputs[1]) if (MULTI_HEAD and len(outputs) >= 2) else None
    return disease_probs, part_probs


def predict_batch(images: list[np.ndarray]) -> np.ndarray:
    disease_probs, _ = run_model_batch(images)
    return disease_probs


def leaf_fraction(img: Image.Image) -> float:
    """Share of yellow/green/brown pixels as a fast non-leaf pre-filter (single-head mode only)."""
    h, s, v = (np.asarray(c, dtype=np.int16) for c in img.convert("HSV").split())
    return float(((h >= 10) & (h <= 120) & (s > 50) & (v > 40)).mean())


def occlusion_map(img: Image.Image, target_idx: int, base_prob: float) -> str | None:
    """Grey out one 32x32 patch at a time; highlight patches causing a confidence drop."""
    arr = np.asarray(img)
    grid = 7
    patch = IMAGE_SIZE // grid
    occluded: list[np.ndarray] = []
    for r in range(grid):
        for c in range(grid):
            copy = arr.copy()
            copy[r * patch : (r + 1) * patch, c * patch : (c + 1) * patch] = 128
            occluded.append(copy)

    if DYNAMIC_BATCH:
        probs_grid = predict_batch(occluded)[:, target_idx]
    else:
        probs_grid = np.array([predict_batch([item])[0, target_idx] for item in occluded], dtype=np.float32)

    heat = np.maximum(0.0, base_prob - probs_grid).reshape(grid, grid)
    if float(heat.max()) < 0.02:
        return None
    mask = Image.fromarray((heat / heat.max() * 170).astype(np.uint8)).resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR
    )
    overlay = Image.composite(Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (255, 0, 0)), img, mask)
    buf = io.BytesIO()
    overlay.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def remedy_for(label: str, part: str | None = None) -> dict:
    clean = _strip_source_prefix(label)
    if label in REMEDIES:
        return REMEDIES[label]
    if clean in REMEDIES:
        return REMEDIES[clean]
    return fallback_remedy(label, part=part)


def supported_crops() -> list[str]:
    crops = {remedy_for(label)["crop"] for label in CLASS_NAMES if not label.startswith("Background___")}
    return sorted(crops)


app = FastAPI(title="Plant Disease Detector", version="2.1.0")
if (PUBLIC_DIR / "demo").is_dir():
    app.mount("/demo", StaticFiles(directory=str(PUBLIC_DIR / "demo")), name="demo")


@app.get("/")
def home() -> FileResponse:
    return FileResponse(PUBLIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "num_classes": len(CLASS_NAMES),
        "crops": supported_crops(),
        "model_path": MODEL_PATH.name,
        "multi_head": MULTI_HEAD,
        "part_classes": PART_NAMES,
        "dynamic_batch": DYNAMIC_BATCH,
    }


@app.get("/classes")
def list_classes() -> dict:
    return {
        "count": len(CLASS_NAMES),
        "crops": supported_crops(),
        "part_classes": PART_NAMES,
        "classes": [
            {
                "label": label,
                "crop": remedy_for(label)["crop"],
                "disease": remedy_for(label)["disease"],
                "status": remedy_for(label)["status"],
            }
            for label in CLASS_NAMES
        ],
    }


UPLOAD_FILE = File(...)
EXPLAIN_QUERY = Query(True, description="Include base64 occlusion sensitivity heatmap.")


@app.post("/predict")
def predict(
    file: UploadFile = UPLOAD_FILE,
    explain: bool = EXPLAIN_QUERY,
) -> dict:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB.")
    try:
        raw_img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "That file is not a readable image.")

    img = preprocess_pil(raw_img)

    # Single-head leaf-only model keeps the fast HSV pre-filter; multi-head uses the learned part head.
    if not MULTI_HEAD and leaf_fraction(img) < MIN_LEAF:
        return {
            "ok": False,
            "reason": "This does not look like a leaf. Take a close photo of one plant leaf filling the frame.",
        }

    probs, part_probs = run_model_batch([np.asarray(img)])
    probs_row = probs[0]
    if len(probs_row) != len(CLASS_NAMES):
        raise HTTPException(500, "classes.json does not match the model output size.")

    detected_part: str | None = None
    part_conf: float | None = None
    if part_probs is not None and PART_NAMES:
        p_idx = int(part_probs[0].argmax())
        detected_part = PART_NAMES[p_idx] if p_idx < len(PART_NAMES) else None
        part_conf = float(part_probs[0, p_idx])
        if detected_part == "other_or_soil" and part_conf >= REJECT_PART_CONF:
            return {
                "ok": False,
                "part": detected_part,
                "part_confidence": part_conf,
                "reason": "This looks like soil or background rather than an infected plant leaf, stem, root, or fruit.",
            }

    idx = int(probs_row.argmax())
    label = CLASS_NAMES[idx]
    confidence = float(probs_row[idx])
    if confidence < BORDERLINE_CONF:
        return {
            "ok": False,
            "reason": (
                "This does not appear to be a supported plant leaf, stem, or fruit. "
                "Please upload a clear photo of an affected plant part."
            ),
        }
    if confidence < MIN_CONF:
        return {
            "ok": False,
            "part": detected_part,
            "part_confidence": part_conf,
            "reason": (
                f"Low confidence ({confidence * 100:.1f}%). "
                "Retake the photo in daylight focusing on the affected plant part."
            ),
            "top3": [
                {
                    "label": CLASS_NAMES[int(i)],
                    "name": remedy_for(CLASS_NAMES[int(i)], part=detected_part)["name"],
                    "crop": remedy_for(CLASS_NAMES[int(i)], part=detected_part)["crop"],
                    "p": float(probs_row[int(i)]),
                }
                for i in probs_row.argsort()[::-1][:3]
            ],
        }

    remedy = remedy_for(label, part=detected_part)
    top = [int(i) for i in probs_row.argsort()[::-1][:3]]
    heatmap = occlusion_map(img, idx, confidence) if explain else None
    logger.info("Predicted %s (%.1f%%) part=%s explain=%s", label, confidence * 100, detected_part, explain)

    return {
        "ok": True,
        "label": label,
        "crop": remedy["crop"],
        "disease": remedy["disease"],
        "status": remedy["status"],
        "part": detected_part,
        "part_confidence": part_conf,
        "confidence": confidence,
        "remedy": remedy,
        "top3": [
            {
                "label": CLASS_NAMES[i],
                "name": remedy_for(CLASS_NAMES[i], part=detected_part)["name"],
                "crop": remedy_for(CLASS_NAMES[i], part=detected_part)["crop"],
                "p": float(probs_row[i]),
            }
            for i in top
        ],
        "heatmap": heatmap,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
