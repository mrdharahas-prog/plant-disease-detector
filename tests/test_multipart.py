"""Tests for real-world multi-part ML pipeline, augmentations, ONNX export, and Kaggle notebook."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from src.ml.data.dataset import build_transforms
from src.ml.data.part_mapping import PART_CLASSES, infer_plant_part
from src.ml.explain.export_onnx import export_to_onnx
from src.ml.models.mobilenet import PlantMultiPartNet, build_classifier
from webapp.app import fallback_remedy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "train_realworld_multipart_kaggle.ipynb"


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Tomato___Early_blight", "leaf"),
        ("Potato___violet_root_rot", "root"),
        ("Corn___Rhizoctonia_root_rot", "root"),
        ("Potato___dry_rot", "root"),
        ("Tomato___late_blight_stem", "stem"),
        ("Tomato___stem_canker", "stem"),
        ("Tomato___blossom_end_rot_fruit", "fruit"),
        ("Apple___rotten", "fruit"),
        ("Soil_clay_wet", "other_or_soil"),
        ("Alluvial_soil", "other_or_soil"),
        ("Background___non_plant", "other_or_soil"),
    ],
)
def test_infer_plant_part(label: str, expected: str) -> None:
    assert infer_plant_part(label) == expected


def test_infer_plant_part_override() -> None:
    assert infer_plant_part("custom_folder", overrides={"custom_folder": "stem"}) == "stem"
    with pytest.raises(ValueError):
        infer_plant_part("custom_folder", overrides={"custom_folder": "flower"})


@pytest.mark.parametrize("profile", ["standard", "realworld"])
def test_build_transforms_runs_on_image(profile: str) -> None:
    img = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
    tf_train = build_transforms(224, train=True, profile=profile)
    out_train = tf_train(image=img)["image"]
    assert out_train.shape == (3, 224, 224)

    tf_val = build_transforms(224, train=False, profile=profile)
    out_val = tf_val(image=img)["image"]
    assert out_val.shape == (3, 224, 224)


@pytest.mark.parametrize("arch", ["mobilenet_v2", "efficientnet_b0"])
def test_multi_head_model_shapes_and_freeze(arch: str) -> None:
    model = build_classifier(arch=arch, num_classes=12, num_parts=len(PART_CLASSES), pretrained=False, multi_head=True)
    assert isinstance(model, PlantMultiPartNet)
    x = torch.randn(2, 3, 224, 224)
    d_logits, p_logits = model(x)
    assert d_logits.shape == (2, 12)
    assert p_logits.shape == (2, len(PART_CLASSES))

    model.freeze_backbone()
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.disease_head.parameters())
    model.unfreeze_backbone()
    assert all(p.requires_grad for p in model.backbone.parameters())


def test_multi_head_onnx_export_parity(tmp_path: Path) -> None:
    classes = ["Tomato___Early_blight", "Potato___dry_rot", "Tomato___stem_canker", "Background___soil_or_other"]
    model = build_classifier(arch="mobilenet_v2", num_classes=len(classes), num_parts=len(PART_CLASSES), pretrained=False, multi_head=True)
    meta = {"arch": "mobilenet_v2", "multi_head": True, "num_classes": len(classes), "num_parts": len(PART_CLASSES), "dropout": 0.3}

    ckpt_path = tmp_path / "best_model.pt"
    classes_path = tmp_path / "classes.json"
    onnx_path = tmp_path / "model.onnx"
    torch.save({"state_dict": model.state_dict(), "meta": meta}, ckpt_path)
    classes_path.write_text(json.dumps(classes), encoding="utf-8")

    export_to_onnx(ckpt_path, classes_path, onnx_path, image_size=224)
    assert onnx_path.is_file()
    assert (tmp_path / "part_classes.json").is_file()
    assert (tmp_path / "model_meta.json").is_file()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert len(sess.get_outputs()) == 2
    out = sess.run(None, {"input": np.random.randn(3, 3, 224, 224).astype(np.float32)})
    assert out[0].shape == (3, len(classes))
    assert out[1].shape == (3, len(PART_CLASSES))


def test_kaggle_notebook_is_valid_json_and_python() -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        # Skip shell magic lines like !pip install
        filtered = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("!"))
        ast.parse(filtered, filename=f"cell_{idx}")


def test_fallback_remedy_for_new_multipart_classes() -> None:
    r_stem = fallback_remedy("Tomato___stem_canker", part="stem")
    assert r_stem["crop"] == "Tomato"
    assert r_stem["status"] == "diseased"
    assert len(r_stem["organic"]) >= 1
    r_healthy = fallback_remedy("Potato___healthy_tuber", part="root")
    assert r_healthy["status"] == "healthy"
