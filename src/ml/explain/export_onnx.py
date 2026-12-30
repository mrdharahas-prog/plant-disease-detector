"""
Export a trained MobileNetV2 checkpoint to ONNX (dynamic batch size) and verify parity.

Run from project root:
    python -m src.ml.explain.export_onnx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from src.ml.evaluation.evaluate import load_state_dict_compat
from src.ml.models.mobilenet import build_mobilenet_v2
from src.ml.utils.config import PROJECT_ROOT, load_config


def export_to_onnx(checkpoint: Path, classes_path: Path, out_path: Path, image_size: int = 224) -> None:
    classes = json.loads(classes_path.read_text(encoding="utf-8"))
    model = build_mobilenet_v2(num_classes=len(classes), pretrained=False)
    model.load_state_dict(load_state_dict_compat(checkpoint, torch.device("cpu")))
    model.eval()

    dummy = torch.randn(1, 3, image_size, image_size)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )

    with torch.inference_mode():
        pt_out = model(dummy).numpy()
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {"input": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"Exported {out_path} | max abs diff vs PyTorch: {max_diff:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MobileNetV2 checkpoint to ONNX")
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default="models/checkpoints/best_model.pt")
    parser.add_argument("--classes", default="models/exported/classes.json")
    parser.add_argument("--output", default="models/exported/model.onnx")
    args = parser.parse_args()

    cfg = load_config(args.config)
    export_to_onnx(
        PROJECT_ROOT / args.checkpoint,
        PROJECT_ROOT / args.classes,
        PROJECT_ROOT / args.output,
        int(cfg["data"]["image_size"]),
    )


if __name__ == "__main__":
    main()
