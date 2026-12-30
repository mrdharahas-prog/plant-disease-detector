"""
Export a trained single-head or multi-head checkpoint to ONNX (dynamic batch size)
and verify numerical parity against PyTorch.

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

from src.ml.data.part_mapping import PART_CLASSES
from src.ml.evaluation.evaluate import load_checkpoint
from src.ml.models.mobilenet import build_classifier
from src.ml.utils.config import PROJECT_ROOT, load_config


def export_to_onnx(
    checkpoint: Path,
    classes_path: Path,
    out_path: Path,
    image_size: int = 224,
    arch: str | None = None,
    multi_head: bool | None = None,
) -> None:
    classes = json.loads(classes_path.read_text(encoding="utf-8"))
    state_dict, meta = load_checkpoint(checkpoint, torch.device("cpu"))

    inferred_multi = "disease_head.weight" in state_dict
    is_multi = bool(meta.get("multi_head", inferred_multi)) if multi_head is None else multi_head
    model_arch = arch or str(meta.get("arch", "efficientnet_b0" if "backbone.features.0.0.weight" in state_dict and "disease_head.weight" in state_dict else "mobilenet_v2"))
    dropout = float(meta.get("dropout", 0.3))
    num_parts = int(meta.get("num_parts", len(PART_CLASSES) if is_multi else 0))

    model = build_classifier(
        arch=model_arch,
        num_classes=len(classes),
        num_parts=num_parts,
        pretrained=False,
        dropout=dropout,
        multi_head=is_multi,
    )
    model.load_state_dict(state_dict)
    model.eval()

    dummy = torch.randn(2, 3, image_size, image_size)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if is_multi:
        output_names = ["logits", "part_logits"]
        dynamic_axes = {
            "input": {0: "batch"},
            "logits": {0: "batch"},
            "part_logits": {0: "batch"},
        }
    else:
        output_names = ["logits"]
        dynamic_axes = {"input": {0: "batch"}, "logits": {0: "batch"}}

    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        dynamo=False,
    )

    with torch.inference_mode():
        pt_out = model(dummy)
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {"input": dummy.numpy()})

    if is_multi:
        diff_d = float(np.max(np.abs(pt_out[0].numpy() - ort_out[0])))
        diff_p = float(np.max(np.abs(pt_out[1].numpy() - ort_out[1])))
        print(f"Exported multi-head {model_arch} -> {out_path} | max diff disease={diff_d:.6f}, part={diff_p:.6f}")
        (out_path.parent / "part_classes.json").write_text(
            json.dumps(PART_CLASSES[:num_parts], indent=2), encoding="utf-8"
        )
    else:
        diff = float(np.max(np.abs(pt_out.numpy() - ort_out[0])))
        print(f"Exported single-head {model_arch} -> {out_path} | max abs diff={diff:.6f}")

    meta_out = {
        "arch": model_arch,
        "multi_head": is_multi,
        "num_classes": len(classes),
        "num_parts": num_parts,
        "image_size": image_size,
        "output_names": output_names,
    }
    (out_path.parent / "model_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained checkpoint to ONNX")
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default="models/checkpoints/best_model.pt")
    parser.add_argument("--classes", default="models/exported/classes.json")
    parser.add_argument("--output", default="models/exported/model.onnx")
    parser.add_argument("--arch", default=None, choices=["mobilenet_v2", "efficientnet_b0"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    export_to_onnx(
        PROJECT_ROOT / args.checkpoint,
        PROJECT_ROOT / args.classes,
        PROJECT_ROOT / args.output,
        int(cfg["data"]["image_size"]),
        arch=args.arch,
    )


if __name__ == "__main__":
    main()
