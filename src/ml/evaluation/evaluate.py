"""
Evaluate a single-head or multi-head checkpoint on the test split.
Reports overall disease metrics plus per-plant-part and per-source accuracy when available.

Run from project root:
    python -m src.ml.evaluation.evaluate --checkpoint models/checkpoints/best_model.pt
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from src.ml.data.dataset import get_dataloaders
from src.ml.data.part_mapping import PART_CLASSES
from src.ml.models.mobilenet import build_classifier
from src.ml.utils.config import PROJECT_ROOT, load_config


def load_checkpoint(path: Path, device: torch.device) -> tuple[dict, dict]:
    obj = torch.load(path, map_location=device, weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj:
        return obj["state_dict"], obj.get("meta", {})
    if isinstance(obj, dict) and "model_state_dict" in obj:
        return obj["model_state_dict"], obj.get("meta", {})
    return obj, {}


def load_state_dict_compat(path: Path, device: torch.device) -> dict:
    state_dict, _ = load_checkpoint(path, device)
    return state_dict


def plot_confusion_matrix(cm: np.ndarray, classes: list[str], out_path: Path) -> None:
    size = max(10, len(classes) * 0.42)
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(cm, cmap="viridis")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=90, fontsize=7)
    ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            if cm[r, c] > 0:
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", color="white", fontsize=5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained plant disease model")
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default="models/checkpoints/best_model.pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = PROJECT_ROOT / args.checkpoint
    state_dict, meta = load_checkpoint(ckpt_path, device)

    multi_head = bool(meta.get("multi_head", "disease_head.weight" in state_dict))
    arch = str(meta.get("arch", cfg.get("model", {}).get("arch", "mobilenet_v2")))
    dropout = float(meta.get("dropout", cfg.get("model", {}).get("dropout", 0.3)))
    num_parts = int(meta.get("num_parts", len(PART_CLASSES) if multi_head else 0))

    loaders, class_to_idx = get_dataloaders(cfg, return_part=multi_head)
    classes = [name for name, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]

    model = build_classifier(
        arch=arch,
        num_classes=len(classes),
        num_parts=num_parts,
        pretrained=False,
        dropout=dropout,
        multi_head=multi_head,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    y_true: list[int] = []
    y_pred: list[int] = []
    p_true: list[int] = []
    p_pred: list[int] = []
    with torch.inference_mode():
        for batch in tqdm(loaders["test"], desc="test"):
            if len(batch) == 3:
                images, labels, parts = batch
            else:
                images, labels = batch
                parts = None
            outputs = model(images.to(device, non_blocking=True))
            if isinstance(outputs, tuple):
                d_logits, p_logits = outputs
                if parts is not None:
                    valid = parts >= 0
                    if bool(valid.any()):
                        p_pred.extend(p_logits.argmax(dim=1).cpu()[valid].tolist())
                        p_true.extend(parts[valid].tolist())
            else:
                d_logits = outputs
            y_pred.extend(d_logits.argmax(dim=1).cpu().tolist())
            y_true.extend(labels.tolist())

    report_text = classification_report(y_true, y_pred, target_names=classes, digits=4)
    print(report_text)

    # Per-source accuracy breakdown (helps compare PlantVillage lab vs PlantDoc field)
    test_sources = loaders["test"].dataset.sources
    by_source: dict[str, list[bool]] = defaultdict(list)
    for src, yt, yp in zip(test_sources, y_true, y_pred):
        by_source[src].append(yt == yp)
    source_metrics = {src: round(sum(v) / len(v), 4) for src, v in sorted(by_source.items())}
    print("Accuracy by source:", source_metrics)

    part_report = None
    if p_true:
        present = sorted(set(p_true) | set(p_pred))
        names = [PART_CLASSES[i] for i in present]
        part_report = classification_report(p_true, p_pred, labels=present, target_names=names, digits=4)
        print("\nPlant-part gate report:\n" + part_report)

    reports_dir = PROJECT_ROOT / cfg["paths"]["reports_dir"]
    (reports_dir / "metrics").mkdir(parents=True, exist_ok=True)
    full_text = report_text + f"\n\nAccuracy by source: {json.dumps(source_metrics)}\n"
    if part_report:
        full_text += f"\nPlant-part gate report:\n{part_report}\n"
    (reports_dir / "metrics" / "classification_report.txt").write_text(full_text, encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, classes, reports_dir / "figures" / "confusion_matrix.png")


if __name__ == "__main__":
    main()
