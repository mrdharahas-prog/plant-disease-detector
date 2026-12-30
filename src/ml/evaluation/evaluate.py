"""
Evaluate a trained MobileNetV2 checkpoint on the test split.

Run from project root:
    python -m src.ml.evaluation.evaluate --checkpoint models/checkpoints/best_model.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from src.ml.data.dataset import get_dataloaders
from src.ml.models.mobilenet import build_mobilenet_v2
from src.ml.utils.config import PROJECT_ROOT, load_config


def load_state_dict_compat(path: Path, device: torch.device) -> dict:
    obj = torch.load(path, map_location=device, weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj:
        return obj["state_dict"]
    if isinstance(obj, dict) and "model_state_dict" in obj:
        return obj["model_state_dict"]
    return obj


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
    loaders, class_to_idx = get_dataloaders(cfg)
    classes = [name for name, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]

    model = build_mobilenet_v2(num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(load_state_dict_compat(PROJECT_ROOT / args.checkpoint, device))
    model.eval()

    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.inference_mode():
        for images, labels in tqdm(loaders["test"], desc="test"):
            logits = model(images.to(device, non_blocking=True))
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
            y_true.extend(labels.tolist())

    report_text = classification_report(y_true, y_pred, target_names=classes, digits=4)
    print(report_text)

    reports_dir = PROJECT_ROOT / cfg["paths"]["reports_dir"]
    (reports_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics" / "classification_report.txt").write_text(report_text, encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, classes, reports_dir / "figures" / "confusion_matrix.png")


if __name__ == "__main__":
    main()
