"""
Train MobileNetV2 on the stratified split manifests produced by src.ml.data.split_dataset.

Run from project root:
    python -m src.ml.training.train --epochs 15 --lr 3e-4
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import f1_score
from torch import nn
from tqdm import tqdm

from src.ml.data.dataset import get_dataloaders
from src.ml.models.mobilenet import build_mobilenet_v2
from src.ml.utils.config import PROJECT_ROOT, load_config, seed_everything


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []
    amp_enabled = device.type == "cuda"

    for images, labels in tqdm(loader, leave=False, desc="train" if training else "val"):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                if scaler is not None and amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        total_loss += float(loss.item()) * images.size(0)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    n = len(all_labels)
    avg_loss = total_loss / max(n, 1)
    acc = sum(p == y for p, y in zip(all_preds, all_labels)) / max(n, 1)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    return avg_loss, acc, float(macro_f1)


def save_curves(history: list[dict], out_path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, [r["train_loss"] for r in history], label="train_loss")
    axes[0].plot(epochs, [r["val_loss"] for r in history], label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()

    axes[1].plot(epochs, [r["train_acc"] for r in history], label="train_acc")
    axes[1].plot(epochs, [r["val_acc"] for r in history], label="val_acc")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MobileNetV2 plant disease classifier")
    parser.add_argument("--config", default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["project"]["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaders, class_to_idx = get_dataloaders(cfg)
    classes = [name for name, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]

    model = build_mobilenet_v2(num_classes=len(classes), pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    ckpt_dir = PROJECT_ROOT / cfg["paths"]["models_dir"] / "checkpoints"
    exported_dir = PROJECT_ROOT / cfg["paths"]["models_dir"] / "exported"
    reports_dir = PROJECT_ROOT / cfg["paths"]["reports_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    exported_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics").mkdir(parents=True, exist_ok=True)

    with (exported_dir / "classes.json").open("w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)

    best_f1 = -1.0
    history: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, _ = run_epoch(model, loaders["train"], criterion, device, optimizer, scaler)
        val_loss, val_acc, val_f1 = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "val_f1": val_f1,
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
            f"train_acc={train_acc:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}"
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), ckpt_dir / "best_model.pt")

    hist_path = reports_dir / "metrics" / "history.csv"
    with hist_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    save_curves(history, reports_dir / "figures" / "curves.png")
    print(f"Best val macro F1: {best_f1:.4f} -> {ckpt_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()
