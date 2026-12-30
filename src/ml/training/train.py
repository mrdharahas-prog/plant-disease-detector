"""
Two-stage multi-head training for real-world plant disease & plant-part classification.

Stage 1 (warmup):  freeze backbone, train disease + plant-part heads.
Stage 2 (finetune): unfreeze backbone, cosine LR schedule with AMP + label smoothing.

Run from project root:
    python -m src.ml.training.train --arch efficientnet_b0 --epochs 20 --warmup-epochs 3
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
from src.ml.data.part_mapping import PART_CLASSES
from src.ml.models.mobilenet import PlantMultiPartNet, build_classifier
from src.ml.utils.config import PROJECT_ROOT, load_config, seed_everything


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    disease_criterion: nn.Module,
    part_criterion: nn.Module | None,
    part_loss_weight: float,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []
    part_correct = 0
    part_total = 0
    amp_enabled = device.type == "cuda"

    for batch in tqdm(loader, leave=False, desc="train" if training else "val"):
        if len(batch) == 3:
            images, labels, parts = batch
            parts = parts.to(device, non_blocking=True)
        else:
            images, labels = batch
            parts = None

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                outputs = model(images)
                if isinstance(outputs, tuple):
                    disease_logits, part_logits = outputs
                    loss = disease_criterion(disease_logits, labels)
                    if part_criterion is not None and parts is not None and bool((parts >= 0).any()):
                        loss = loss + part_loss_weight * part_criterion(part_logits, parts)
                else:
                    disease_logits, part_logits = outputs, None
                    loss = disease_criterion(disease_logits, labels)

            if training:
                if scaler is not None and amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        total_loss += float(loss.item()) * images.size(0)
        all_preds.extend(disease_logits.argmax(dim=1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

        if part_logits is not None and parts is not None:
            valid = parts >= 0
            if bool(valid.any()):
                part_correct += int((part_logits.argmax(dim=1)[valid] == parts[valid]).sum().item())
                part_total += int(valid.sum().item())

    n = max(len(all_labels), 1)
    return {
        "loss": total_loss / n,
        "acc": sum(p == y for p, y in zip(all_preds, all_labels)) / n,
        "f1": float(f1_score(all_labels, all_preds, average="macro")),
        "part_acc": (part_correct / part_total) if part_total > 0 else -1.0,
    }


def save_curves(history: list[dict], out_path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    has_part = any(r.get("val_part_acc", -1.0) >= 0 for r in history)
    ncols = 3 if has_part else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 4))

    axes[0].plot(epochs, [r["train_loss"] for r in history], label="train_loss")
    axes[0].plot(epochs, [r["val_loss"] for r in history], label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()

    axes[1].plot(epochs, [r["train_acc"] for r in history], label="train_acc")
    axes[1].plot(epochs, [r["val_acc"] for r in history], label="val_acc")
    axes[1].plot(epochs, [r["val_f1"] for r in history], label="val_macro_f1", linestyle="--")
    axes[1].set_title("Disease Accuracy & F1")
    axes[1].set_xlabel("epoch")
    axes[1].legend()

    if has_part:
        axes[2].plot(epochs, [r["train_part_acc"] for r in history], label="train_part_acc")
        axes[2].plot(epochs, [r["val_part_acc"] for r in history], label="val_part_acc")
        axes[2].set_title("Plant-Part Gate Accuracy")
        axes[2].set_xlabel("epoch")
        axes[2].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train single- or multi-head real-world plant classifier")
    parser.add_argument("--config", default=None)
    parser.add_argument("--arch", default=None, choices=["mobilenet_v2", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--label-smoothing", type=float, default=None)
    parser.add_argument("--part-loss-weight", type=float, default=None)
    parser.add_argument("--augmentation", default=None, choices=["standard", "realworld"])
    parser.add_argument("--single-head", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["project"]["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})

    arch = args.arch or str(model_cfg.get("arch", "efficientnet_b0"))
    dropout = float(model_cfg.get("dropout", 0.3))
    multi_head = (not args.single_head) and bool(model_cfg.get("multi_head", True))
    epochs = int(args.epochs if args.epochs is not None else train_cfg.get("epochs", 20))
    warmup_epochs = int(
        args.warmup_epochs if args.warmup_epochs is not None else train_cfg.get("warmup_epochs", 3)
    )
    lr = float(args.lr if args.lr is not None else train_cfg.get("lr", 3e-4))
    weight_decay = float(
        args.weight_decay if args.weight_decay is not None else train_cfg.get("weight_decay", 1e-4)
    )
    label_smoothing = float(
        args.label_smoothing if args.label_smoothing is not None else train_cfg.get("label_smoothing", 0.1)
    )
    part_loss_weight = float(
        args.part_loss_weight if args.part_loss_weight is not None else train_cfg.get("part_loss_weight", 0.4)
    )

    loaders, class_to_idx = get_dataloaders(
        cfg,
        return_part=multi_head,
        profile_override=args.augmentation,
    )
    classes = [name for name, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]

    model = build_classifier(
        arch=arch,
        num_classes=len(classes),
        num_parts=len(PART_CLASSES) if multi_head else 0,
        pretrained=not args.no_pretrained,
        dropout=dropout,
        multi_head=multi_head,
    ).to(device)

    disease_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    part_criterion = nn.CrossEntropyLoss(ignore_index=-1) if multi_head else None
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    if multi_head and warmup_epochs > 0 and isinstance(model, PlantMultiPartNet):
        model.freeze_backbone()
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr * 3.0,
            weight_decay=weight_decay,
        )
        scheduler = None
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    ckpt_dir = PROJECT_ROOT / cfg["paths"]["models_dir"] / "checkpoints"
    exported_dir = PROJECT_ROOT / cfg["paths"]["models_dir"] / "exported"
    reports_dir = PROJECT_ROOT / cfg["paths"]["reports_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    exported_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics").mkdir(parents=True, exist_ok=True)

    with (exported_dir / "classes.json").open("w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)
    if multi_head:
        with (exported_dir / "part_classes.json").open("w", encoding="utf-8") as f:
            json.dump(PART_CLASSES, f, indent=2)

    meta = {
        "arch": arch,
        "multi_head": multi_head,
        "num_classes": len(classes),
        "num_parts": len(PART_CLASSES) if multi_head else 0,
        "image_size": int(cfg["data"]["image_size"]),
        "augmentation_profile": args.augmentation or str(cfg["data"].get("augmentation_profile", "realworld")),
        "dropout": dropout,
    }
    with (exported_dir / "model_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    best_f1 = -1.0
    history: list[dict] = []
    for epoch in range(1, epochs + 1):
        if multi_head and epoch == warmup_epochs + 1 and isinstance(model, PlantMultiPartNet):
            model.unfreeze_backbone()
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(epochs - warmup_epochs, 1)
            )
            print(f"--- Stage 2: Unfroze {arch} backbone at epoch {epoch} (lr={lr}) ---")

        tr = run_epoch(model, loaders["train"], disease_criterion, part_criterion, part_loss_weight, device, optimizer, scaler)
        va = run_epoch(model, loaders["val"], disease_criterion, part_criterion, part_loss_weight, device)
        if scheduler is not None:
            scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": tr["loss"],
            "val_loss": va["loss"],
            "train_acc": tr["acc"],
            "val_acc": va["acc"],
            "val_f1": va["f1"],
            "train_part_acc": tr["part_acc"],
            "val_part_acc": va["part_acc"],
        }
        history.append(row)
        part_msg = f" val_part_acc={va['part_acc']:.4f}" if va["part_acc"] >= 0 else ""
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss={tr['loss']:.4f} val_loss={va['loss']:.4f} | "
            f"train_acc={tr['acc']:.4f} val_acc={va['acc']:.4f} val_f1={va['f1']:.4f}{part_msg}"
        )
        if va["f1"] > best_f1:
            best_f1 = va["f1"]
            torch.save({"state_dict": model.state_dict(), "meta": meta}, ckpt_dir / "best_model.pt")

    hist_path = reports_dir / "metrics" / "history.csv"
    with hist_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    save_curves(history, reports_dir / "figures" / "curves.png")
    print(f"Best val macro F1: {best_f1:.4f} -> {ckpt_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()
