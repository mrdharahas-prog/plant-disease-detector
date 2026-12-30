"""
PyTorch Dataset + Albumentations transforms + DataLoader factory.

Augmentation rationale (train only):
  RandomResizedCrop  -> scale/framing variation (farmer photos are not centred)
  Flips / Affine     -> leaves have no canonical orientation
  ColorJitter        -> field lighting differs from PlantVillage's lab lighting
  Blur               -> phone camera shake / focus errors
Val/Test: deterministic resize + center crop only, so metrics are comparable.
Normalisation uses ImageNet mean/std because the backbone is ImageNet-pretrained.

Sanity check (saves reports/figures/sample_batch.png):
    python -m src.ml.data.dataset
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

from src.ml.utils.config import PROJECT_ROOT, load_config, seed_everything

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(image_size: int, train: bool) -> A.Compose:
    if train:
        return A.Compose([
            A.RandomResizedCrop(size=(image_size, image_size), scale=(0.7, 1.0), ratio=(0.85, 1.15)),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.Affine(rotate=(-25, 25), translate_percent=(-0.05, 0.05), scale=(0.9, 1.1),
                     border_mode=cv2.BORDER_REFLECT_101, p=0.5),   # no black corners
            A.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.03, p=0.7),
            A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.MotionBlur(blur_limit=(3, 5))], p=0.2),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
    resize_to = round(image_size * 256 / 224)   # standard "resize 256, crop 224"
    return A.Compose([
        A.SmallestMaxSize(max_size=resize_to),
        A.CenterCrop(height=image_size, width=image_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def read_rgb(path: str) -> np.ndarray:
    """cv2.imread fails silently on Windows paths with non-ASCII characters;
    np.fromfile + imdecode works for any path."""
    buf = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Could not decode image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class LeafDataset(Dataset):
    def __init__(self, manifest_csv: str | Path, transform: A.Compose):
        manifest_csv = Path(manifest_csv)
        if not manifest_csv.is_file():
            raise FileNotFoundError(f"{manifest_csv} missing. Run split_dataset first.")
        df = pd.read_csv(manifest_csv)
        self.paths = [str(PROJECT_ROOT / p) for p in df["path"]]
        self.labels = df["label_idx"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        image = read_rgb(self.paths[idx])
        image = self.transform(image=image)["image"]
        return image, self.labels[idx]


def get_dataloaders(cfg: dict) -> tuple[dict[str, DataLoader], dict[str, int]]:
    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]
    size = int(cfg["data"]["image_size"])
    bs = int(cfg["train"]["batch_size"])
    workers = int(cfg["train"]["num_workers"])
    pin = torch.cuda.is_available()

    with (splits_dir / "class_to_idx.json").open("r", encoding="utf-8") as f:
        class_to_idx = json.load(f)

    loaders = {}
    for split in ("train", "val", "test"):
        is_train = split == "train"
        ds = LeafDataset(splits_dir / f"{split}.csv", build_transforms(size, train=is_train))
        loaders[split] = DataLoader(
            ds, batch_size=bs, shuffle=is_train, num_workers=workers,
            pin_memory=pin, persistent_workers=workers > 0, drop_last=is_train,
        )
    return loaders, class_to_idx


def _save_preview(images: torch.Tensor, labels: torch.Tensor, idx_to_class: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    n = min(16, images.size(0))
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.2 * rows))
    for i, ax in enumerate(np.array(axes).reshape(-1)):
        ax.axis("off")
        if i >= n:
            continue
        img = (images[i] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        ax.imshow(img)
        ax.set_title(idx_to_class[int(labels[i])].replace("___", "\n"), fontsize=7)
    fig.suptitle("Augmented training batch (sanity check)")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    seed_everything(int(cfg["project"]["seed"]))
    loaders, class_to_idx = get_dataloaders(cfg)
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    for split, dl in loaders.items():
        print(f"{split:<5}: {len(dl.dataset):>6} images, {len(dl):>5} batches")

    t0 = time.time()
    images, labels = next(iter(loaders["train"]))
    print(f"First batch: {tuple(images.shape)}  dtype={images.dtype}  "
          f"range=[{images.min():.2f}, {images.max():.2f}]  ({time.time() - t0:.1f}s)")
    out = PROJECT_ROOT / cfg["paths"]["reports_dir"] / "figures" / "sample_batch.png"
    _save_preview(images, labels, idx_to_class, out)
    print(f"Preview -> {out}")


if __name__ == "__main__":      # required on Windows for multi-worker DataLoaders
    main()
