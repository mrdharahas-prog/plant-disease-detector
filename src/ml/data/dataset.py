"""
PyTorch Dataset + Albumentations transforms + DataLoader factory.

Supports two augmentation profiles:
  * "standard"  -- clean lab/basic augmentations (PlantVillage baseline)
  * "realworld" -- aggressive field augmentations for leaves, stems, roots, fruits,
                   and cluttered outdoor backgrounds (scale, perspective, shadows,
                   occlusion, JPEG compression, lighting shift, blur).

Sanity check (saves reports/figures/sample_batch.png):
    python -m src.ml.data.dataset
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.ml.utils.config import PROJECT_ROOT, load_config, seed_everything

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(image_size: int, train: bool, profile: str = "realworld") -> A.Compose:
    if train:
        if profile == "realworld":
            return A.Compose([
                A.RandomResizedCrop(size=(image_size, image_size), scale=(0.5, 1.0), ratio=(0.75, 1.33)),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.25),
                A.Affine(
                    rotate=(-35, 35),
                    translate_percent=(-0.08, 0.08),
                    scale=(0.85, 1.15),
                    border_mode=cv2.BORDER_REFLECT_101,
                    p=0.6,
                ),
                A.Perspective(scale=(0.02, 0.07), p=0.3),
                A.RandomShadow(shadow_roi=(0, 0, 1, 1), num_shadows_limit=(1, 2), p=0.25),
                A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.05, p=0.8),
                A.OneOf([
                    A.GaussianBlur(blur_limit=(3, 5)),
                    A.MotionBlur(blur_limit=(3, 5)),
                    A.GaussNoise(std_range=(0.01, 0.04)),
                ], p=0.25),
                A.ImageCompression(quality_range=(55, 95), p=0.25),
                A.CoarseDropout(
                    num_holes_range=(1, 4),
                    hole_height_range=(int(image_size * 0.05), int(image_size * 0.14)),
                    hole_width_range=(int(image_size * 0.05), int(image_size * 0.14)),
                    p=0.25,
                ),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ])
        return A.Compose([
            A.RandomResizedCrop(size=(image_size, image_size), scale=(0.7, 1.0), ratio=(0.85, 1.15)),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.Affine(
                rotate=(-25, 25),
                translate_percent=(-0.05, 0.05),
                scale=(0.9, 1.1),
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.5,
            ),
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
    """Multi-part plant dataset returning `(image, label_idx)` or `(image, label_idx, part_idx)`."""

    def __init__(self, manifest_csv: str | Path, transform: A.Compose, return_part: bool = False):
        manifest_csv = Path(manifest_csv)
        if not manifest_csv.is_file():
            raise FileNotFoundError(f"{manifest_csv} missing. Run split_dataset first.")
        df = pd.read_csv(manifest_csv)
        self.paths = [str(Path(p) if Path(p).is_absolute() else PROJECT_ROOT / p) for p in df["path"]]
        self.labels = df["label_idx"].astype(int).tolist()
        self.parts = df["part_idx"].astype(int).tolist() if "part_idx" in df.columns else [-1] * len(df)
        self.sources = df["source"].astype(str).tolist() if "source" in df.columns else ["unknown"] * len(df)
        self.transform = transform
        self.return_part = return_part

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        image = read_rgb(self.paths[idx])
        image = self.transform(image=image)["image"]
        if self.return_part:
            return image, self.labels[idx], self.parts[idx]
        return image, self.labels[idx]


def make_balanced_sampler(labels: list[int], power: float = 0.5) -> WeightedRandomSampler:
    """Gentle inverse-frequency sampler (`power=0.5` = sqrt balancing) to lift rare stem/root/field classes."""
    counts = Counter(labels)
    weights = [1.0 / (counts[y] ** power) for y in labels]
    return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)


def get_dataloaders(
    cfg: dict,
    return_part: bool = False,
    profile_override: str | None = None,
) -> tuple[dict[str, DataLoader], dict[str, int]]:
    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]
    size = int(cfg["data"]["image_size"])
    profile = profile_override or str(cfg["data"].get("augmentation_profile", "realworld"))
    use_sampler = bool(cfg["data"].get("use_weighted_sampler", False))
    bs = int(cfg["train"]["batch_size"])
    workers = int(cfg["train"]["num_workers"])
    pin = torch.cuda.is_available()

    with (splits_dir / "class_to_idx.json").open("r", encoding="utf-8") as f:
        class_to_idx = json.load(f)

    loaders = {}
    for split in ("train", "val", "test"):
        is_train = split == "train"
        ds = LeafDataset(
            splits_dir / f"{split}.csv",
            build_transforms(size, train=is_train, profile=profile),
            return_part=return_part,
        )
        sampler = make_balanced_sampler(ds.labels) if (is_train and use_sampler) else None
        loaders[split] = DataLoader(
            ds,
            batch_size=bs,
            shuffle=(is_train and sampler is None),
            sampler=sampler,
            num_workers=workers,
            pin_memory=pin,
            persistent_workers=workers > 0,
            drop_last=is_train,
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
    fig.suptitle("Augmented training batch (real-world sanity check)")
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
    batch = next(iter(loaders["train"]))
    images, labels = batch[0], batch[1]
    print(f"First batch: {tuple(images.shape)}  dtype={images.dtype}  "
          f"range=[{images.min():.2f}, {images.max():.2f}]  ({time.time() - t0:.1f}s)")
    out = PROJECT_ROOT / cfg["paths"]["reports_dir"] / "figures" / "sample_batch.png"
    _save_preview(images, labels, idx_to_class, out)
    print(f"Preview -> {out}")


if __name__ == "__main__":      # required on Windows for multi-worker DataLoaders
    main()
