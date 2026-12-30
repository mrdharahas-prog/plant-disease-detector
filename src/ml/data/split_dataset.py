"""
Stratified train / val / test split with plant-part metadata (Phase 1, Milestone 1+)

Outputs (data/splits/):
  train.csv, val.csv, test.csv      columns: path,label,label_idx,source,part,part_idx
  class_to_idx.json                 label -> integer id (alphabetical, stable)
  part_classes.json                 canonical plant-part list
  split_summary.json                per-class and per-part counts per split

Run from project root:  python -m src.ml.data.split_dataset
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

from src.ml.data.part_mapping import PART_CLASSES, PART_TO_IDX, infer_plant_part
from src.ml.utils.config import PROJECT_ROOT, load_config, seed_everything


def main() -> None:
    ap = argparse.ArgumentParser(description="Create stratified split manifests")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)

    seed = int(cfg["project"]["seed"])
    seed_everything(seed)
    val_ratio = float(cfg["data"]["val_ratio"])
    test_ratio = float(cfg["data"]["test_ratio"])
    if not (0 < val_ratio < 1 and 0 < test_ratio < 1 and val_ratio + test_ratio < 1):
        sys.exit("[ERROR] Invalid val_ratio/test_ratio in config.")

    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]
    manifest = splits_dir / "clean_manifest.csv"
    if not manifest.is_file():
        sys.exit("[ERROR] clean_manifest.csv missing. Run: python -m src.ml.data.validate_dataset")

    df = pd.read_csv(manifest)
    classes = sorted(df["label"].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    df["label_idx"] = df["label"].map(class_to_idx)

    overrides = cfg["data"].get("part_overrides") or {}
    df["part"] = df["label"].map(lambda lbl: infer_plant_part(lbl, overrides))
    df["part_idx"] = df["part"].map(PART_TO_IDX)

    # Step 1: carve out the test set; Step 2: split the remainder into train/val.
    train_val, test = train_test_split(
        df, test_size=test_ratio, stratify=df["label"], random_state=seed
    )
    rel_val = val_ratio / (1.0 - test_ratio)
    train, val = train_test_split(
        train_val, test_size=rel_val, stratify=train_val["label"], random_state=seed
    )

    # Leakage guard: no identical file may appear in two splits.
    s_tr, s_va, s_te = set(train["md5"]), set(val["md5"]), set(test["md5"])
    overlap = (s_tr & s_va) | (s_tr & s_te) | (s_va & s_te)
    if overlap:
        sys.exit(f"[ERROR] {len(overlap)} duplicate images leak across splits.")

    cols = ["path", "label", "label_idx", "source", "part", "part_idx"]
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.sort_values(["label", "path"])[cols].to_csv(splits_dir / f"{name}.csv", index=False)

    with (splits_dir / "class_to_idx.json").open("w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, indent=2)

    with (splits_dir / "part_classes.json").open("w", encoding="utf-8") as f:
        json.dump(PART_CLASSES, f, indent=2)

    summary = {
        "seed": seed,
        "totals": {"train": len(train), "val": len(val), "test": len(test)},
        "by_part": {
            p: {
                "train": int((train["part"] == p).sum()),
                "val": int((val["part"] == p).sum()),
                "test": int((test["part"] == p).sum()),
            }
            for p in PART_CLASSES
            if (df["part"] == p).any()
        },
        "per_class": {
            c: {
                "part": infer_plant_part(c, overrides),
                "train": int((train["label"] == c).sum()),
                "val": int((val["label"] == c).sum()),
                "test": int((test["label"] == c).sum()),
            }
            for c in classes
        },
    }
    with (splits_dir / "split_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    n = len(df)
    print("=" * 60)
    print(f"Classes : {len(classes)}")
    for name, part in (("train", train), ("val", val), ("test", test)):
        print(f"{name:<6}: {len(part):>6}  ({len(part) / n:.1%})")
    print("Parts   :", summary["by_part"])
    print("No cross-split duplicates detected.")
    print(f"Manifests -> {splits_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
