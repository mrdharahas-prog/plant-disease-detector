"""
Dataset validation  (Phase 1, Milestone 1)

Scans data/raw/<source>/<class_name>/<image> for every source in configs/config.yaml:
  1. Extension whitelist; skips OS junk (Thumbs.db, desktop.ini, dotfiles).
  2. Readability: PIL verify() + full decode -> catches truncated/corrupt files.
  3. Minimum resolution (shortest side >= min_image_side).
  4. Exact duplicates via MD5 of file bytes:
       - same label  -> keep one copy (prevents train/test leakage)
       - different labels -> drop ALL copies (label is ambiguous)
  5. Class balance: per-class counts + imbalance ratio; tiny classes dropped.

Outputs:
  data/splits/clean_manifest.csv        path,label,source,md5,width,height
  reports/metrics/dataset_report.json
  reports/figures/class_distribution.png

Run from project root:  python -m src.ml.data.validate_dataset
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

from src.ml.utils.config import PROJECT_ROOT, load_config

Image.MAX_IMAGE_PIXELS = 50_000_000          # decompression-bomb guard
JUNK_FILES = {"thumbs.db", "desktop.ini", ".ds_store"}


def md5_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def inspect_image(path: Path) -> tuple[int, int]:
    """Return (width, height). Raises if the file is corrupt or unreadable."""
    with Image.open(path) as im:
        im.verify()                    # structural check (invalidates handle)
    with Image.open(path) as im:       # reopen and fully decode pixels
        im.load()
        im.convert("RGB")              # must be convertible to 3-channel RGB
        return im.width, im.height


def scan_sources(cfg: dict) -> tuple[list[dict], list[dict]]:
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    allowed = {e.lower() for e in cfg["data"]["allowed_extensions"]}
    min_side = int(cfg["data"]["min_image_side"])
    records: list[dict] = []
    rejects: list[dict] = []

    for source in cfg["data"]["sources"]:
        src_dir = raw_dir / source
        if not src_dir.is_dir():
            sys.exit(
                f"[ERROR] Source folder not found: {src_dir}\n"
                f"        Expected layout: {src_dir / '<class_name>' / '<images>'}"
            )
        class_dirs = sorted(d for d in src_dir.iterdir() if d.is_dir())
        if not class_dirs:
            sys.exit(f"[ERROR] No class folders inside {src_dir}")

        for cdir in class_dirs:
            files = sorted(p for p in cdir.rglob("*") if p.is_file())
            for p in tqdm(files, desc=f"{source}/{cdir.name}"[:60], leave=False):
                if p.name.lower() in JUNK_FILES or p.name.startswith("."):
                    continue
                rel = p.relative_to(PROJECT_ROOT).as_posix()
                if p.suffix.lower() not in allowed:
                    rejects.append({"path": rel, "reason": f"bad_extension:{p.suffix}"})
                    continue
                try:
                    w, h = inspect_image(p)
                except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as e:
                    rejects.append({"path": rel, "reason": f"corrupt:{type(e).__name__}"})
                    continue
                if min(w, h) < min_side:
                    rejects.append({"path": rel, "reason": f"too_small:{w}x{h}"})
                    continue
                records.append({
                    "path": rel, "label": cdir.name, "source": source,
                    "md5": md5_of(p), "width": w, "height": h,
                })
    return records, rejects


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    labels_per_hash = df.groupby("md5")["label"].nunique()
    conflict_hashes = set(labels_per_hash[labels_per_hash > 1].index)
    n_conflict = int(df["md5"].isin(conflict_hashes).sum())
    df = df[~df["md5"].isin(conflict_hashes)]
    before = len(df)
    df = df.drop_duplicates(subset="md5", keep="first")
    stats = {
        "cross_label_duplicates_dropped": n_conflict,
        "same_label_duplicates_dropped": before - len(df),
    }
    return df.reset_index(drop=True), stats


def plot_distribution(counts: pd.Series, out: Path) -> None:
    counts = counts.sort_values()
    fig_h = max(4, 0.28 * len(counts))
    fig, ax = plt.subplots(figsize=(10, fig_h))
    ax.barh(counts.index, counts.values, color="#3b8d5a")
    ax.set_xlabel("Number of images")
    ax.set_title("Class distribution after cleaning")
    for i, v in enumerate(counts.values):
        ax.text(v, i, f" {v}", va="center", fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate raw leaf-image datasets")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)

    records, rejects = scan_sources(cfg)
    if not records:
        sys.exit("[ERROR] No valid images found. Check data/raw layout and config sources.")

    df = pd.DataFrame(records)
    df, dup_stats = deduplicate(df)

    min_count = int(cfg["data"]["min_images_per_class"])
    counts = df["label"].value_counts()
    small = counts[counts < min_count]
    if len(small):
        print(f"[WARN] Dropping {len(small)} class(es) with < {min_count} images: {list(small.index)}")
        df = df[~df["label"].isin(small.index)].reset_index(drop=True)
        counts = df["label"].value_counts()

    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]
    reports_dir = PROJECT_ROOT / cfg["paths"]["reports_dir"]
    splits_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics").mkdir(parents=True, exist_ok=True)

    df.to_csv(splits_dir / "clean_manifest.csv", index=False)
    plot_distribution(counts, reports_dir / "figures" / "class_distribution.png")

    reason_counts = Counter(r["reason"].split(":")[0] for r in rejects)
    report = {
        "sources": cfg["data"]["sources"],
        "valid_images": len(df),
        "num_classes": int(counts.size),
        "rejected_total": len(rejects),
        "rejected_by_reason": dict(reason_counts),
        "rejected_examples": rejects[:200],
        **dup_stats,
        "classes_dropped_too_small": {k: int(v) for k, v in small.items()},
        "imbalance_ratio_max_over_min": round(float(counts.max() / counts.min()), 2),
        "class_counts": {k: int(v) for k, v in counts.sort_index().items()},
        "resolution_summary": {
            "width_median": float(df["width"].median()),
            "height_median": float(df["height"].median()),
        },
    }
    with (reports_dir / "metrics" / "dataset_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=" * 60)
    print(f"Valid images      : {report['valid_images']}")
    print(f"Classes           : {report['num_classes']}")
    print(f"Rejected          : {report['rejected_total']}  {dict(reason_counts)}")
    print(f"Duplicates dropped: {dup_stats}")
    print(f"Imbalance (max/min): {report['imbalance_ratio_max_over_min']}x")
    print(f"Manifest -> {splits_dir / 'clean_manifest.csv'}")
    print(f"Report   -> {reports_dir / 'metrics' / 'dataset_report.json'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
