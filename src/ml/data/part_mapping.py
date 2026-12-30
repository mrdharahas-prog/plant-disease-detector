"""Canonical plant-part taxonomy and automatic label-to-part inference."""
from __future__ import annotations

PART_CLASSES: list[str] = ["leaf", "stem", "root", "fruit", "other_or_soil"]
PART_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(PART_CLASSES)}

_OTHER_OR_SOIL_KEYWORDS = (
    "soil",
    "mud",
    "sand",
    "clay",
    "loam",
    "laterite",
    "alluvial",
    "peat",
    "cinder",
    "compost",
    "background",
    "non_plant",
    "nonplant",
    "drought",
)

_ROOT_KEYWORDS = (
    "root",
    "rhizoctonia",
    "tuber",
    "dry_rot",
    "violet_root",
    "gangrene",
    "common_scab",
    "black_scurf",
    "soft_rot",
    "root_knot",
    "nematode",
)

_STEM_KEYWORDS = (
    "stem",
    "stalk",
    "trunk",
    "branch",
    "bark",
    "cane",
    "stem_canker",
    "stem_rot",
    "collar_rot",
    "girdl",
)

_FRUIT_KEYWORDS = (
    "fruit",
    "blossom_end",
    "blossom-end",
    "rotten",
    "pod",
    "berry",
    "anthracnose",
    "sunscald",
)


def infer_plant_part(label: str, overrides: dict[str, str] | None = None) -> str:
    """Infer canonical plant part (`leaf`, `stem`, `root`, `fruit`, `other_or_soil`) from a label."""
    if overrides and label in overrides:
        part = overrides[label]
        if part not in PART_TO_IDX:
            raise ValueError(f"Invalid override part '{part}' for label '{label}'. Expected one of {PART_CLASSES}.")
        return part

    low = label.lower().replace(" ", "_")
    if any(k in low for k in _OTHER_OR_SOIL_KEYWORDS):
        return "other_or_soil"
    if any(k in low for k in _ROOT_KEYWORDS):
        return "root"
    if any(k in low for k in _STEM_KEYWORDS):
        return "stem"
    if any(k in low for k in _FRUIT_KEYWORDS):
        return "fruit"
    return "leaf"
