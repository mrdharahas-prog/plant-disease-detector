"""Model builders for single-head and multi-head (disease + plant-part) classifiers."""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models

from src.ml.data.part_mapping import PART_CLASSES


def _build_backbone(arch: str, pretrained: bool) -> tuple[nn.Module, int]:
    arch = arch.lower()
    if arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        net = models.mobilenet_v2(weights=weights)
        in_features = net.classifier[1].in_features
        net.classifier = nn.Identity()
        return net, in_features
    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        net = models.efficientnet_b0(weights=weights)
        in_features = net.classifier[1].in_features
        net.classifier = nn.Identity()
        return net, in_features
    raise ValueError(f"Unsupported architecture '{arch}'. Choose 'mobilenet_v2' or 'efficientnet_b0'.")


class PlantMultiPartNet(nn.Module):
    """Shared vision backbone with disease head and plant-part/background gate head."""

    def __init__(
        self,
        arch: str,
        num_classes: int,
        num_parts: int = len(PART_CLASSES),
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.num_classes = num_classes
        self.num_parts = num_parts
        self.backbone, in_features = _build_backbone(arch, pretrained=pretrained)
        self.drop = nn.Dropout(p=dropout)
        self.disease_head = nn.Linear(in_features, num_classes)
        self.part_head = nn.Linear(in_features, num_parts) if num_parts > 0 else None

    def freeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        features = self.drop(self.backbone(x))
        disease_logits = self.disease_head(features)
        if self.part_head is None:
            return disease_logits
        return disease_logits, self.part_head(features)


def build_mobilenet_v2(
    num_classes: int,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Backward-compatible single-head MobileNetV2 classifier."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_classifier(
    arch: str = "efficientnet_b0",
    num_classes: int = 38,
    num_parts: int = len(PART_CLASSES),
    pretrained: bool = True,
    dropout: float = 0.3,
    multi_head: bool = True,
) -> nn.Module:
    """Build either a multi-head PlantMultiPartNet or a single-head classifier."""
    if multi_head and num_parts > 0:
        return PlantMultiPartNet(
            arch=arch,
            num_classes=num_classes,
            num_parts=num_parts,
            pretrained=pretrained,
            dropout=dropout,
        )
    if arch == "mobilenet_v2":
        return build_mobilenet_v2(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
    return PlantMultiPartNet(
        arch=arch,
        num_classes=num_classes,
        num_parts=0,
        pretrained=pretrained,
        dropout=dropout,
    )
