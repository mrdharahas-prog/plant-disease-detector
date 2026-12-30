"""Model builders for plant leaf disease classification."""
from __future__ import annotations

from torch import nn
from torchvision import models


def build_mobilenet_v2(
    num_classes: int,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Create a MobileNetV2 classifier with a custom head for `num_classes`."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model
