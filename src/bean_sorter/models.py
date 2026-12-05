"""모델 생성 (timm 백본)."""

from __future__ import annotations

import timm
import torch.nn as nn


def create_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes)
