"""Backbone factory.

Spec section 4. MobileNetV3-Small is the default for the RL-loop-facing
classifier: it is called at every environment step, so its per-call latency
multiplies by millions over PPO training, and a cheap baseline cost is what
gives a cost-aware agent something to economise against.

The heavier backbones exist for the documented ablation (does a stronger
backbone raise the accuracy ceiling enough to justify slower training?), not as
a default swap.
"""
from __future__ import annotations

import torch.nn as nn
from torchvision import models

# name -> (constructor, torchvision weights enum, head attribute, embedding dim)
_REGISTRY: dict[str, tuple[object, object, str, int]] = {
    "mobilenetv3_small": (
        models.mobilenet_v3_small,
        models.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
        "classifier",
        576,
    ),
    "resnet18": (
        models.resnet18,
        models.ResNet18_Weights.IMAGENET1K_V1,
        "fc",
        512,
    ),
    "vit_b_16": (
        models.vit_b_16,
        models.ViT_B_16_Weights.IMAGENET1K_V1,
        "heads",
        768,
    ),
}

BACKBONES: tuple[str, ...] = tuple(_REGISTRY)
DEFAULT_BACKBONE = "mobilenetv3_small"


def create_backbone(name: str = DEFAULT_BACKBONE, pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build a headless feature extractor.

    Args:
        name: One of :data:`BACKBONES`.
        pretrained: Load ImageNet weights. Requires network access on first
            call; pass ``False`` in tests.

    Returns:
        ``(module, embedding_dim)``. The module maps ``(N, 3, H, W)`` to
        ``(N, embedding_dim)``.

    Raises:
        ValueError: If ``name`` is not a registered backbone.
    """
    if name not in _REGISTRY:
        raise ValueError(f"unknown backbone {name!r}; expected one of {BACKBONES}")
    constructor, weights, head_attr, embedding_dim = _REGISTRY[name]
    model = constructor(weights=weights if pretrained else None)
    setattr(model, head_attr, nn.Identity())
    return model, embedding_dim
