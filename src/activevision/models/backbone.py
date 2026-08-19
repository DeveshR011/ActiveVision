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

import warnings
from pathlib import Path
from urllib.error import HTTPError, URLError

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


class PretrainedWeightsUnavailable(RuntimeError):
    """Raised when ImageNet weights were requested but could not be fetched.

    This is deliberately fatal by default. Silently continuing with random
    initialisation would produce accuracy numbers that look real, get recorded
    in the results table, and quietly invalidate every downstream comparison --
    exactly the class of failure the spec's section 11 discipline exists to
    prevent.
    """


def create_backbone(
    name: str = DEFAULT_BACKBONE,
    pretrained: bool = True,
    allow_random_fallback: bool = False,
) -> tuple[nn.Module, int, str]:
    """Build a headless feature extractor.

    Args:
        name: One of :data:`BACKBONES`.
        pretrained: Load ImageNet weights. Requires network access on first
            call; weights are cached under ``~/.cache/torch/hub`` afterwards.
        allow_random_fallback: If the download fails, continue with random
            initialisation instead of raising. Use only to verify plumbing --
            never for a reported result.

    Returns:
        ``(module, embedding_dim, weights_source)`` where ``weights_source`` is
        ``"imagenet"`` or ``"random"``. The module maps ``(N, 3, H, W)`` to
        ``(N, embedding_dim)``.

    Raises:
        ValueError: If ``name`` is not a registered backbone.
        PretrainedWeightsUnavailable: If weights were requested, the download
            failed, and ``allow_random_fallback`` is False.
    """
    if name not in _REGISTRY:
        raise ValueError(f"unknown backbone {name!r}; expected one of {BACKBONES}")
    constructor, weights, head_attr, embedding_dim = _REGISTRY[name]

    if not pretrained:
        model = constructor(weights=None)
        setattr(model, head_attr, nn.Identity())
        return model, embedding_dim, "random"

    try:
        model = constructor(weights=weights)
        source = "imagenet"
    except (URLError, HTTPError, TimeoutError, OSError) as error:
        if not allow_random_fallback:
            raise PretrainedWeightsUnavailable(
                f"could not download ImageNet weights for {name!r}: {error}\n"
                f"  Fix by one of:\n"
                f"    - restoring network access to download.pytorch.org, or\n"
                f"    - pre-seeding the cache at "
                f"{Path.home() / '.cache' / 'torch' / 'hub' / 'checkpoints'}, or\n"
                f"    - setting 'pretrained: false' in the config for a "
                f"deliberately-random run.\n"
                f"  Not falling back silently: random-init numbers would look "
                f"real and invalidate every downstream comparison."
            ) from error
        warnings.warn(
            f"ImageNet weights unavailable for {name!r} ({error}); "
            f"continuing with RANDOM initialisation. Results are plumbing "
            f"verification only, not measurements.",
            RuntimeWarning,
            stacklevel=2,
        )
        model = constructor(weights=None)
        source = "random"

    setattr(model, head_attr, nn.Identity())
    return model, embedding_dim, source
