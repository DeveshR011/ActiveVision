"""Backbone factory.

Spec section 4. MobileNetV3-Small is the default for the RL-loop-facing
classifier: it is called at every environment step, so its per-call latency
multiplies by millions over PPO training, and a cheap baseline cost is what
gives a cost-aware agent something to economise against.

ViT-S/DeiT-S exist here for the **documented ablation** the spec asks for --
does a stronger backbone raise the accuracy ceiling enough to justify slower
training and a higher per-step cost? -- not as a default swap. The spec's
figures hold: ViT-S/16 is 21.7M parameters against MobileNetV3-Small's 2.5M,
roughly 9x, and VRAM is not the constraint. Training wall-clock is.

ViT-S and DeiT-S come from ``timm``; torchvision ships no ViT smaller than
ViT-B. They are created with ``dynamic_img_size=True`` so they tolerate the
resolution changes the RL agent makes at run time -- a fixed-224 ViT would
crash the moment the agent picked a different resolution level. Patch size is
16, so every resolution the agent can select must be a multiple of 16; use
:func:`validate_resolutions` to check that at config time rather than mid-run.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError

import torch.nn as nn
from torchvision import models


@dataclass(frozen=True)
class BackboneSpec:
    """How to build one backbone, and what it costs to."""

    source: str            # "torchvision" or "timm"
    identifier: str        # constructor name or timm model id
    embedding_dim: int
    head_attr: str | None = None   # torchvision only: attribute to replace
    patch_size: int | None = None  # ViTs only: input must be a multiple of this
    approx_params_m: float = 0.0


class SmallCNN(nn.Module):
    """A compact from-scratch CNN for when pretrained weights are unavailable.

    Not part of the spec's backbone story -- the spec assumes ImageNet
    pretraining throughout, and rightly so. This exists because the deep
    backbones above are known to be unstable when trained from scratch on a few
    hundred images: MobileNetV3's hard-swish and squeeze-excite blocks in
    particular collapse to a constant prediction at this data scale, which is
    exactly what was observed here (accuracy 0.500, macro-F1 0.333, AUROC 0.5).

    Plain conv-BN-ReLU blocks with global average pooling train reliably at this
    scale. Use this only for pipeline validation and offline experiments; report
    any headline result with a pretrained backbone.
    """

    def __init__(self, width: int = 32) -> None:
        super().__init__()
        channels = [3, width, width * 2, width * 4, width * 8]
        blocks: list[nn.Module] = []
        for in_channels, out_channels in zip(channels, channels[1:]):
            blocks += [
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = channels[-1]

    def forward(self, x):
        return self.pool(self.features(x)).flatten(1)


_REGISTRY: dict[str, BackboneSpec] = {
    "smallcnn": BackboneSpec("local", "smallcnn", 256, approx_params_m=1.2),
    # Routed through timm, not torchvision: torchvision fetches from
    # download.pytorch.org, which is unreachable here, while timm fetches from
    # HuggingFace, which is not. Same architectures, real ImageNet weights.
    #
    # NOTE the width change. timm's num_classes=0 pooling keeps MobileNetV3's
    # 1024-wide conv_head that torchvision's `classifier = Identity()` threw
    # away, so the embedding is 1024 rather than 576. Recording 576 here would
    # silently build a mis-shaped classifier head.
    "mobilenetv3_small": BackboneSpec(
        "timm", "mobilenetv3_small_100.lamb_in1k", 1024, approx_params_m=2.5
    ),
    "resnet18": BackboneSpec(
        "timm", "resnet18.a1_in1k", 512, approx_params_m=11.7
    ),
    # Kept on torchvision deliberately: a reference point for the section 4
    # latency table, not a backbone anything is trained with.
    "mobilenetv3_small_tv": BackboneSpec(
        "torchvision", "mobilenet_v3_small", 576, head_attr="classifier",
        approx_params_m=2.5,
    ),
    "vit_b_16": BackboneSpec(
        "torchvision", "vit_b_16", 768, head_attr="heads", patch_size=16,
        approx_params_m=86.6,
    ),
    "vit_s_16": BackboneSpec(
        "timm", "vit_small_patch16_224", 384, patch_size=16, approx_params_m=21.7
    ),
    "deit_s_16": BackboneSpec(
        "timm", "deit_small_patch16_224", 384, patch_size=16, approx_params_m=21.7
    ),
    "deit3_s_16": BackboneSpec(
        "timm", "deit3_small_patch16_224", 384, patch_size=16, approx_params_m=21.7
    ),
}

BACKBONES: tuple[str, ...] = tuple(_REGISTRY)
DEFAULT_BACKBONE = "mobilenetv3_small"


class PretrainedWeightsUnavailable(RuntimeError):
    """Raised when pretrained weights were requested but could not be fetched.

    Deliberately fatal by default. Silently continuing with random
    initialisation would produce accuracy numbers that look real, get recorded
    in the results table, and quietly invalidate every downstream comparison --
    exactly the class of failure the spec's section 11 discipline exists to
    prevent.

    This matters more for ViT-S than for the CNNs: the spec's own point is that
    plain ViTs trained from scratch at this parameter budget *trail* lightweight
    CNNs, and only close the gap with ImageNet pretraining or distillation. A
    randomly-initialised ViT-S ablation would show the backbone losing for
    entirely the wrong reason.
    """


def spec_for(name: str) -> BackboneSpec:
    """Look up a backbone's spec.

    Raises:
        ValueError: If ``name`` is not registered.
    """
    if name not in _REGISTRY:
        raise ValueError(f"unknown backbone {name!r}; expected one of {BACKBONES}")
    return _REGISTRY[name]


def validate_resolutions(name: str, resolutions: tuple[int, ...]) -> None:
    """Check every selectable resolution is legal for this backbone.

    ViT patch embedding requires the input side to be divisible by the patch
    size. Catching that here turns a mid-episode crash into a config error.

    Raises:
        ValueError: If any resolution is incompatible.
    """
    patch = spec_for(name).patch_size
    if patch is None:
        return
    bad = [r for r in resolutions if r % patch != 0]
    if bad:
        raise ValueError(
            f"backbone {name!r} has patch size {patch}, so every resolution must "
            f"be a multiple of {patch}; these are not: {bad}. The RL agent can "
            f"select any configured resolution at run time, so this would crash "
            f"mid-episode rather than at startup."
        )


def _build_torchvision(spec: BackboneSpec, pretrained: bool) -> nn.Module:
    constructor = getattr(models, spec.identifier)
    weights = None
    if pretrained:
        weights_enum = models.get_model_weights(spec.identifier)
        weights = weights_enum.DEFAULT
    model = constructor(weights=weights)
    assert spec.head_attr is not None
    setattr(model, spec.head_attr, nn.Identity())
    return model


def _build_local(spec: BackboneSpec, pretrained: bool) -> nn.Module:
    if pretrained:
        raise PretrainedWeightsUnavailable(
            f"{spec.identifier!r} is a from-scratch architecture with no "
            f"pretrained weights. Set 'pretrained: false' to use it, or pick a "
            f"backbone from {[n for n in BACKBONES if n != 'smallcnn']}."
        )
    return SmallCNN()


def _build_timm(spec: BackboneSpec, pretrained: bool) -> nn.Module:
    import timm

    # num_classes=0 returns pooled features directly.
    kwargs: dict[str, object] = {"num_classes": 0}
    if spec.patch_size is not None:
        # ViT-only: lets the RL agent change resolution without re-instantiating
        # the model. Convolutional backbones already accept any input size via
        # adaptive pooling, and reject this argument outright.
        kwargs["dynamic_img_size"] = True
    return timm.create_model(spec.identifier, pretrained=pretrained, **kwargs)


def create_backbone(
    name: str = DEFAULT_BACKBONE,
    pretrained: bool = True,
    allow_random_fallback: bool = False,
) -> tuple[nn.Module, int, str]:
    """Build a headless feature extractor.

    Args:
        name: One of :data:`BACKBONES`.
        pretrained: Load pretrained weights. torchvision models fetch from
            download.pytorch.org, timm models from huggingface.co; both cache
            locally after the first call.
        allow_random_fallback: If the download fails, continue with random
            initialisation instead of raising. Use only to verify plumbing --
            never for a reported result.

    Returns:
        ``(module, embedding_dim, weights_source)`` where ``weights_source`` is
        ``"pretrained"`` or ``"random"``. The module maps ``(N, 3, H, W)`` to
        ``(N, embedding_dim)``.

    Raises:
        ValueError: If ``name`` is not a registered backbone.
        PretrainedWeightsUnavailable: If weights were requested, the download
            failed, and ``allow_random_fallback`` is False.
        ImportError: If a timm backbone is requested without timm installed.
    """
    spec = spec_for(name)
    builder = {
        "torchvision": _build_torchvision,
        "timm": _build_timm,
        "local": _build_local,
    }[spec.source]

    if not pretrained:
        return builder(spec, False), spec.embedding_dim, "random"

    try:
        return builder(spec, True), spec.embedding_dim, "pretrained"
    except ImportError:
        raise
    except (URLError, HTTPError, TimeoutError, OSError, RuntimeError) as error:
        host = (
            "download.pytorch.org" if spec.source == "torchvision" else "huggingface.co"
        )
        if not allow_random_fallback:
            raise PretrainedWeightsUnavailable(
                f"could not download pretrained weights for {name!r} "
                f"({spec.source}:{spec.identifier}): {error}\n"
                f"  Fix by one of:\n"
                f"    - restoring network access to {host}, or\n"
                f"    - pre-seeding the cache "
                f"({Path.home() / '.cache' / 'torch' / 'hub' / 'checkpoints'} for "
                f"torchvision, HF_HOME for timm), or\n"
                f"    - setting 'pretrained: false' for a deliberately-random run.\n"
                f"  Not falling back silently: random-init numbers would look "
                f"real and invalidate every downstream comparison."
            ) from error
        warnings.warn(
            f"pretrained weights unavailable for {name!r} ({error}); continuing "
            f"with RANDOM initialisation. Results are plumbing verification "
            f"only, not measurements.",
            RuntimeWarning,
            stacklevel=2,
        )
        return builder(spec, False), spec.embedding_dim, "random"
