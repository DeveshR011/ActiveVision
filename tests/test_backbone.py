"""Backbone factory tests (spec section 4).

Weights come from the network, which is not always reachable, so these use
``pretrained=False`` and assert structure, contracts, and the guards that stop
a random-init run from being mistaken for a measurement.
"""
from __future__ import annotations

import pytest
import torch

from activevision.models.backbone import (
    BACKBONES,
    DEFAULT_BACKBONE,
    PretrainedWeightsUnavailable,
    create_backbone,
    spec_for,
    validate_resolutions,
)

CHEAP = ["mobilenetv3_small", "resnet18", "vit_s_16", "deit_s_16"]


def test_default_is_mobilenet() -> None:
    """Spec section 4: the RL-loop-facing classifier stays cheap by default."""
    assert DEFAULT_BACKBONE == "mobilenetv3_small"


def test_vit_s_and_deit_s_are_registered() -> None:
    """torchvision ships no ViT smaller than ViT-B; these come from timm."""
    assert "vit_s_16" in BACKBONES
    assert "deit_s_16" in BACKBONES
    assert spec_for("vit_s_16").source == "timm"


@pytest.mark.parametrize("name", CHEAP)
def test_backbone_produces_the_declared_embedding_width(name: str) -> None:
    model, embedding_dim, source = create_backbone(name, pretrained=False)
    output = model(torch.zeros(2, 3, 224, 224))
    assert output.shape == (2, embedding_dim)
    assert source == "random"


@pytest.mark.parametrize("name", CHEAP)
def test_embedding_dim_matches_the_registry(name: str) -> None:
    _, embedding_dim, _ = create_backbone(name, pretrained=False)
    assert embedding_dim == spec_for(name).embedding_dim


def test_vit_s_has_the_parameter_count_the_spec_cites() -> None:
    """Spec section 4 claims ~22M for ViT-S against ~2.5M for MobileNetV3-Small."""
    model, _, _ = create_backbone("vit_s_16", pretrained=False)
    millions = sum(p.numel() for p in model.parameters()) / 1e6
    assert 20.0 < millions < 23.0


def test_vit_accepts_the_resolutions_the_rl_agent_can_select() -> None:
    """dynamic_img_size is why a fixed-224 ViT does not crash mid-episode when
    the agent changes resolution."""
    model, embedding_dim, _ = create_backbone("vit_s_16", pretrained=False)
    for resolution in (112, 224, 256):
        assert model(torch.zeros(1, 3, resolution, resolution)).shape == (1, embedding_dim)


def test_validate_resolutions_accepts_multiples_of_the_patch_size() -> None:
    validate_resolutions("vit_s_16", (112, 224))


def test_validate_resolutions_rejects_a_resolution_the_patch_grid_cannot_take() -> None:
    """Caught at config time rather than as a mid-episode crash."""
    with pytest.raises(ValueError, match="multiple of 16"):
        validate_resolutions("vit_s_16", (100, 224))


def test_validate_resolutions_is_a_no_op_for_cnns() -> None:
    validate_resolutions("mobilenetv3_small", (37, 100, 224))


def test_unknown_backbone_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown backbone"):
        create_backbone("resnet1000")


def test_unreachable_weights_raise_rather_than_silently_randomising() -> None:
    """A random-init ViT-S would lose the ablation for entirely the wrong reason."""
    import activevision.models.backbone as backbone_module

    def _explode(spec, pretrained):
        raise OSError("simulated network failure")

    original = backbone_module._build_timm
    backbone_module._build_timm = _explode
    try:
        with pytest.raises(PretrainedWeightsUnavailable, match="huggingface.co"):
            create_backbone("vit_s_16", pretrained=True)
    finally:
        backbone_module._build_timm = original


def test_explicit_fallback_warns_and_reports_random(monkeypatch) -> None:
    import activevision.models.backbone as backbone_module

    real = backbone_module._build_timm

    def _explode(spec, pretrained):
        if pretrained:
            raise OSError("simulated network failure")
        return real(spec, False)

    monkeypatch.setattr(backbone_module, "_build_timm", _explode)
    with pytest.warns(RuntimeWarning, match="RANDOM"):
        _, _, source = create_backbone(
            "vit_s_16", pretrained=True, allow_random_fallback=True
        )
    assert source == "random"


def test_classifier_accepts_a_vit_backbone() -> None:
    from activevision.models.classifier import BinaryClassifier

    model = BinaryClassifier("vit_s_16", pretrained=False)
    assert model.embedding_dim == 384
    assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 2)
    assert model.embed(torch.zeros(2, 3, 224, 224)).shape == (2, 384)
