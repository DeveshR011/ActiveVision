"""Fail-fast configuration tests for expensive experiment entry points."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from activevision.config import load_config
from activevision.rl.config import PPOConfig


def _write_config(tmp_path: Path, **overrides: object) -> Path:
    data: dict[str, object] = {
        "dataset_root": "data/example",
        "backbone": "resnet18",
        **overrides,
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("batch_size", 0),
        ("epochs", 0),
        ("learning_rate", 0.0),
        ("learning_rate", float("nan")),
        ("weight_decay", -0.1),
        ("num_workers", -1),
        ("n_synthetic_positives", -1),
        ("min_crop_size", 0),
        ("headroom_threshold_pp", float("inf")),
    ),
)
def test_invalid_training_values_fail_at_config_load(
    tmp_path: Path, field: str, value: object
) -> None:
    with pytest.raises(ValueError, match=field):
        load_config(_write_config(tmp_path, **{field: value}))


def test_split_ratios_must_each_be_positive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="all be positive"):
        load_config(_write_config(tmp_path, split_ratios=[-1.0, 1.0, 1.0]))


def test_categories_must_be_unique_and_non_blank(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unique"):
        load_config(_write_config(tmp_path, categories=["pill", "pill"]))
    with pytest.raises(ValueError, match="blank"):
        load_config(_write_config(tmp_path, categories=["pill", " "]))


def test_synthetic_cache_is_namespaced_by_seed(tmp_path: Path) -> None:
    config = load_config(_write_config(tmp_path, output_dir=str(tmp_path / "out")))
    assert config.cache_dir_for_seed(0) == tmp_path / "out" / "cache" / "seed_0"
    assert config.cache_dir_for_seed(4) != config.cache_dir_for_seed(0)


@pytest.mark.parametrize(
    "kwargs",
    (
        {"total_timesteps": 0},
        {"n_steps": 0},
        {"batch_size": 0},
        {"n_epochs": 0},
        {"learning_rate": float("nan")},
        {"gamma": 0.0},
        {"gae_lambda": 1.1},
        {"ent_coef": -0.1},
        {"clip_range": 0.0},
    ),
)
def test_invalid_ppo_values_fail_before_training(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        PPOConfig(**kwargs)
