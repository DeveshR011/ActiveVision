"""RL-specific config parsing, layered on the Step 1 :class:`Config`.

Kept separate from ``activevision.config`` so the data/model layers never
import the RL layer.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from activevision.config import Config, load_config
from activevision.data.degrade import AXES, MAX_SEVERITY
from activevision.models.backbone import validate_resolutions
from activevision.rl.env import EnvConfig
from activevision.rl.reward import RewardConfig


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters for the PPO run."""

    total_timesteps: int = 200_000
    n_envs: int = 1
    n_steps: int = 256
    batch_size: int = 64
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    clip_range: float = 0.2
    n_epochs: int = 10
    vec_env: str = "batched"

    def __post_init__(self) -> None:
        if self.vec_env not in ("dummy", "batched", "subproc"):
            raise ValueError(
                f"vec_env must be 'dummy', 'batched' or 'subproc', got {self.vec_env!r}"
            )
        if self.n_envs < 1:
            raise ValueError(f"n_envs must be at least 1, got {self.n_envs}")
        if (self.n_steps * self.n_envs) % self.batch_size != 0:
            raise ValueError(
                f"n_steps * n_envs ({self.n_steps * self.n_envs}) must be divisible by "
                f"batch_size ({self.batch_size}), or PPO silently drops transitions"
            )


def load_rl_config(path: Path) -> tuple[Config, EnvConfig, PPOConfig]:
    """Read a config carrying both Step 1 and RL sections.

    Raises:
        ValueError: On an out-of-range or unrecognised value.
    """
    base = load_config(path)
    data: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    env_data: dict[str, Any] = data.get("env", {}) or {}
    reward_data: dict[str, Any] = data.get("reward", {}) or {}
    ppo_data: dict[str, Any] = data.get("ppo", {}) or {}

    axis = env_data.get("degrade_axis", base.degrade_axis)
    if axis is not None and axis not in AXES:
        raise ValueError(f"unknown degrade_axis {axis!r}; expected one of {AXES}")
    severity = int(env_data.get("degrade_severity", 0))
    if not 0 <= severity <= MAX_SEVERITY:
        raise ValueError(f"degrade_severity {severity} outside [0, {MAX_SEVERITY}]")

    resolution_levels = tuple(
        int(r) for r in env_data.get("resolution_levels", (base.image_size // 2, base.image_size))
    )
    # ViT patch embedding needs the input side divisible by the patch size, and
    # the agent can pick any configured resolution at run time -- so check here
    # rather than discovering it as a mid-episode crash.
    validate_resolutions(base.backbone, resolution_levels)

    env_config = EnvConfig(
        max_steps=int(env_data.get("max_steps", 8)),
        base_resolution=int(env_data.get("base_resolution", base.image_size)),
        resolution_levels=resolution_levels,
        zoom_levels=base.zoom_levels,
        min_crop_size=base.min_crop_size,
        degrade_axis=axis,
        degrade_severity=severity,
        reward=RewardConfig(
            correct=float(reward_data.get("correct", 1.0)),
            incorrect=float(reward_data.get("incorrect", -1.0)),
            cost_weight=float(reward_data.get("cost_weight", 0.05)),
            timeout_penalty=float(reward_data.get("timeout_penalty", -0.25)),
        ),
    )
    return base, env_config, PPOConfig(**ppo_data)
