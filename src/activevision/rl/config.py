"""RL-specific config parsing, layered on the Step 1 :class:`Config`.

Kept separate from ``activevision.config`` so the data/model layers never
import the RL layer.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from activevision.config import Config, load_config
from activevision.data.degrade import AXES, MAX_SEVERITY
from activevision.models.backbone import validate_resolutions
from activevision.rl.env import DEFAULT_TIER_COSTS, EnvConfig
from activevision.rl.reward import RewardConfig
from activevision.restoration.base import Tier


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
    policy_device: str = "cpu"

    def __post_init__(self) -> None:
        if self.vec_env not in ("dummy", "batched", "subproc"):
            raise ValueError(
                f"vec_env must be 'dummy', 'batched' or 'subproc', got {self.vec_env!r}"
            )
        if self.policy_device not in ("cpu", "cuda", "auto"):
            raise ValueError(
                f"policy_device must be 'cpu', 'cuda' or 'auto', got {self.policy_device!r}"
            )
        if self.n_envs < 1:
            raise ValueError(f"n_envs must be at least 1, got {self.n_envs}")
        for name in ("total_timesteps", "n_steps", "batch_size", "n_epochs"):
            value = getattr(self, name)
            if value < 1:
                raise ValueError(f"{name} must be positive, got {value}")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError(
                f"learning_rate must be finite and positive, got {self.learning_rate}"
            )
        for name in ("gamma", "gae_lambda"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must lie in (0, 1], got {value}")
        if not math.isfinite(self.ent_coef) or self.ent_coef < 0.0:
            raise ValueError(
                f"ent_coef must be finite and non-negative, got {self.ent_coef}"
            )
        if not math.isfinite(self.clip_range) or self.clip_range <= 0.0:
            raise ValueError(
                f"clip_range must be finite and positive, got {self.clip_range}"
            )
        if (self.n_steps * self.n_envs) % self.batch_size != 0:
            raise ValueError(
                f"n_steps * n_envs ({self.n_steps * self.n_envs}) must be divisible by "
                f"batch_size ({self.batch_size}), or PPO silently drops transitions"
            )


def load_tier_costs(
    inline: dict[str, float] | None,
    output_dir: Path,
    hardware_profile: str = "resident",
) -> dict[Tier, float]:
    """Resolve restoration tier costs, preferring measurements over guesses.

    Order of precedence: an explicit ``tier_costs`` block in the config, then a
    ``tier_costs.json`` written by ``scripts/calibrate_tier_costs.py``, then the
    placeholders in ``rl.env``. A wrong price does not crash -- it silently
    changes what the agent economises against and invalidates any Pareto curve
    drawn from it -- so uncalibrated tiers are named out loud.
    """
    costs = dict(DEFAULT_TIER_COSTS)
    calibrated: set[Tier] = set()

    measured_path = Path(output_dir) / "tier_costs.json"
    if measured_path.is_file():
        data = json.loads(measured_path.read_text(encoding="utf-8"))
        for name, value in (data.get("tier_costs") or {}).items():
            if name in Tier.__members__:
                costs[Tier[name]] = float(value)
                calibrated.add(Tier[name])
        tier3_profiles = data.get("tier3_pricings") or {}
        if hardware_profile in tier3_profiles:
            profile_value = tier3_profiles[hardware_profile]
            if isinstance(profile_value, dict):
                profile_value = profile_value["cost_units_per_candidate"]
            costs[Tier.GENERATIVE] = float(profile_value)
            calibrated.add(Tier.GENERATIVE)

    for name, value in (inline or {}).items():
        if name not in Tier.__members__:
            raise ValueError(
                f"unknown tier {name!r} in tier_costs; expected one of "
                f"{[t.name for t in Tier if t is not Tier.NONE]}"
            )
        costs[Tier[name]] = float(value)
        calibrated.add(Tier[name])

    uncalibrated = [
        t.name
        for t in (Tier.CLASSICAL, Tier.SUPER_RESOLUTION, Tier.GENERATIVE)
        if t not in calibrated
    ]
    if uncalibrated:
        warnings.warn(
            f"tier costs are placeholders for {uncalibrated}. Run "
            f"scripts/calibrate_tier_costs.py before reporting a Pareto curve: "
            f"a wrong price changes what the agent learns to economise against.",
            RuntimeWarning,
            stacklevel=2,
        )
    return costs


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
        int(r)
        for r in env_data.get(
            "resolution_levels", (base.image_size // 2, base.image_size)
        )
    )
    # ViT patch embedding needs the input side divisible by the patch size, and
    # the agent can pick any configured resolution at run time -- so check here
    # rather than discovering it as a mid-episode crash.
    validate_resolutions(base.backbone, resolution_levels)

    hardware_profile = str(env_data.get("hardware_profile", "resident"))
    tier_costs = load_tier_costs(
        env_data.get("tier_costs"), base.output_dir, hardware_profile
    )

    env_config = EnvConfig(
        max_steps=int(env_data.get("max_steps", 8)),
        base_resolution=int(env_data.get("base_resolution", base.image_size)),
        resolution_levels=resolution_levels,
        zoom_levels=base.zoom_levels,
        min_crop_size=base.min_crop_size,
        degrade_axis=axis,
        degrade_severity=severity,
        tier_costs=tier_costs,
        initial_resolution=(
            int(env_data["initial_resolution"])
            if "initial_resolution" in env_data
            else None
        ),
        compute_budget=(
            float(env_data["compute_budget"])
            if "compute_budget" in env_data
            else None
        ),
        target_risk=float(env_data.get("target_risk", 0.10)),
        human_review_cost=float(env_data.get("human_review_cost", 0.50)),
        hardware_profile=hardware_profile,
        restoration_initial_state_only=bool(
            env_data.get("restoration_initial_state_only", False)
        ),
        reward=RewardConfig(
            correct=float(reward_data.get("correct", 1.0)),
            incorrect=float(reward_data.get("incorrect", -1.0)),
            cost_weight=float(reward_data.get("cost_weight", 0.05)),
            timeout_penalty=float(reward_data.get("timeout_penalty", -0.25)),
        ),
    )
    return base, env_config, PPOConfig(**ppo_data)
