"""Frozen protocol for value-of-information data and go/no-go decisions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SPLIT_NAMES = ("development", "calibration", "test")
HARDWARE_PROFILES = ("resident", "swapped")


@dataclass(frozen=True)
class HardwareBudget:
    """One measured deployment price profile and its episode budget."""

    name: str
    compute_budget: float

    def __post_init__(self) -> None:
        if self.name not in HARDWARE_PROFILES:
            raise ValueError(
                f"hardware profile must be one of {HARDWARE_PROFILES}, got {self.name!r}"
            )
        if not math.isfinite(self.compute_budget) or self.compute_budget <= 0.0:
            raise ValueError(
                f"compute_budget must be finite and positive, got {self.compute_budget}"
            )


@dataclass(frozen=True)
class GoNoGoRules:
    """Criteria frozen before fitting a VOI model or PPO policy."""

    min_gain_over_stop: float
    min_gain_over_cascade: float
    max_harmful_action_rate: float
    min_restoration_harm_reduction: float
    min_restoration_state_coverage: float
    min_restoration_states_per_category_profile: int
    min_sequential_oracle_gain: float
    max_test_selective_risk: float
    min_test_coverage: float
    require_all_category_folds: bool

    def __post_init__(self) -> None:
        for name in (
            "min_gain_over_stop",
            "min_gain_over_cascade",
            "max_harmful_action_rate",
            "min_restoration_harm_reduction",
            "min_restoration_state_coverage",
            "min_sequential_oracle_gain",
            "max_test_selective_risk",
            "min_test_coverage",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1], got {value}")
        if self.min_restoration_states_per_category_profile < 1:
            raise ValueError(
                "min_restoration_states_per_category_profile must be positive"
            )


@dataclass(frozen=True)
class VOIProtocol:
    """Non-training contract shared by ledger, estimator, and readiness audit."""

    schema_version: int
    split_seed: int
    split_ratios: dict[str, float]
    hardware_profiles: dict[str, HardwareBudget]
    gate_hardware_profile: str
    target_risk: float
    human_review_cost: float
    cost_weight: float
    go_no_go: GoNoGoRules
    training_authorized: bool
    source_path: Path

    def __post_init__(self) -> None:
        if self.schema_version not in (1, 2, 3, 4, 5):
            raise ValueError(f"unsupported VOI schema version {self.schema_version}")
        if set(self.split_ratios) != set(SPLIT_NAMES):
            raise ValueError(f"split_ratios must define {SPLIT_NAMES}")
        if not math.isclose(sum(self.split_ratios.values()), 1.0, abs_tol=1e-9):
            raise ValueError("split_ratios must sum to 1")
        if any(value <= 0.0 for value in self.split_ratios.values()):
            raise ValueError("split ratios must be positive")
        if set(self.hardware_profiles) != set(HARDWARE_PROFILES):
            raise ValueError(f"hardware_profiles must define {HARDWARE_PROFILES}")
        if self.gate_hardware_profile not in self.hardware_profiles:
            raise ValueError("gate_hardware_profile must name a configured profile")
        for name in ("target_risk", "human_review_cost"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1], got {value}")
        if not math.isfinite(self.cost_weight) or self.cost_weight < 0.0:
            raise ValueError("cost_weight must be finite and non-negative")
        if self.training_authorized:
            raise ValueError(
                "the frozen pre-training VOI protocol must keep training_authorized false"
            )


def load_voi_protocol(path: Path) -> VOIProtocol:
    """Load and validate the pre-training VOI protocol."""
    path = Path(path)
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    hardware = {
        name: HardwareBudget(name, float(values["compute_budget"]))
        for name, values in (data.get("hardware_profiles") or {}).items()
    }
    return VOIProtocol(
        schema_version=int(data.get("schema_version", 0)),
        split_seed=int(data.get("split_seed", 0)),
        split_ratios={
            str(name): float(value)
            for name, value in (data.get("split_ratios") or {}).items()
        },
        hardware_profiles=hardware,
        gate_hardware_profile=str(data.get("gate_hardware_profile", "")),
        target_risk=float(data.get("target_risk", -1.0)),
        human_review_cost=float(data.get("human_review_cost", -1.0)),
        cost_weight=float(data.get("cost_weight", -1.0)),
        go_no_go=GoNoGoRules(**(data.get("go_no_go") or {})),
        training_authorized=bool(data.get("training_authorized", False)),
        source_path=path,
    )
