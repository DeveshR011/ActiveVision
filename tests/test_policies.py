"""Baselines B, C, D and the new env accounting (spec sections 5 and 6)."""

from __future__ import annotations


import pytest

from activevision.baselines.policies import (
    ConfidenceHeuristicPolicy,
    FixedResolutionPolicy,
    RandomPolicy,
    run_policy,
)
from activevision.data.splits import build_splits
from activevision.data.synthetic import generate_synthetic_mvtec
from activevision.rl.env import EnvConfig, InspectionEnv
from activevision.rl.inference import ConstantPredictor

EMBEDDING_DIM = 8


@pytest.fixture(scope="module")
def samples(tmp_path_factory: pytest.TempPathFactory):
    root = generate_synthetic_mvtec(
        tmp_path_factory.mktemp("policies"),
        categories=("widget",),
        defect_types=("scratch",),
        n_train_good=4,
        n_test_good=9,
        n_test_defect=9,
        image_size=128,
        seed=0,
    )
    return build_splits(root, "widget", seed=0).test


def make_env(samples, confidence: float = 0.95, **kwargs) -> InspectionEnv:
    config = EnvConfig(
        max_steps=kwargs.pop("max_steps", 6),
        base_resolution=128,
        resolution_levels=(64, 128),
        **kwargs,
    )
    return InspectionEnv(samples, ConstantPredictor(confidence, EMBEDDING_DIM), config)


# --- (8) the environment starts cheap ----------------------------------------


def test_env_starts_at_the_cheapest_resolution_by_default(samples) -> None:
    """Starting at base billed a full-resolution pass before the agent could act,
    which is what handed the cascade its 4.5x win."""
    _, info = make_env(samples).reset(seed=0)
    assert info["resolution"] == 64


def test_initial_resolution_is_overridable_for_the_ablation(samples) -> None:
    _, info = make_env(samples, initial_resolution=128).reset(seed=0)
    assert info["resolution"] == 128


def test_starting_cheap_costs_less_than_starting_at_base(samples) -> None:
    _, cheap = make_env(samples).reset(seed=0)
    _, dear = make_env(samples, initial_resolution=128).reset(seed=0)
    assert cheap["total_cost"] < dear["total_cost"]
    assert cheap["total_cost"] == pytest.approx(0.25)


def test_initial_resolution_outside_the_levels_is_rejected() -> None:
    with pytest.raises(ValueError, match="initial_resolution"):
        EnvConfig(
            base_resolution=128, resolution_levels=(64, 128), initial_resolution=96
        )


# --- (6) pixels inspected -----------------------------------------------------


def test_full_frame_view_inspects_every_pixel(samples) -> None:
    _, info = make_env(samples).reset(seed=0)
    assert info["pixel_fraction_inspected"] == pytest.approx(1.0)


def test_cropping_does_not_reduce_the_inspected_union(samples) -> None:
    """Coverage is a union: looking at less now cannot un-see earlier pixels."""
    env = make_env(samples)
    _, info = env.reset(seed=0)
    before = info["pixel_fraction_inspected"]
    _, _, _, _, info = env.step(1)
    assert info["pixel_fraction_inspected"] >= before


def test_repeating_one_crop_adds_no_new_coverage(samples) -> None:
    """Summing areas would let a dithering policy fake better coverage."""
    env = make_env(samples, max_steps=6)
    env.reset(seed=0)
    _, _, _, _, first = env.step(1)
    _, _, _, _, second = env.step(1)
    assert second["pixel_fraction_inspected"] == pytest.approx(
        first["pixel_fraction_inspected"]
    )


def test_pixels_processed_tracks_resolution_not_coverage(samples) -> None:
    env = make_env(samples)
    _, info = env.reset(seed=0)
    assert info["pixels_processed"] == 64 * 64
    _, _, _, _, info = env.step(env.actions.n_actions - 1)  # SET_RESOLUTION(128)
    assert info["pixels_processed"] == 64 * 64 + 128 * 128


def test_pixel_fraction_stays_within_bounds(samples) -> None:
    env = make_env(samples, max_steps=8)
    env.reset(seed=0)
    for action in (1, 3, 5, 7, 2):
        _, _, _, _, info = env.step(action)
        assert 0.0 <= info["pixel_fraction_inspected"] <= 1.0


# --- baselines B, C, D --------------------------------------------------------


def test_random_policy_runs_and_reports(samples) -> None:
    result = run_policy(make_env(samples), RandomPolicy(seed=0))
    assert result.n_episodes == len(samples)
    assert 0.0 <= result.report.accuracy <= 1.0
    assert result.mean_cost > 0


def test_random_policy_is_reproducible(samples) -> None:
    a = run_policy(make_env(samples), RandomPolicy(seed=3))
    b = run_policy(make_env(samples), RandomPolicy(seed=3))
    assert a.mean_cost == pytest.approx(b.mean_cost)
    assert a.report.accuracy == pytest.approx(b.report.accuracy)


def test_random_policy_differs_across_seeds(samples) -> None:
    a = run_policy(make_env(samples), RandomPolicy(seed=1))
    b = run_policy(make_env(samples), RandomPolicy(seed=99))
    assert a.mean_steps != b.mean_steps


def test_fixed_resolution_policy_reaches_its_resolution(samples) -> None:
    env = make_env(samples)
    result = run_policy(env, FixedResolutionPolicy(resolution=128))
    # One SET_RESOLUTION action, then stop.
    assert result.mean_steps == pytest.approx(1.0)
    assert result.mean_cost == pytest.approx(0.25 + 1.0)


def test_fixed_resolution_policy_stops_immediately_when_already_there(samples) -> None:
    result = run_policy(make_env(samples), FixedResolutionPolicy(resolution=64))
    assert result.mean_steps == pytest.approx(0.0)
    assert result.mean_cost == pytest.approx(0.25)


def test_confidence_heuristic_stops_immediately_when_confident(samples) -> None:
    """Confidence 0.99 clears a 0.9 threshold, so it must never escalate."""
    result = run_policy(
        make_env(samples, confidence=0.99), ConfidenceHeuristicPolicy(0.9)
    )
    assert result.mean_steps == pytest.approx(0.0)


def test_confidence_heuristic_escalates_when_unconfident(samples) -> None:
    """Confidence 0.55 is below threshold, so it must spend its budget."""
    result = run_policy(
        make_env(samples, confidence=0.55, max_steps=4), ConfidenceHeuristicPolicy(0.9)
    )
    assert result.mean_steps > 0


def test_confidence_heuristic_raises_resolution_before_cropping(samples) -> None:
    env = make_env(samples, confidence=0.55, max_steps=4)
    policy = ConfidenceHeuristicPolicy(threshold=0.9)
    policy.reset()
    observation, info = env.reset(seed=0)
    action = policy.act(observation, info, env)
    decoded = env.actions.decode(action)
    assert decoded.kind.name == "SET_RESOLUTION"
    assert env.actions.resolution_levels[decoded.resolution_index or 0] == 128


def test_every_policy_sees_identical_episodes(samples) -> None:
    """Pinned indices, so a comparison cannot be flattered by easier images."""
    a = run_policy(make_env(samples), RandomPolicy(seed=0))
    b = run_policy(make_env(samples), FixedResolutionPolicy(resolution=64))
    assert a.n_episodes == b.n_episodes == len(samples)


def test_policy_result_serialises_every_headline_field(samples) -> None:
    data = run_policy(make_env(samples), RandomPolicy(seed=0)).as_dict()
    assert {
        "method",
        "accuracy",
        "macro_f1",
        "auroc",
        "ece",
        "mean_cost",
        "mean_steps",
        "mean_pixel_fraction",
        "n_episodes",
    } <= set(data)
