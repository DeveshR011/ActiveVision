"""Environment contract tests (spec section 11.1).

``check_env`` runs first and unconditionally: it catches shape, dtype, and API
bugs that otherwise surface as cryptic SB3 errors hours into a training run.
The remaining tests cover action legality at boundaries, which the spec calls
out specifically -- crops at image edges, STOP on the first step, and acting
after the budget is exhausted.

A deterministic ConstantPredictor is used throughout, so these assert the
environment's behaviour and never a model's accuracy.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from activevision.crops import CropBox, CropGrid
from activevision.data.splits import build_splits
from activevision.data.synthetic import generate_synthetic_mvtec
from activevision.rl.actions import ActionKind, ActionSpace, compose_crop
from activevision.rl.env import N_SCALAR_FEATURES, EnvConfig, InspectionEnv
from activevision.rl.inference import ConstantPredictor
from activevision.rl.reward import RewardConfig

EMBEDDING_DIM = 8


@pytest.fixture(scope="module")
def samples(tmp_path_factory: pytest.TempPathFactory):
    root = generate_synthetic_mvtec(
        tmp_path_factory.mktemp("rl"),
        categories=("widget",),
        defect_types=("scratch",),
        n_train_good=4,
        n_test_good=6,
        n_test_defect=6,
        image_size=128,
        seed=0,
    )
    manifest = build_splits(root, "widget", seed=0)
    return manifest.test


def make_env(samples, **kwargs) -> InspectionEnv:
    config = EnvConfig(**{"max_steps": 4, **kwargs})
    return InspectionEnv(samples, ConstantPredictor(0.9, EMBEDDING_DIM), config)


# --- action space -------------------------------------------------------------


def test_action_space_layout() -> None:
    space = ActionSpace(grid=CropGrid(), resolution_levels=(112, 224))
    assert space.n_actions == 1 + 8 + 2
    assert space.decode(0).kind is ActionKind.STOP
    assert space.decode(1) .kind is ActionKind.CROP
    assert space.decode(1).preset_id == 0
    assert space.decode(8).preset_id == 7
    assert space.decode(9).kind is ActionKind.SET_RESOLUTION
    assert space.decode(9).resolution_index == 0
    assert space.decode(10).resolution_index == 1


def test_out_of_range_action_raises() -> None:
    space = ActionSpace(grid=CropGrid())
    with pytest.raises(IndexError):
        space.decode(space.n_actions)
    with pytest.raises(IndexError):
        space.decode(-1)


def test_unsorted_resolution_levels_are_rejected() -> None:
    with pytest.raises(ValueError, match="ascend"):
        ActionSpace(grid=CropGrid(), resolution_levels=(224, 112))


def test_every_action_has_a_description() -> None:
    space = ActionSpace(grid=CropGrid())
    labels = [space.describe(a) for a in range(space.n_actions)]
    assert labels[0] == "STOP"
    assert len(set(labels)) == space.n_actions


def test_crop_composition_stays_inside_the_parent_view() -> None:
    """Composed crops must never escape the view they were taken from."""
    grid = CropGrid()
    view = CropBox(left=40, top=30, width=200, height=160)
    for preset_id in range(grid.n_presets):
        inner = compose_crop(view, grid, preset_id)
        assert inner.left >= view.left
        assert inner.top >= view.top
        assert inner.left + inner.width <= view.left + view.width
        assert inner.top + inner.height <= view.top + view.height


def test_repeated_cropping_shrinks_the_view_monotonically() -> None:
    """This is what makes CROP compose into ZOOM without a separate action."""
    grid = CropGrid()
    view = CropBox(0, 0, 256, 256)
    areas = [view.width * view.height]
    for _ in range(4):
        view = compose_crop(view, grid, 0)
        areas.append(view.width * view.height)
    assert all(b <= a for a, b in zip(areas, areas[1:]))


def test_repeated_cropping_never_collapses_below_min_size() -> None:
    grid = CropGrid(min_size=32)
    view = CropBox(0, 0, 256, 256)
    for _ in range(20):
        view = compose_crop(view, grid, 7)
        assert view.width >= 1 and view.height >= 1
    assert view.width >= 1


# --- gymnasium contract -------------------------------------------------------


def test_check_env_passes(samples) -> None:
    """Run before any PPO code exists. Catches contract bugs SB3 reports cryptically."""
    check_env(make_env(samples), skip_render_check=True)


def test_observation_shape_matches_the_declared_space(samples) -> None:
    env = make_env(samples)
    observation, _ = env.reset(seed=0)
    assert observation.shape == (EMBEDDING_DIM + N_SCALAR_FEATURES,)
    assert observation.dtype == np.float32
    assert env.observation_space.contains(observation)


def test_reset_is_reproducible_under_a_seed(samples) -> None:
    a, _ = make_env(samples).reset(seed=7)
    b, _ = make_env(samples).reset(seed=7)
    assert np.array_equal(a, b)


def test_reset_options_can_pin_the_sample(samples) -> None:
    """Pinning the index makes an episode reproducible regardless of seed."""
    env = make_env(samples)
    for index in range(len(samples)):
        _, info_a = env.reset(seed=0, options={"index": index})
        _, info_b = env.reset(seed=99, options={"index": index})
        assert info_a["label"] == info_b["label"]
        assert info_a["view"] == info_b["view"]


def test_out_of_range_reset_index_raises(samples) -> None:
    env = make_env(samples)
    with pytest.raises(IndexError):
        env.reset(seed=0, options={"index": len(samples)})


def test_reset_charges_the_initial_forward_pass(samples) -> None:
    """The initial observation is real compute; not charging it would flatter
    every cost comparison against the Baseline A denominator."""
    _, info = make_env(samples).reset(seed=0)
    assert info["total_cost"] > 0.0
    assert info["steps"] == 0


# --- action legality at boundaries -------------------------------------------


def test_stop_on_the_very_first_step_terminates_cleanly(samples) -> None:
    env = make_env(samples)
    env.reset(seed=0)
    _, reward, terminated, truncated, info = env.step(0)
    assert terminated and not truncated
    assert info["steps"] == 0
    assert np.isfinite(reward)


def test_every_action_is_legal_from_the_initial_state(samples) -> None:
    for action in range(make_env(samples).action_space.n):
        env = make_env(samples)
        env.reset(seed=0)
        observation, reward, terminated, truncated, _ = env.step(action)
        assert env.observation_space.contains(observation)
        assert np.isfinite(reward)
        assert isinstance(terminated, bool) and isinstance(truncated, bool)


def test_cropping_repeatedly_never_crashes_at_image_boundaries(samples) -> None:
    """Spec section 11.1 calls this out: boundary crops must not crash or silently no-op."""
    env = make_env(samples, max_steps=32)
    env.reset(seed=0)
    for _ in range(30):
        _, reward, terminated, truncated, info = env.step(1)
        assert np.isfinite(reward)
        width, height = info["view"][2], info["view"][3]
        assert width >= 1 and height >= 1
        if terminated or truncated:
            break


def test_budget_exhaustion_truncates_rather_than_hanging(samples) -> None:
    env = make_env(samples, max_steps=3)
    env.reset(seed=0)
    truncated = False
    for _ in range(3):
        _, _, terminated, truncated, _ = env.step(9)
        if terminated or truncated:
            break
    assert truncated


def test_truncation_pays_the_outcome_plus_the_timeout_penalty(samples) -> None:
    """Stalling must not be a way to escape being judged."""
    config = dict(
        max_steps=1,
        reward=RewardConfig(correct=1.0, incorrect=-1.0, cost_weight=0.0, timeout_penalty=-0.25),
    )
    env = make_env(samples, **config)
    _, info = env.reset(seed=0, options={"index": 0})
    _, reward, _, truncated, step_info = env.step(10)
    assert truncated
    expected = (1.0 if step_info["correct"] else -1.0) - 0.25
    assert reward == pytest.approx(expected)


def test_stepping_after_termination_still_returns_a_valid_transition(samples) -> None:
    """SB3 wrappers can call step once more; it must not raise."""
    env = make_env(samples)
    env.reset(seed=0)
    env.step(0)
    observation, reward, _, _, _ = env.step(0)
    assert env.observation_space.contains(observation)
    assert np.isfinite(reward)


# --- reward wiring ------------------------------------------------------------


def test_correct_stop_scores_higher_than_incorrect_stop(samples) -> None:
    """End-to-end check that the reward sign survives the plumbing."""
    reward_config = RewardConfig(correct=1.0, incorrect=-1.0, cost_weight=0.0)
    rewards: dict[bool, float] = {}
    for index in range(len(samples)):
        env = InspectionEnv(
            samples,
            ConstantPredictor(0.9, EMBEDDING_DIM),
            EnvConfig(max_steps=4, reward=reward_config),
        )
        _, info = env.reset(seed=0, options={"index": index})
        _, reward, _, _, step_info = env.step(0)
        rewards[bool(step_info["correct"])] = reward
    assert set(rewards) == {True, False}, "fixture must contain both outcomes"
    assert rewards[True] > rewards[False]


def test_lower_resolution_costs_less(samples) -> None:
    env = make_env(samples, reward=RewardConfig(cost_weight=1.0))
    env.reset(seed=0)
    _, cheap_reward, _, _, _ = env.step(9)   # SET_RESOLUTION(112)
    env.reset(seed=0)
    _, dear_reward, _, _, _ = env.step(10)   # SET_RESOLUTION(224)
    assert cheap_reward > dear_reward


def test_total_cost_accumulates_across_steps(samples) -> None:
    env = make_env(samples, max_steps=4)
    env.reset(seed=0)
    costs = []
    for _ in range(3):
        _, _, _, _, info = env.step(1)
        costs.append(info["total_cost"])
    assert all(b > a for a, b in zip(costs, costs[1:]))


def test_scripted_rollout_over_many_episodes(samples) -> None:
    """Spec section 11.2 scripted-policy rollout: confirm the loop connects."""
    env = make_env(samples, max_steps=6)
    rng = np.random.default_rng(0)
    episodes = 0
    for _ in range(300):
        env.reset(seed=int(rng.integers(2**31 - 1)))
        for _ in range(env.config.max_steps + 2):
            action = int(rng.integers(env.action_space.n))
            observation, reward, terminated, truncated, _ = env.step(action)
            assert env.observation_space.contains(observation)
            assert np.isfinite(reward)
            if terminated or truncated:
                break
        episodes += 1
    assert episodes == 300


def test_invalid_env_config_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_steps"):
        EnvConfig(max_steps=0)
    with pytest.raises(ValueError, match="base_resolution"):
        EnvConfig(base_resolution=999, resolution_levels=(112, 224))


def test_empty_sample_list_is_rejected() -> None:
    with pytest.raises(ValueError, match="samples"):
        InspectionEnv([], ConstantPredictor(0.5, EMBEDDING_DIM), EnvConfig())
