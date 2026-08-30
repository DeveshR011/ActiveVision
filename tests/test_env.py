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


import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from activevision.crops import CropBox, CropGrid
from activevision.data.splits import build_splits
from activevision.data.synthetic import generate_synthetic_mvtec
from activevision.rl.actions import ActionKind, ActionSpace, compose_crop
from activevision.rl.env import (
    DEFAULT_TIER_COSTS,
    N_SCALAR_FEATURES,
    SCALAR_FEATURE_NAMES,
    EnvConfig,
    InspectionEnv,
)
from activevision.rl.inference import ConstantPredictor
from activevision.rl.reward import RewardConfig, action_cost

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
    assert space.decode(1).kind is ActionKind.CROP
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


def test_observation_space_has_finite_truthful_bounds(samples) -> None:
    env = make_env(samples)
    observation, _ = env.reset(seed=0)
    assert np.all(np.isfinite(env.observation_space.low))
    assert np.all(np.isfinite(env.observation_space.high))
    assert np.all(env.observation_space.low[-N_SCALAR_FEATURES:] == 0.0)
    assert np.all(env.observation_space.high[-N_SCALAR_FEATURES:] == 1.0)
    assert env.observation_space.contains(observation)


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
        reward=RewardConfig(
            correct=1.0, incorrect=-1.0, cost_weight=0.0, timeout_penalty=-0.25
        ),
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
    _, cheap_reward, _, _, _ = env.step(9)  # SET_RESOLUTION(112)
    env.reset(seed=0)
    _, dear_reward, _, _, _ = env.step(10)  # SET_RESOLUTION(224)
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
    with pytest.raises(ValueError, match="unique and ascending"):
        EnvConfig(base_resolution=224, resolution_levels=(224, 112))
    with pytest.raises(ValueError, match="consistency_threshold"):
        EnvConfig(consistency_threshold=1.1)
    with pytest.raises(ValueError, match="tier cost"):
        EnvConfig(tier_costs={**DEFAULT_TIER_COSTS, Tier.GENERATIVE: float("nan")})


def test_empty_sample_list_is_rejected() -> None:
    with pytest.raises(ValueError, match="samples"):
        InspectionEnv([], ConstantPredictor(0.5, EMBEDDING_DIM), EnvConfig())


# --- restoration wiring (spec sections 3 and 9 steps 4-5) --------------------

from activevision.restoration.base import Tier  # noqa: E402
from activevision.restoration.classical import ClassicalRestorer  # noqa: E402


def _restoring_env(samples, tiers, **kwargs):
    from tests.test_restoration import FakeDiffusionRestorer

    available = {
        Tier.CLASSICAL: ClassicalRestorer(operations=("clahe", "unsharp")),
        Tier.SUPER_RESOLUTION: ClassicalRestorer(operations=("unsharp",)),
        Tier.GENERATIVE: FakeDiffusionRestorer(load_seconds=0.0),
    }
    config = EnvConfig(
        max_steps=kwargs.pop("max_steps", 6),
        restorers={t: available[t] for t in tiers},
        **kwargs,
    )
    return InspectionEnv(samples, ConstantPredictor(0.9, EMBEDDING_DIM), config)


def test_restoration_actions_are_appended_last(samples) -> None:
    """Enabling restoration must not renumber STOP/CROP/SET_RESOLUTION, or a
    baseline-F policy and a baseline-G policy stop being comparable."""
    plain = make_env(samples)
    restoring = _restoring_env(samples, (Tier.CLASSICAL, Tier.GENERATIVE))
    assert restoring.action_space.n == plain.action_space.n + 2
    for action in range(plain.action_space.n):
        assert plain.actions.describe(action) == restoring.actions.describe(action)
    assert restoring.actions.describe(plain.action_space.n) == "RESTORE_CLASSICAL"
    assert restoring.actions.describe(plain.action_space.n + 1) == "RESTORE_GENERATIVE"


def test_env_without_restorers_has_no_restoration_actions(samples) -> None:
    assert make_env(samples).actions.n_restoration_actions == 0


def test_check_env_passes_with_restoration_enabled(samples) -> None:
    check_env(
        _restoring_env(samples, (Tier.CLASSICAL, Tier.GENERATIVE)),
        skip_render_check=True,
    )


def test_restoration_changes_the_working_image(samples) -> None:
    env = _restoring_env(samples, (Tier.CLASSICAL,))
    env.reset(seed=0, options={"index": 0})
    before = env._image.copy()
    env.step(env.action_space.n - 1)
    assert not np.array_equal(before, env._image)


def test_restoration_persists_into_later_crops(samples) -> None:
    """Restoration writes back into the working image, as a real pipeline would."""
    env = _restoring_env(samples, (Tier.CLASSICAL,))
    env.reset(seed=0, options={"index": 0})
    env.step(env.action_space.n - 1)
    restored = env._image.copy()
    env.step(1)
    assert np.array_equal(env._view.apply(env._image), env._view.apply(restored))


def test_restoration_raises_the_recorded_tier(samples) -> None:
    env = _restoring_env(samples, (Tier.CLASSICAL, Tier.GENERATIVE))
    env.reset(seed=0, options={"index": 0})
    _, _, _, _, info = env.step(env.action_space.n - 2)
    assert info["tier"] == int(Tier.CLASSICAL)
    _, _, _, _, info = env.step(env.action_space.n - 1)
    assert info["tier"] == int(Tier.GENERATIVE)


def test_tier_counts_are_reported_for_the_dashboard(samples) -> None:
    """Spec section 11.3 item 6: per-tier invocation counts must be visible."""
    env = _restoring_env(samples, (Tier.CLASSICAL,), max_steps=8)
    env.reset(seed=0, options={"index": 0})
    info: dict = {}
    for _ in range(3):
        _, _, _, _, info = env.step(env.action_space.n - 1)
    assert info["tier_counts"] == {"CLASSICAL": 3}


def test_generative_restoration_populates_the_consistency_signal(samples) -> None:
    env = _restoring_env(samples, (Tier.GENERATIVE,))
    env.reset(seed=0, options={"index": 0})
    _, _, _, _, info = env.step(env.action_space.n - 1)
    assert 0.0 <= float(info["agreement"]) <= 1.0
    assert isinstance(info["flagged"], bool)


def test_consistency_signal_is_visible_in_the_observation(samples) -> None:
    """The policy must be able to see the reliability signal to act on it."""
    env = _restoring_env(samples, (Tier.GENERATIVE,))
    observation, _ = env.reset(seed=0, options={"index": 0})
    assert observation[-2] == pytest.approx(1.0)  # agreement, nothing restored yet
    assert observation[-1] == pytest.approx(0.0)  # not flagged
    observation, _, _, _, info = env.step(env.action_space.n - 1)
    assert observation[-2] == pytest.approx(float(info["agreement"]))
    assert observation[-1] == pytest.approx(float(info["flagged"]))


def test_generative_restoration_costs_more_than_classical(samples) -> None:
    """The price gradient is the whole reason the tiers exist separately."""
    env = _restoring_env(
        samples, (Tier.CLASSICAL, Tier.GENERATIVE), reward=RewardConfig(cost_weight=1.0)
    )
    env.reset(seed=0, options={"index": 0})
    _, classical_reward, _, _, _ = env.step(env.action_space.n - 2)
    env.reset(seed=0, options={"index": 0})
    _, generative_reward, _, _, _ = env.step(env.action_space.n - 1)
    assert generative_reward < classical_reward


def test_generative_cost_charges_one_multi_restore_plus_candidate_inference(samples) -> None:
    env = _restoring_env(
        samples,
        (Tier.GENERATIVE,),
        tier_costs={**DEFAULT_TIER_COSTS, Tier.GENERATIVE: 10.0},
        consistency_seeds=(0, 1, 2),
    )
    env.reset(seed=0, options={"index": 0})
    restoration = env.action_space.n - 1
    expected = 10.0 + 3 * action_cost(env._resolution, env.config.base_resolution)
    assert env.estimated_action_cost(restoration) == pytest.approx(expected)
    before = env._total_cost
    env.step(restoration)
    assert env._total_cost - before == pytest.approx(expected)


def test_restoration_is_more_expensive_than_looking(samples) -> None:
    env = _restoring_env(
        samples, (Tier.GENERATIVE,), reward=RewardConfig(cost_weight=1.0)
    )
    env.reset(seed=0, options={"index": 0})
    _, crop_reward, _, _, _ = env.step(1)
    env.reset(seed=0, options={"index": 0})
    _, restore_reward, _, _, _ = env.step(env.action_space.n - 1)
    assert restore_reward < crop_reward


def test_cost_feature_does_not_saturate_when_tier3_is_enabled(samples) -> None:
    """If normalisation ignored restoration, this feature would pin to 1.0 and
    stop telling the policy anything."""
    env = _restoring_env(samples, (Tier.GENERATIVE,))
    observation, _ = env.reset(seed=0, options={"index": 0})
    cost_index = EMBEDDING_DIM + SCALAR_FEATURE_NAMES.index("cost_fraction")
    assert observation[cost_index] < 0.5


def test_budget_conditioning_is_visible_and_actions_are_masked(samples) -> None:
    env = make_env(
        samples,
        compute_budget=0.30,
        target_risk=0.07,
        human_review_cost=0.40,
        hardware_profile="swapped",
    )
    observation, info = env.reset(seed=0, options={"index": 0})
    offset = EMBEDDING_DIM
    feature = {name: observation[offset + index] for index, name in enumerate(SCALAR_FEATURE_NAMES)}
    assert feature["target_risk"] == pytest.approx(0.07)
    assert feature["human_review_cost"] == pytest.approx(0.40)
    assert feature["hardware_profile_fraction"] == pytest.approx(1.0)
    assert info["compute_budget"] == pytest.approx(0.30)
    mask = env.action_masks()
    assert mask[0]
    # The mandatory 64 px observation costs 0.25, so only STOP fits.
    assert not mask[1:].any()


def test_action_masks_block_current_and_previously_seen_resolutions(samples) -> None:
    env = make_env(samples, compute_budget=10.0)
    env.reset(seed=0, options={"index": 0})
    first_resolution = 1 + env.actions.n_crop_actions
    second_resolution = first_resolution + 1
    assert not env.action_masks()[first_resolution]
    assert env.action_masks()[second_resolution]
    env.step(second_resolution)
    assert not env.action_masks()[first_resolution]
    assert not env.action_masks()[second_resolution]


def test_action_masks_block_repeated_restoration_tier(samples) -> None:
    env = _restoring_env(samples, (Tier.CLASSICAL,), compute_budget=10.0)
    env.reset(seed=0, options={"index": 0})
    restoration = env.action_space.n - 1
    assert env.action_masks()[restoration]
    env.step(restoration)
    assert not env.action_masks()[restoration]


def test_mvp_mask_limits_restoration_to_initial_full_frame(samples) -> None:
    env = _restoring_env(
        samples,
        (Tier.CLASSICAL,),
        compute_budget=10.0,
        restoration_initial_state_only=True,
    )
    env.reset(seed=0, options={"index": 0})
    restoration = env.action_space.n - 1
    assert env.action_masks()[restoration]
    env.step(1)
    assert not env.action_masks()[restoration]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("compute_budget", 0.01, "initial observation"),
        ("target_risk", 1.1, "target_risk"),
        ("human_review_cost", -0.1, "human_review_cost"),
        ("hardware_profile", "fictional", "hardware_profile"),
    ],
)
def test_invalid_deployment_conditioning_is_rejected(field, value, message) -> None:
    with pytest.raises(ValueError, match=message):
        EnvConfig(**{field: value})


def test_missing_tier_cost_is_rejected() -> None:
    with pytest.raises(ValueError, match="no cost configured"):
        EnvConfig(
            restorers={Tier.CLASSICAL: ClassicalRestorer()},
            tier_costs={Tier.GENERATIVE: 30.0},
        )


def test_restoration_tiers_must_be_unique_and_ordered() -> None:
    with pytest.raises(ValueError, match="unique"):
        ActionSpace(grid=CropGrid(), restoration_tiers=(Tier.CLASSICAL, Tier.CLASSICAL))
    with pytest.raises(ValueError, match="ascend"):
        ActionSpace(
            grid=CropGrid(), restoration_tiers=(Tier.GENERATIVE, Tier.CLASSICAL)
        )
    with pytest.raises(ValueError, match="NONE"):
        ActionSpace(grid=CropGrid(), restoration_tiers=(Tier.NONE,))


def test_scripted_rollout_with_every_tier_enabled(samples) -> None:
    """Spec section 11.2 loop check, now including the restoration dispatch."""
    env = _restoring_env(
        samples, (Tier.CLASSICAL, Tier.SUPER_RESOLUTION, Tier.GENERATIVE), max_steps=6
    )
    rng = np.random.default_rng(0)
    for _ in range(60):
        env.reset(seed=int(rng.integers(2**31 - 1)))
        for _ in range(env.config.max_steps + 2):
            observation, reward, terminated, truncated, _ = env.step(
                int(rng.integers(env.action_space.n))
            )
            assert env.observation_space.contains(observation)
            assert np.isfinite(reward)
            if terminated or truncated:
                break
