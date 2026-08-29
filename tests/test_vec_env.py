"""Batched inference and the lockstep vec env (spec section 10.1)."""
from __future__ import annotations

import numpy as np
import pytest
from sb3_contrib.common.maskable.utils import get_action_masks, is_masking_supported

torch = pytest.importorskip("torch")

from activevision.data.splits import build_splits  # noqa: E402
from activevision.data.synthetic import generate_synthetic_mvtec  # noqa: E402
from activevision.models.classifier import BinaryClassifier, ClassifierRunner  # noqa: E402
from activevision.rl.env import EnvConfig, InspectionEnv  # noqa: E402
from activevision.rl.inference import BatchedPredictor, LocalPredictor  # noqa: E402
from activevision.rl.vec_env import BatchedInspectionVecEnv  # noqa: E402


@pytest.fixture(scope="module")
def samples(tmp_path_factory: pytest.TempPathFactory):
    root = generate_synthetic_mvtec(
        tmp_path_factory.mktemp("vecenv"),
        categories=("widget",),
        defect_types=("scratch",),
        n_train_good=4,
        n_test_good=9,
        n_test_defect=9,
        image_size=128,
        seed=0,
    )
    return build_splits(root, "widget", seed=0).test


@pytest.fixture(scope="module")
def model():
    return BinaryClassifier("smallcnn", pretrained=False)


def config() -> EnvConfig:
    return EnvConfig(max_steps=4, base_resolution=128, resolution_levels=(64, 128))


# --- BatchedPredictor ---------------------------------------------------------


def test_batched_and_sequential_agree_exactly(samples, model) -> None:
    """Batching must be an optimisation, not a change of answer."""
    views = [
        np.random.default_rng(i).integers(0, 255, (96, 96, 3)).astype(np.uint8)
        for i in range(6)
    ]
    batched = BatchedPredictor(ClassifierRunner(model, device="cpu"))
    local = LocalPredictor(ClassifierRunner(model, device="cpu"))

    for got, want in zip(batched.predict_views(views, [64] * 6),
                         [local.predict_view(v, 64) for v in views]):
        assert got.prob == pytest.approx(want.prob, abs=1e-5)
        assert got.embedding == pytest.approx(want.embedding, abs=1e-4)


def test_one_batch_per_resolution_group(samples, model) -> None:
    """A batch must share a tensor shape, so views group by resolution."""
    views = [np.zeros((64, 64, 3), np.uint8) for _ in range(8)]
    predictor = BatchedPredictor(ClassifierRunner(model, device="cpu"), max_batch=32)
    predictor.predict_views(views, [64] * 4 + [128] * 4)
    assert predictor.batches_run == 2
    assert predictor.views_classified == 8


def test_max_batch_is_respected(model) -> None:
    predictor = BatchedPredictor(ClassifierRunner(model, device="cpu"), max_batch=3)
    predictor.predict_views([np.zeros((64, 64, 3), np.uint8)] * 7, [64] * 7)
    assert predictor.batches_run == 3  # 3 + 3 + 1


def test_results_keep_caller_order_across_resolution_groups(model) -> None:
    """Grouping reorders work internally; results must not be reordered."""
    views = [np.full((64, 64, 3), fill, np.uint8) for fill in (10, 200, 10, 200)]
    predictor = BatchedPredictor(ClassifierRunner(model, device="cpu"))
    out = predictor.predict_views(views, [128, 64, 128, 64])
    assert out[0].prob == pytest.approx(out[2].prob, abs=1e-5)
    assert out[1].prob == pytest.approx(out[3].prob, abs=1e-5)


def test_empty_input_returns_empty(model) -> None:
    assert BatchedPredictor(ClassifierRunner(model, device="cpu")).predict_views([], []) == []


def test_length_mismatch_raises(model) -> None:
    predictor = BatchedPredictor(ClassifierRunner(model, device="cpu"))
    with pytest.raises(ValueError, match="same length"):
        predictor.predict_views([np.zeros((8, 8, 3), np.uint8)], [64, 128])


def test_invalid_max_batch_raises(model) -> None:
    with pytest.raises(ValueError, match="max_batch"):
        BatchedPredictor(ClassifierRunner(model, device="cpu"), max_batch=0)


# --- begin_step / finish_step split ------------------------------------------


def test_split_step_matches_plain_step(samples, model) -> None:
    """The split is a refactor: identical trajectories, or it is a bug."""
    predictor = LocalPredictor(ClassifierRunner(model, device="cpu"))
    plain = InspectionEnv(samples, predictor, config())
    split = InspectionEnv(samples, predictor, config())
    plain.reset(seed=0, options={"index": 0})
    split.reset(seed=0, options={"index": 0})

    for action in (1, 9, 3, 0):
        _, reward_a, term_a, trunc_a, info_a = plain.step(action)
        request = split.begin_step(action)
        prediction = (
            None if request is None
            else predictor.predict_view(request.view, request.resolution)
        )
        _, reward_b, term_b, trunc_b, info_b = split.finish_step(prediction)

        assert reward_a == pytest.approx(reward_b)
        assert (term_a, trunc_a) == (term_b, trunc_b)
        assert info_a["total_cost"] == pytest.approx(info_b["total_cost"])
        if term_a or trunc_a:
            break


def test_finish_before_begin_is_rejected(samples, model) -> None:
    env = InspectionEnv(samples, LocalPredictor(ClassifierRunner(model, device="cpu")), config())
    env.reset(seed=0)
    with pytest.raises(AssertionError, match="before begin_step"):
        env.finish_step(None)


def test_stop_needs_no_classification(samples, model) -> None:
    env = InspectionEnv(samples, LocalPredictor(ClassifierRunner(model, device="cpu")), config())
    env.reset(seed=0)
    assert env.begin_step(0) is None


# --- the vec env --------------------------------------------------------------


def make_vec(samples, model, n_envs: int = 4) -> BatchedInspectionVecEnv:
    predictor = BatchedPredictor(ClassifierRunner(model, device="cpu"))
    return BatchedInspectionVecEnv(
        [(lambda: InspectionEnv(samples, predictor, config())) for _ in range(n_envs)],
        predictor,
    )


def test_vec_env_shapes(samples, model) -> None:
    vec = make_vec(samples, model)
    observations = vec.reset()
    assert observations.shape == (4, *vec.observation_space.shape)

    vec.step_async(np.array([1, 9, 0, 3]))
    observations, rewards, dones, infos = vec.step_wait()
    assert observations.shape == (4, *vec.observation_space.shape)
    assert rewards.shape == (4,) and dones.shape == (4,)
    assert len(infos) == 4


def test_vec_env_exposes_maskable_ppo_action_masks(samples, model) -> None:
    vec = make_vec(samples, model)
    try:
        vec.reset()
        assert is_masking_supported(vec)
        masks = get_action_masks(vec)
        assert masks.shape == (vec.num_envs, vec.action_space.n)
        assert masks.dtype == np.bool_
        assert masks[:, 0].all()
    finally:
        vec.close()


def test_vec_env_uses_one_batch_per_step(samples, model) -> None:
    """The whole point: N envs, one forward pass -- not N."""
    vec = make_vec(samples, model, n_envs=4)
    vec.reset()
    before = vec.predictor.batches_run
    vec.step_async(np.array([1, 1, 1, 1]))  # all crops, all at one resolution
    vec.step_wait()
    assert vec.predictor.batches_run - before == 1
    assert vec.predictor.views_classified >= 4


def test_stop_actions_are_excluded_from_the_step_batch(samples, model) -> None:
    """STOP needs no new view; the two auto-resets it triggers do."""
    vec = make_vec(samples, model, n_envs=4)
    vec.reset()
    before = vec.predictor.views_classified
    vec.step_async(np.array([0, 0, 1, 1]))  # two STOP, two crops
    vec.step_wait()
    # 2 crops classified, plus 2 batched auto-resets for the stopped envs.
    assert vec.predictor.views_classified - before == 4


def test_auto_reset_is_batched_not_one_call_per_env(samples, model) -> None:
    """All three STOP, so the only work is three resets -- in ONE batch.

    Resetting envs individually would issue one unbatched call each, which
    undoes the batching exactly when episodes are short.
    """
    vec = make_vec(samples, model, n_envs=3)
    vec.reset()
    before = vec.predictor.batches_run
    vec.step_async(np.array([0, 0, 0]))
    _, _, dones, _ = vec.step_wait()
    assert dones.all()
    assert vec.predictor.batches_run - before == 1


def test_reset_batches_all_envs_into_one_pass(samples, model) -> None:
    vec = make_vec(samples, model, n_envs=4)
    before = vec.predictor.batches_run
    vec.reset()
    assert vec.predictor.batches_run - before == 1


def test_vec_env_auto_resets_and_reports_terminal_observation(samples, model) -> None:
    vec = make_vec(samples, model, n_envs=2)
    vec.reset()
    vec.step_async(np.array([0, 0]))
    _, _, dones, infos = vec.step_wait()
    assert dones.all()
    for info in infos:
        assert "terminal_observation" in info


def test_vec_env_rejects_unshared_predictors(samples, model) -> None:
    """One model copy per env is exactly the VRAM trap section 10.1 warns about."""
    shared = BatchedPredictor(ClassifierRunner(model, device="cpu"))
    other = BatchedPredictor(ClassifierRunner(model, device="cpu"))
    with pytest.raises(ValueError, match="share the batching predictor"):
        BatchedInspectionVecEnv(
            [lambda: InspectionEnv(samples, other, config())], shared
        )


def test_vec_env_seeds_ranks_distinctly(samples, model) -> None:
    vec = make_vec(samples, model, n_envs=3)
    assert vec.seed(5) == [5, 6, 7]


def test_empty_factory_list_is_rejected(model) -> None:
    predictor = BatchedPredictor(ClassifierRunner(model, device="cpu"))
    with pytest.raises(ValueError, match="at least one"):
        BatchedInspectionVecEnv([], predictor)


def test_vec_env_matches_single_env_trajectories(samples, model) -> None:
    """Batching must not change what the environments actually do."""
    predictor = BatchedPredictor(ClassifierRunner(model, device="cpu"))
    vec = BatchedInspectionVecEnv(
        [(lambda: InspectionEnv(samples, predictor, config())) for _ in range(2)],
        predictor,
        auto_reset=False,
    )
    for env, index in zip(vec.envs, (0, 1)):
        env.reset(seed=index, options={"index": index})

    solo_predictor = LocalPredictor(ClassifierRunner(model, device="cpu"))
    solo = [InspectionEnv(samples, solo_predictor, config()) for _ in range(2)]
    for env, index in zip(solo, (0, 1)):
        env.reset(seed=index, options={"index": index})

    vec.step_async(np.array([1, 3]))
    _, rewards, _, infos = vec.step_wait()
    expected = [env.step(action)[1] for env, action in zip(solo, (1, 3))]
    assert rewards == pytest.approx(expected, abs=1e-5)
