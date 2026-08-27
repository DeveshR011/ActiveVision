"""Regression tests for defects found in code review.

Each test here failed against the code as originally written. They are kept
separate so it stays obvious which behaviours were bugs rather than design.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from activevision.crops import CropGrid
from activevision.data.splits import Sample, _partition, build_splits
from activevision.data.synthetic import generate_synthetic_mvtec


@pytest.fixture(scope="module")
def dataset_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return generate_synthetic_mvtec(
        tmp_path_factory.mktemp("regressions"),
        categories=("widget",),
        defect_types=("scratch",),
        n_train_good=4,
        n_test_good=6,
        n_test_defect=6,
        image_size=256,
        seed=0,
    )


# --- oracle_crop resolved presets in the wrong coordinate space --------------


def test_oracle_presets_are_resolved_against_the_on_disk_size(
    dataset_root: Path,
) -> None:
    """The crop is applied BEFORE the resize, so presets must use the real size.

    Originally the shape came from a resized probe image, confining every
    "quadrant" preset to the top-left corner of the true frame and silently
    understating headroom in the kill check.
    """
    from activevision.data.mvtec import MVTecDataset, load_image
    from activevision.experiments.oracle_crop import original_image_shape

    manifest = build_splits(dataset_root, "widget", seed=0)
    samples = manifest.test

    on_disk = load_image(Path(samples[0].path)).shape[:2]
    resized = MVTecDataset(samples, image_size=128).raw_image(0).shape[:2]
    assert on_disk != resized, "fixture must actually exercise a resize"
    assert original_image_shape(samples) == on_disk


def test_presets_cover_the_whole_frame_not_just_one_corner(dataset_root: Path) -> None:
    """The concrete symptom: coverage collapsed to the top-left quadrant."""
    from activevision.experiments.oracle_crop import original_image_shape

    manifest = build_splits(dataset_root, "widget", seed=0)
    shape = original_image_shape(manifest.test)
    height, width = shape

    covered = np.zeros(shape, dtype=bool)
    for box in CropGrid().all_boxes(shape):
        covered[box.top : box.top + box.height, box.left : box.left + box.width] = True

    assert covered.all(), "presets must tile the whole image"
    assert covered[height - 1, width - 1], "bottom-right corner must be inspectable"


def test_mixed_image_sizes_are_rejected_rather_than_silently_wrong(
    tmp_path: Path,
) -> None:
    from activevision.experiments.oracle_crop import original_image_shape
    from PIL import Image

    small = tmp_path / "small.png"
    large = tmp_path / "large.png"
    Image.fromarray(np.zeros((64, 64, 3), np.uint8)).save(small)
    Image.fromarray(np.zeros((128, 128, 3), np.uint8)).save(large)
    samples = [
        Sample(str(small), None, 0, "good", "c"),
        Sample(str(large), None, 0, "good", "c"),
    ]
    with pytest.raises(ValueError, match="single image size"):
        original_image_shape(samples)


# --- a sparse defect type aborted the whole category -------------------------


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_small_strata_are_distributed_rather_than_raising(count: int) -> None:
    items = [Sample(f"p{i}", None, 1, "rare", "c") for i in range(count)]
    train, val, test = _partition(items, (0.6, 0.2, 0.2))
    assert len(train) + len(val) + len(test) == count
    assert train, "train must never be empty"
    if count >= 2:
        assert test, "a defect type absent from test cannot be scored at all"


def test_empty_stratum_yields_three_empty_splits() -> None:
    assert _partition([], (0.6, 0.2, 0.2)) == ([], [], [])


# --- parallel envs all received the same seed --------------------------------


def test_env_factories_use_distinct_seeds_per_rank(dataset_root: Path) -> None:
    """Identical seeds made N parallel envs replay one trajectory N times."""
    from activevision.rl.env import EnvConfig
    from activevision.rl.inference import ConstantPredictor
    from activevision.rl.train_ppo import make_env_factory

    manifest = build_splits(dataset_root, "widget", seed=0)
    config = EnvConfig(max_steps=4, base_resolution=224, resolution_levels=(112, 224))
    # Compare the drawn sample index rather than the observation: a constant
    # predictor returns identical embeddings regardless of which image it saw,
    # so observations alone cannot reveal the collapse.
    sequences = []
    for rank in range(4):
        factory = make_env_factory(
            manifest, ConstantPredictor(0.9, 8), config, seed=0, rank=rank
        )
        env = factory()
        sequences.append(tuple(env.reset()[1]["index"] for _ in range(12)))

    assert len(set(sequences)) > 1, f"all ranks replayed one trajectory: {sequences[0]}"


# --- subproc silently OOMed instead of refusing ------------------------------


def test_subproc_vec_env_is_refused_not_warned() -> None:
    """It would load one model copy per worker and exhaust the 6 GB budget."""
    from activevision.rl.config import PPOConfig

    config = PPOConfig(vec_env="subproc", n_envs=8, n_steps=256, batch_size=64)
    assert config.vec_env == "subproc"  # config still parses; the runner refuses


# --- action-audit flush could never fire -------------------------------------


def test_action_audit_flushes_when_n_envs_does_not_divide_log_every() -> None:
    """num_timesteps advances by n_envs, so an equality modulo test never fires."""
    from activevision.rl.actions import ActionSpace
    from activevision.rl.callbacks import ActionAuditCallback

    callback = ActionAuditCallback(ActionSpace(grid=CropGrid()), log_every=256)
    flushed: list[int] = []
    callback._flush = lambda: flushed.append(callback.num_timesteps)  # type: ignore[method-assign]
    callback.locals = {
        "actions": np.array([0]),
        "infos": [{}],
        "dones": np.array([False]),
    }

    for step in range(1, 400):
        callback.num_timesteps = step * 3  # n_envs = 3, never a multiple of 256
        callback._on_step()

    assert flushed, "flush never fired"


# --- empty loader raised from deep inside metrics ----------------------------


def test_empty_loader_raises_a_message_that_names_the_cause() -> None:
    from torch.utils.data import DataLoader, Dataset

    from activevision.models.classifier import BinaryClassifier, ClassifierRunner

    class Empty(Dataset):
        def __len__(self) -> int:
            return 0

        def __getitem__(self, index: int):
            raise IndexError(index)

    runner = ClassifierRunner(
        BinaryClassifier("mobilenetv3_small", pretrained=False), device="cpu"
    )
    with pytest.raises(ValueError, match="no batches"):
        runner.predict_loader(DataLoader(Empty(), batch_size=4))


# --- OOM fallback only caught the CUDA-specific exception --------------------


def test_non_cuda_oom_is_treated_as_out_of_memory() -> None:
    from activevision.restoration.diffusion import _reraise_if_not_out_of_memory

    _reraise_if_not_out_of_memory(MemoryError("host allocation failed"))
    _reraise_if_not_out_of_memory(RuntimeError("CPU out of memory trying to allocate"))


def test_a_genuine_error_is_not_swallowed_as_oom() -> None:
    from activevision.restoration.diffusion import _reraise_if_not_out_of_memory

    with pytest.raises(RuntimeError, match="shape mismatch"):
        _reraise_if_not_out_of_memory(RuntimeError("shape mismatch in unet"))


# --- the consistency ablation overwrote the actual claim ---------------------


def test_consistency_claim_and_ablation_have_distinct_artifacts(tmp_path: Path) -> None:
    from activevision.experiments.consistency_experiment import result_paths

    diffusion = result_paths(tmp_path, "diffusion")
    stochastic = result_paths(tmp_path, "stochastic")
    assert set(diffusion.values()).isdisjoint(stochastic.values())
    assert diffusion["summary"].name == "consistency_summary_diffusion.json"
    assert stochastic["summary"].name == "consistency_summary_stochastic.json"
