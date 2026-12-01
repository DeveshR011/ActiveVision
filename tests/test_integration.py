"""End-to-end wiring check: data -> degrade -> crop grid -> backbone -> metrics.

Spec section 11.2. Confirms the pieces actually connect before any GPU-hours
are spent training on top of a broken loop. Uses randomly-initialised weights,
so it asserts shapes and contracts, never accuracy.
"""

from __future__ import annotations


import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader  # noqa: E402

from activevision.crops import CropGrid  # noqa: E402
from activevision.data.mvtec import MVTecDataset  # noqa: E402
from activevision.data.splits import build_splits  # noqa: E402
from activevision.data.synthetic import generate_synthetic_mvtec  # noqa: E402
from activevision.metrics import evaluate  # noqa: E402
from activevision.models.classifier import BinaryClassifier, ClassifierRunner  # noqa: E402
from activevision.seeding import set_seed  # noqa: E402
from activevision.vram import snapshot  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module")
def manifest_and_root(tmp_path_factory: pytest.TempPathFactory):
    root = generate_synthetic_mvtec(
        tmp_path_factory.mktemp("integration"),
        categories=("widget",),
        defect_types=("scratch",),
        n_train_good=6,
        n_test_good=6,
        n_test_defect=6,
        image_size=96,
        seed=0,
    )
    return build_splits(root, "widget", seed=0), root


@pytest.mark.parametrize("device", DEVICES)
def test_full_pipeline_runs_end_to_end(manifest_and_root, device: str) -> None:
    manifest, _ = manifest_and_root
    set_seed(0)
    dataset = MVTecDataset(
        manifest.test, image_size=64, degrade_axis="blur", degrade_severity=2
    )
    loader = DataLoader(dataset, batch_size=4, num_workers=0)

    model = BinaryClassifier("mobilenetv3_small", pretrained=False)
    runner = ClassifierRunner(model, device=device)
    labels, prediction, seconds_per_image = runner.predict_loader(loader)

    assert len(prediction) == len(dataset)
    assert prediction.prob.shape == (len(dataset),)
    assert prediction.embedding.shape == (len(dataset), model.embedding_dim)
    assert np.all((prediction.prob >= 0) & (prediction.prob <= 1))
    assert np.all(np.isfinite(prediction.logits))
    assert seconds_per_image > 0

    report = evaluate(labels, prediction.prob)
    assert 0.0 <= report.accuracy <= 1.0
    assert 0.0 <= report.ece <= 1.0


@pytest.mark.parametrize("device", DEVICES)
def test_every_crop_preset_flows_through_the_model(
    manifest_and_root, device: str
) -> None:
    """The oracle experiment depends on every preset producing a valid batch."""
    manifest, _ = manifest_and_root
    grid = CropGrid()
    model = BinaryClassifier("mobilenetv3_small", pretrained=False)
    runner = ClassifierRunner(model, device=device)

    image_shape = MVTecDataset(manifest.test, image_size=64).raw_image(0).shape[:2]
    for preset_id in range(grid.n_presets):
        box = grid.box(preset_id, image_shape)
        dataset = MVTecDataset(manifest.test, image_size=64, crop=box)
        loader = DataLoader(dataset, batch_size=8, num_workers=0)
        _, prediction, _ = runner.predict_loader(loader)
        assert len(prediction) == len(dataset)
        assert np.all(np.isfinite(prediction.prob))


def test_predictions_are_reproducible_under_a_fixed_seed(manifest_and_root) -> None:
    manifest, _ = manifest_and_root
    loader = DataLoader(
        MVTecDataset(manifest.test, image_size=64), batch_size=4, num_workers=0
    )

    set_seed(123)
    first = ClassifierRunner(
        BinaryClassifier("mobilenetv3_small", pretrained=False), device="cpu"
    ).predict_loader(loader)[1]
    set_seed(123)
    second = ClassifierRunner(
        BinaryClassifier("mobilenetv3_small", pretrained=False), device="cpu"
    ).predict_loader(loader)[1]

    assert np.allclose(first.prob, second.prob)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_vram_returns_to_baseline_after_the_model_is_released(
    manifest_and_root,
) -> None:
    """Spec section 11.2: silent VRAM leaks are the usual cause of a 3-hour OOM."""
    from activevision.vram import empty_cache

    def load_and_predict() -> ClassifierRunner:
        runner = ClassifierRunner(
            BinaryClassifier("mobilenetv3_small", pretrained=False), device="cuda"
        )
        runner.predict(torch.randn(4, 3, 64, 64))
        return runner

    # The first matrix multiply makes PyTorch allocate a cuBLAS workspace that
    # it keeps for the life of the process (about 9 MiB on PyTorch 2.10). That
    # is not a leak, so a warm-up model claims it before the baseline is read.
    runner = load_and_predict()
    del runner
    empty_cache()
    baseline = snapshot().allocated_mb

    runner = load_and_predict()
    assert snapshot().allocated_mb > baseline

    del runner
    empty_cache()
    assert snapshot().allocated_mb <= baseline + 1.0
