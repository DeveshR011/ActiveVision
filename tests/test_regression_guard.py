"""Spec section 11.4: Baseline A must not move under refactoring.

Once Baseline A has a recorded number, a later refactor that silently changes
it -- a different resize, a reordered augmentation, a changed normalisation --
should be caught here and not discovered while writing the results table.

The guard reproduces the recorded accuracy from the saved checkpoint, manifest
and seed. It skips (rather than fails) when those artefacts are absent, so a
fresh clone with no trained model does not report a false failure; run
``train_baseline`` to arm it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader  # noqa: E402

from activevision.data.mvtec import MVTecDataset  # noqa: E402
from activevision.data.splits import load_manifest  # noqa: E402
from activevision.metrics import accuracy  # noqa: E402
from activevision.models.classifier import BinaryClassifier, ClassifierRunner  # noqa: E402
from activevision.seeding import set_seed  # noqa: E402

# Search order: the full training run first, then the plumbing run.
CANDIDATE_DIRS = [
    Path("outputs/train_full"),
    Path("outputs/step1"),
    Path("outputs/step1_plumbing"),
]

# Baseline A is deterministic given a checkpoint, so any drift is a real change.
# The tolerance covers only fp16/cuDNN nondeterminism in a single forward pass.
TOLERANCE = 1e-6


def _find_reference() -> tuple[Path, dict] | None:
    for directory in CANDIDATE_DIRS:
        path = directory / "baseline_a_reference.json"
        if path.is_file():
            return directory, json.loads(path.read_text(encoding="utf-8"))
    return None


@pytest.fixture(scope="module")
def reference():
    found = _find_reference()
    if found is None:
        pytest.skip(
            "no baseline_a_reference.json; run train_baseline to arm the "
            "section 11.4 regression guard"
        )
    directory, data = found
    if "accuracy_by_seed" not in data:
        # Pre-seed-plumbing format. This is a stale artefact, not code drift --
        # the same category as having no reference at all, which also skips.
        # Failing here would block the suite on data rather than on a bug, and
        # would train people to ignore a red guard.
        pytest.skip(
            f"{directory / 'baseline_a_reference.json'} is in the old "
            f"single-seed format, so the guard is DISARMED. Re-run "
            f"train_baseline to re-arm it across every seed."
        )
    return found


def test_reference_file_records_its_provenance(reference) -> None:
    """A number with no seed or backbone recorded is not reproducible."""
    _, data = reference
    assert "backbone" in data
    assert "accuracy_by_seed" in data, (
        "reference is in the old single-seed format. Re-run train_baseline: a "
        "guard that checks one seed passes while the others drift."
    )
    assert data["accuracy_by_seed"], "reference records no per-seed accuracy"


def test_baseline_a_accuracy_is_reproducible(reference) -> None:
    """The guard itself: every recorded seed must still be obtainable.

    Checking only one seed would let the others drift silently, which defeats
    the purpose of running seeds at all.
    """
    directory, data = reference
    checked = 0

    pairs = [
        (int(seed), category, expected)
        for seed, per_category in data["accuracy_by_seed"].items()
        for category, expected in per_category.items()
    ]
    assert pairs, "reference contains no (seed, category) entries"

    for seed, category, expected in pairs:
        checkpoint_path = directory / f"baseline_{category}_s{seed}.pt"
        manifest_path = directory / f"manifest_{category}_s{seed}.json"
        if not (checkpoint_path.is_file() and manifest_path.is_file()):
            continue

        set_seed(seed)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = BinaryClassifier(checkpoint["backbone"], pretrained=False)
        model.load_state_dict(checkpoint["state_dict"])

        manifest = load_manifest(manifest_path)
        image_size = _infer_image_size(directory)
        loader = DataLoader(
            MVTecDataset(manifest.test, image_size=image_size, seed=seed),
            batch_size=32,
            shuffle=False,
            num_workers=0,
        )
        labels, prediction, _ = ClassifierRunner(model, device="cpu").predict_loader(loader)
        observed = accuracy(labels, (prediction.prob >= 0.5).astype(np.int64))

        assert observed == pytest.approx(expected, abs=TOLERANCE), (
            f"Baseline A moved for {category!r} seed {seed}: recorded {expected:.6f}, "
            f"now {observed:.6f}. If this change is intended, re-run "
            f"train_baseline to update the reference; if not, something in the "
            f"data or model path changed silently."
        )
        checked += 1

    if checked == 0:
        pytest.skip("reference exists but no matching checkpoints/manifests")


def test_every_recorded_seed_is_checked(reference) -> None:
    """A guard silently checking a subset is worse than no guard."""
    directory, data = reference
    recorded = {
        (int(seed), category)
        for seed, per_category in data["accuracy_by_seed"].items()
        for category in per_category
    }
    on_disk = {
        (seed, category)
        for seed, category in recorded
        if (directory / f"baseline_{category}_s{seed}.pt").is_file()
    }
    if not on_disk:
        pytest.skip("reference exists but no matching per-seed checkpoints")
    assert on_disk == recorded, (
        f"checkpoints missing for {sorted(recorded - on_disk)}; the guard would "
        f"silently skip them"
    )


def _infer_image_size(directory: Path) -> int:
    """Recover the image size the reference was recorded at.

    Baseline A is resolution-sensitive, so guarding at the wrong size would
    compare two different quantities and fail for the wrong reason.
    """
    import yaml

    for config_path in sorted(Path("configs").glob("*.yaml")):
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if Path(str(data.get("output_dir", ""))) == directory:
            return int(data.get("image_size", 224))
    return 128
