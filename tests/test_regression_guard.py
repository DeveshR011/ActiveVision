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

import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader  # noqa: E402

from activevision.calibration import Calibration  # noqa: E402
from activevision.data.mvtec import MVTecDataset  # noqa: E402
from activevision.data.splits import load_manifest  # noqa: E402
from activevision.metrics import accuracy  # noqa: E402
from activevision.models.classifier import BinaryClassifier, ClassifierRunner  # noqa: E402
from activevision.seeding import set_seed  # noqa: E402

# Newest phase first. Order alone is not enough, though: an old run directory
# left on disk holds a single-seed reference, and taking the first file found
# meant the guard skipped as DISARMED while a perfectly good per-seed reference
# sat in outputs/phase2. _find_reference now prefers any usable reference over
# a stale one regardless of where it appears in this list.
CANDIDATE_DIRS = [
    Path("outputs/mvtec"),
    Path("outputs/phase2"),
    Path("outputs/train_full"),
    Path("outputs/step1"),
    Path("outputs/step1_plumbing"),
]

# The reference is recorded on CUDA during training; this guard re-evaluates on
# CPU. Those two paths use different kernels, so probabilities differ in the
# last few decimals and a sample sitting near the 0.5 threshold can land on
# either side. One flip moves accuracy by 1/n -- measured as `panel` seed 4
# reading 0.988636 against a recorded 0.977273, exactly 1/88 -- so no fixed
# epsilon can absorb it, and the 1e-6 tolerance this replaced would have failed
# the moment the guard was armed, for a reason that is not code drift.
#
# The budget is therefore expressed in flipped samples, not in accuracy points:
# one borderline sample may cross, two may not. That still catches everything
# the guard exists to catch -- a changed resize, a reordered augmentation, a
# different normalisation move accuracy by far more than a single sample.
FLIP_BUDGET = 1.5

# Applies to numbers recorded and re-evaluated on the same device, where the
# forward pass really is deterministic.
EXACT_TOLERANCE = 1e-6


def _find_reference() -> tuple[Path, dict] | None:
    """Return the newest usable reference, falling back to a stale one.

    "Usable" means it records per-seed accuracy. A stale single-seed file is
    returned only when nothing better exists, so that the fixture can explain
    precisely why the guard is disarmed instead of the caller guessing.
    """
    stale: tuple[Path, dict] | None = None
    for directory in CANDIDATE_DIRS:
        path = directory / "baseline_a_reference.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if "accuracy_by_seed" in data:
            return directory, data
        if stale is None:
            stale = (directory, data)
    return stale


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
        # The reference records accuracy under the checkpoint's fitted decision
        # rule, so the guard must reproduce it under the same rule. Comparing a
        # calibrated recorded number against a bare >= 0.5 here reported
        # `pill` seed 1 as 0.706897 against a recorded 0.655172 -- a real
        # 3-sample disagreement that was entirely an artefact of the guard
        # using a different threshold from the thing it guards.
        #
        # The reference is seeded from severity 0, so that is the rule to load.
        calibration = Calibration.from_dict(
            (checkpoint.get("calibration") or {}).get("0")
        )
        labels, prediction, _ = ClassifierRunner(model, device="cpu").predict_loader(
            loader
        )
        observed = accuracy(labels, calibration.predict(prediction.prob))

        tolerance = FLIP_BUDGET / max(1, len(manifest.test))
        flips = abs(observed - expected) * len(manifest.test)
        assert observed == pytest.approx(expected, abs=tolerance), (
            f"Baseline A moved for {category!r} seed {seed}: recorded "
            f"{expected:.6f}, now {observed:.6f} -- {flips:.1f} samples of "
            f"{len(manifest.test)} changed class, past the {FLIP_BUDGET} the "
            f"CUDA-to-CPU threshold jitter accounts for. If this change is "
            f"intended, re-run train_baseline to update the reference; if not, "
            f"something in the data or model path changed silently."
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


def test_flip_budget_still_catches_a_real_regression() -> None:
    """A budget loose enough to pass anything would be worse than no guard.

    Pins the arithmetic: on an 88-image split the budget admits a single
    borderline flip and rejects two, so the systemic changes the guard exists
    for -- a changed resize, a reordered augmentation -- cannot slip through.
    """
    n = 88
    tolerance = FLIP_BUDGET / n
    assert 1 / n < tolerance, "one flip must be forgiven"
    assert 2 / n > tolerance, "two flips must fail"
    # A wrong resize or normalisation moves accuracy by percentage points.
    assert 0.02 > tolerance


def test_the_guard_uses_the_checkpoints_own_decision_rule(reference) -> None:
    """A guard that thresholds differently from the recorded number is broken.

    Pins the fix for a real failure: the reference records accuracy under the
    checkpoint's fitted calibration, and reproducing it with a bare >= 0.5
    reported `pill` seed 1 as 0.706897 against a recorded 0.655172. That is a
    three-sample disagreement caused entirely by the guard, not by drift.
    """
    directory, data = reference
    checked = 0
    for seed, per_category in data["accuracy_by_seed"].items():
        for category in per_category:
            path = directory / f"baseline_{category}_s{int(seed)}.pt"
            if not path.is_file():
                continue
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            assert "calibration" in checkpoint, (
                f"{path.name} predates calibration; the guard would silently "
                f"fall back to >= 0.5 while the reference records a fitted rule"
            )
            checked += 1
    if checked == 0:
        pytest.skip("no per-seed checkpoints on disk")
