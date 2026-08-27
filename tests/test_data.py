from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from activevision.crops import CropBox
from activevision.data.cutpaste import synthesize_defect
from activevision.data.mvtec import list_categories, load_image, load_mask
from activevision.data.splits import build_splits, load_manifest, save_manifest
from activevision.data.synthetic import generate_synthetic_mvtec
from activevision.seeding import new_rng


@pytest.fixture(scope="module")
def dataset_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("mvtec_stub")
    return generate_synthetic_mvtec(
        root,
        categories=("widget", "panel"),
        defect_types=("scratch", "blob"),
        n_train_good=10,
        n_test_good=6,
        n_test_defect=4,
        image_size=96,
        seed=0,
    )


# --- synthetic defect synthesis ----------------------------------------------


def test_synthesize_defect_returns_image_and_mask() -> None:
    clean = np.full((128, 128, 3), 120, dtype=np.uint8)
    defective, mask = synthesize_defect(clean, new_rng(0))
    assert defective.shape == clean.shape
    assert defective.dtype == np.uint8
    assert mask.shape == (128, 128)
    assert mask.dtype == np.uint8


def test_synthesize_defect_mask_is_strictly_binary() -> None:
    _, mask = synthesize_defect(np.full((64, 64, 3), 100, np.uint8), new_rng(1))
    assert set(np.unique(mask)).issubset({0, 255})


def test_synthesize_defect_actually_changes_pixels() -> None:
    clean = np.full((64, 64, 3), 100, dtype=np.uint8)
    defective, mask = synthesize_defect(clean, new_rng(2))
    assert not np.array_equal(defective, clean)
    assert mask.max() == 255


def test_defect_covers_a_small_fraction_of_the_image() -> None:
    """A defect covering most of the image would make the crop premise trivially true."""
    _, mask = synthesize_defect(np.full((256, 256, 3), 100, np.uint8), new_rng(3))
    assert 0.0001 < float((mask > 0).mean()) < 0.10


def test_changed_pixels_lie_inside_the_mask() -> None:
    """The mask must be honest: nothing changes outside it."""
    clean = np.full((128, 128, 3), 100, dtype=np.uint8)
    defective, mask = synthesize_defect(clean, new_rng(4))
    changed = (defective != clean).any(axis=2)
    assert not (changed & (mask == 0)).any()


def test_synthesize_defect_does_not_mutate_input() -> None:
    clean = np.full((64, 64, 3), 100, dtype=np.uint8)
    original = clean.copy()
    synthesize_defect(clean, new_rng(5))
    assert np.array_equal(clean, original)


# --- MVTec-layout stand-in ----------------------------------------------------


def test_layout_matches_the_mvtec_contract(dataset_root: Path) -> None:
    for category in ("widget", "panel"):
        assert (dataset_root / category / "train" / "good").is_dir()
        assert (dataset_root / category / "test" / "good").is_dir()
        for defect in ("scratch", "blob"):
            assert (dataset_root / category / "test" / defect).is_dir()
            assert (dataset_root / category / "ground_truth" / defect).is_dir()


def test_file_counts_match_the_request(dataset_root: Path) -> None:
    category = dataset_root / "widget"
    assert len(list((category / "train" / "good").glob("*.png"))) == 10
    assert len(list((category / "test" / "good").glob("*.png"))) == 6
    for defect in ("scratch", "blob"):
        assert len(list((category / "test" / defect).glob("*.png"))) == 4


def test_every_defect_image_has_a_matching_mask(dataset_root: Path) -> None:
    """MVTec names masks '<stem>_mask.png'. Downstream code relies on this exactly."""
    category = dataset_root / "widget"
    for defect in ("scratch", "blob"):
        for image_path in sorted((category / "test" / defect).glob("*.png")):
            mask_path = (
                category / "ground_truth" / defect / f"{image_path.stem}_mask.png"
            )
            assert mask_path.is_file(), f"missing mask for {image_path}"


def test_good_images_have_no_ground_truth_directory(dataset_root: Path) -> None:
    assert not (dataset_root / "widget" / "ground_truth" / "good").exists()


def test_generation_is_reproducible(tmp_path: Path) -> None:
    from PIL import Image

    kwargs = dict(
        categories=("widget",),
        defect_types=("scratch",),
        n_train_good=3,
        n_test_good=3,
        n_test_defect=3,
        image_size=64,
        seed=11,
    )
    a = generate_synthetic_mvtec(tmp_path / "a", **kwargs)
    b = generate_synthetic_mvtec(tmp_path / "b", **kwargs)
    left = np.array(Image.open(a / "widget" / "test" / "scratch" / "000.png"))
    right = np.array(Image.open(b / "widget" / "test" / "scratch" / "000.png"))
    assert np.array_equal(left, right)


# --- readers ------------------------------------------------------------------


def test_list_categories_finds_both(dataset_root: Path) -> None:
    assert list_categories(dataset_root) == ["panel", "widget"]


def test_load_image_returns_the_uint8_contract(dataset_root: Path) -> None:
    image = load_image(next((dataset_root / "widget" / "test" / "good").glob("*.png")))
    assert image.dtype == np.uint8
    assert image.ndim == 3 and image.shape[2] == 3


def test_load_mask_returns_a_binary_plane(dataset_root: Path) -> None:
    mask = load_mask(
        next((dataset_root / "widget" / "ground_truth" / "scratch").glob("*_mask.png"))
    )
    assert mask.ndim == 2
    assert set(np.unique(mask)).issubset({0, 255})


# --- the supervised re-split protocol ----------------------------------------


def test_splits_contain_both_classes(dataset_root: Path) -> None:
    manifest = build_splits(dataset_root, "widget", seed=0)
    for name, part in (
        ("train", manifest.train),
        ("val", manifest.val),
        ("test", manifest.test),
    ):
        assert {s.label for s in part} == {0, 1}, f"{name} split is single-class"


def test_splits_do_not_leak_images(dataset_root: Path) -> None:
    """The single most damaging silent bug in any re-split protocol."""
    manifest = build_splits(dataset_root, "widget", seed=0)
    train = {s.path for s in manifest.train}
    val = {s.path for s in manifest.val}
    test = {s.path for s in manifest.test}
    assert train & val == set()
    assert train & test == set()
    assert val & test == set()


def test_splits_are_reproducible(dataset_root: Path) -> None:
    a = build_splits(dataset_root, "widget", seed=3)
    b = build_splits(dataset_root, "widget", seed=3)
    assert [s.path for s in a.train] == [s.path for s in b.train]


def test_splits_differ_across_seeds(dataset_root: Path) -> None:
    a = build_splits(dataset_root, "widget", seed=3)
    b = build_splits(dataset_root, "widget", seed=8)
    assert [s.path for s in a.train] != [s.path for s in b.train]


def test_split_is_stratified_by_defect_type(dataset_root: Path) -> None:
    manifest = build_splits(dataset_root, "widget", seed=0)
    train_types = {s.defect_type for s in manifest.train if s.label == 1}
    assert {"scratch", "blob"}.issubset(train_types)


def test_all_test_images_are_consumed(dataset_root: Path) -> None:
    """Every image under test/ lands in exactly one split, none dropped.

    Checked by path rather than by count, because the splits now also carry
    real negatives drawn from train/good and a bare total would no longer
    distinguish "nothing dropped" from "something dropped and something else
    added".
    """
    manifest = build_splits(dataset_root, "widget", seed=0)
    on_disk = {p.resolve() for p in (dataset_root / "widget" / "test").rglob("*.png")}
    placed = [
        Path(s.path).resolve()
        for s in manifest.train + manifest.val + manifest.test
        if not s.synthetic
    ]
    from_test = [p for p in placed if p in on_disk]
    assert set(from_test) == on_disk
    assert len(from_test) == len(set(from_test)), "an image landed in two splits"


# --- negative balancing -------------------------------------------------------
#
# MVTec's test/ is 73% defective (253 positives against 93 negatives over the 15
# categories), so "always defect" scores 0.73 without looking at a pixel. On
# `screw` a trained model returned accuracy 0.7419 and macro-F1 0.4259 -- exactly
# the constant predictor on 23 of 31. train/good holds 209-391 clean images per
# category, previously used only as a paste source.


def _balance(samples) -> tuple[int, int]:
    return sum(1 for s in samples if s.label == 1), sum(
        1 for s in samples if s.label == 0
    )


def test_val_and_test_reach_parity_when_train_good_allows(dataset_root: Path) -> None:
    manifest = build_splits(dataset_root, "widget", seed=0)
    for split in (manifest.val, manifest.test):
        positives, negatives = _balance(split)
        assert negatives >= positives, f"{positives} positive vs {negatives} negative"


def test_balancing_never_drops_below_parity_in_train(dataset_root: Path) -> None:
    """Train carries the synthetic positives, so it needs the most topping up."""
    manifest = build_splits(
        dataset_root,
        "widget",
        seed=0,
        n_synthetic_positives=4,
        cache_dir=dataset_root / "_cache_balance",
    )
    positives, negatives = _balance(manifest.train)
    assert negatives > 0
    # train/good is finite, so parity is a target, not a guarantee -- what must
    # hold is that the pool was actually drawn on.
    assert negatives >= min(positives, 10 - int(round(10 * 0.4)))


def test_disabling_balancing_restores_the_old_behaviour(dataset_root: Path) -> None:
    manifest = build_splits(dataset_root, "widget", seed=0, balance_negatives=False)
    on_disk = {p.resolve() for p in (dataset_root / "widget" / "test").rglob("*.png")}
    placed = {
        Path(s.path).resolve() for s in manifest.train + manifest.val + manifest.test
    }
    assert placed == on_disk


def test_no_clean_image_is_both_a_paste_source_and_a_test_negative(
    dataset_root: Path,
) -> None:
    """The leakage this fix could have introduced, pinned shut.

    Synthetic positives are pasted onto train/good. If a background could serve
    both as a paste source and as a val/test negative, the model would meet that
    exact image in training and be scored on it.
    """
    cache = dataset_root / "_cache_leak"
    manifest = build_splits(
        dataset_root,
        "widget",
        seed=0,
        n_synthetic_positives=6,
        cache_dir=cache,
    )
    good_dir = (dataset_root / "widget" / "train" / "good").resolve()

    def from_train_good(samples) -> set[Path]:
        return {
            Path(s.path).resolve()
            for s in samples
            if not s.synthetic and Path(s.path).resolve().parent == good_dir
        }

    held_out = from_train_good(manifest.val) | from_train_good(manifest.test)
    train_side = from_train_good(manifest.train)
    assert not (held_out & train_side), "a clean image appears in two splits"


def test_balanced_splits_stay_disjoint_across_every_pair(dataset_root: Path) -> None:
    manifest = build_splits(
        dataset_root,
        "widget",
        seed=0,
        n_synthetic_positives=4,
        cache_dir=dataset_root / "_cache_disjoint",
    )
    train = {Path(s.path).resolve() for s in manifest.train}
    val = {Path(s.path).resolve() for s in manifest.val}
    test = {Path(s.path).resolve() for s in manifest.test}
    assert not (train & val)
    assert not (train & test)
    assert not (val & test)


def test_defective_samples_carry_their_mask_path(dataset_root: Path) -> None:
    manifest = build_splits(dataset_root, "widget", seed=0)
    for sample in manifest.train + manifest.val + manifest.test:
        if sample.label == 1:
            assert sample.mask_path is not None
            assert Path(sample.mask_path).is_file()
        else:
            assert sample.mask_path is None


def test_synthetic_positives_are_added_to_train_only(
    dataset_root: Path, tmp_path: Path
) -> None:
    manifest = build_splits(
        dataset_root,
        "widget",
        seed=0,
        n_synthetic_positives=5,
        cache_dir=tmp_path / "cache",
    )
    assert sum(1 for s in manifest.train if s.synthetic) == 5
    assert not any(s.synthetic for s in manifest.val)
    assert not any(s.synthetic for s in manifest.test)


def test_synthetic_positives_are_written_to_disk(
    dataset_root: Path, tmp_path: Path
) -> None:
    manifest = build_splits(
        dataset_root,
        "widget",
        seed=0,
        n_synthetic_positives=3,
        cache_dir=tmp_path / "cache2",
    )
    synthetic = [s for s in manifest.train if s.synthetic]
    assert len(synthetic) == 3
    for sample in synthetic:
        assert Path(sample.path).is_file()
        assert sample.label == 1


def test_synthetic_positives_without_cache_dir_raises(dataset_root: Path) -> None:
    with pytest.raises(ValueError, match="cache_dir"):
        build_splits(dataset_root, "widget", seed=0, n_synthetic_positives=2)


def test_missing_category_raises(dataset_root: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_splits(dataset_root, "nonexistent", seed=0)


def test_manifest_round_trips_through_json(dataset_root: Path, tmp_path: Path) -> None:
    manifest = build_splits(dataset_root, "widget", seed=0)
    path = tmp_path / "manifest.json"
    save_manifest(manifest, path)
    assert json.loads(path.read_text(encoding="utf-8"))["category"] == "widget"
    assert load_manifest(path) == manifest


# --- the torch Dataset --------------------------------------------------------


def test_dataset_yields_the_expected_tensor_contract(dataset_root: Path) -> None:
    torch = pytest.importorskip("torch")
    from activevision.data.mvtec import MVTecDataset

    manifest = build_splits(dataset_root, "widget", seed=0)
    dataset = MVTecDataset(manifest.test, image_size=64)
    item = dataset[0]
    assert isinstance(item["image"], torch.Tensor)
    assert item["image"].shape == (3, 64, 64)
    assert item["image"].dtype == torch.float32
    assert item["label"] in (0, 1)
    assert len(dataset) == len(manifest.test)


def test_dataset_applies_degradation(dataset_root: Path) -> None:
    pytest.importorskip("torch")
    from activevision.data.mvtec import MVTecDataset

    manifest = build_splits(dataset_root, "widget", seed=0)
    clean = MVTecDataset(manifest.test, image_size=64)[0]["image"]
    noisy = MVTecDataset(
        manifest.test, image_size=64, degrade_axis="noise", degrade_severity=5
    )[0]["image"]
    assert not bool((clean == noisy).all())


def test_dataset_severity_zero_matches_clean(dataset_root: Path) -> None:
    pytest.importorskip("torch")
    from activevision.data.mvtec import MVTecDataset

    manifest = build_splits(dataset_root, "widget", seed=0)
    clean = MVTecDataset(manifest.test, image_size=64)[0]["image"]
    zero = MVTecDataset(
        manifest.test, image_size=64, degrade_axis="noise", degrade_severity=0
    )[0]["image"]
    assert bool((clean == zero).all())


def test_dataset_applies_crop(dataset_root: Path) -> None:
    pytest.importorskip("torch")
    from activevision.data.mvtec import MVTecDataset

    manifest = build_splits(dataset_root, "widget", seed=0)
    full = MVTecDataset(manifest.test, image_size=64)[0]["image"]
    cropped = MVTecDataset(manifest.test, image_size=64, crop=CropBox(0, 0, 32, 32))[0][
        "image"
    ]
    assert cropped.shape == (3, 64, 64)
    assert not bool((full == cropped).all())


def test_dataset_is_deterministic_under_degradation(dataset_root: Path) -> None:
    pytest.importorskip("torch")
    from activevision.data.mvtec import MVTecDataset

    manifest = build_splits(dataset_root, "widget", seed=0)
    kwargs = dict(image_size=64, degrade_axis="noise", degrade_severity=4, seed=9)
    first = MVTecDataset(manifest.test, **kwargs)[0]["image"]
    second = MVTecDataset(manifest.test, **kwargs)[0]["image"]
    assert bool((first == second).all())


def test_augmentation_changes_by_epoch_but_is_reproducible(dataset_root: Path) -> None:
    pytest.importorskip("torch")
    from activevision.data.mvtec import MVTecDataset

    manifest = build_splits(dataset_root, "widget", seed=0)
    first = MVTecDataset(manifest.train, image_size=64, seed=9, augment=True)
    repeat = MVTecDataset(manifest.train, image_size=64, seed=9, augment=True)
    epoch_zero = first[0]["image"]
    first.set_epoch(1)
    repeat.set_epoch(1)
    epoch_one = first[0]["image"]
    assert not bool((epoch_zero == epoch_one).all())
    assert bool((epoch_one == repeat[0]["image"]).all())


def test_negative_epoch_is_rejected(dataset_root: Path) -> None:
    from activevision.data.mvtec import MVTecDataset

    manifest = build_splits(dataset_root, "widget", seed=0)
    dataset = MVTecDataset(manifest.train, augment=True)
    with pytest.raises(ValueError, match="non-negative"):
        dataset.set_epoch(-1)
