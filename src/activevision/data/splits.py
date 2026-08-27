"""The supervised re-split protocol.

Spec section 4.2, resolving risk A1. MVTec AD's ``train/`` split holds only
normal images, so the supervised classifier's training set is constructed here:
a stratified re-split of ``test/`` plus CutPaste positives synthesised onto
``train/good`` images.

MVTec's ``test/`` split is defect-heavy -- across the 15 categories it holds
253 defective images against 93 good ones -- so a re-split of ``test/`` alone
produces a 73% positive test set on which "always defect" scores 0.73 without
looking at a pixel. Measured on ``screw``, a trained model returned accuracy
0.7419 with macro-F1 0.4259: exactly the constant predictor on 23 positives out
of 31. ``train/good`` holds 209-391 clean images per category and was
previously used only as a paste source, so :func:`build_splits` now draws real
negatives from it to bring every split toward parity. See
:func:`_balance_with_real_negatives`.

The resulting split is written to a JSON manifest so every downstream
experiment consumes an identical split, and so results reproduce without
re-deriving it. Numbers produced under this protocol are **not** comparable to
published unsupervised MVTec AUROC leaderboards; that must be stated in the
writeup.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from activevision.data.cutpaste import synthesize_defect
from activevision.artifacts import atomic_write_json
from activevision.seeding import new_rng

GOOD = "good"


@dataclass(frozen=True)
class Sample:
    """One labelled image on disk."""

    path: str
    mask_path: str | None
    label: int
    defect_type: str
    category: str
    synthetic: bool = False


@dataclass(frozen=True)
class SplitManifest:
    """A reproducible train/val/test partition for one category."""

    category: str
    seed: int
    train: list[Sample]
    val: list[Sample]
    test: list[Sample]

    def counts(self) -> dict[str, int]:
        """Number of non-synthetic samples per split, for consumption checks."""
        return {
            "train": sum(1 for s in self.train if not s.synthetic),
            "val": len(self.val),
            "test": len(self.test),
        }


def _partition(
    items: list[Sample], ratios: tuple[float, float, float]
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Split a shuffled list three ways, guaranteeing at least one item per split
    whenever there are enough items to do so.

    Real MVTec categories contain defect types with only a handful of test
    images. Raising on those would abort the whole category even though every
    other defect type has ample data, so tiny strata are distributed
    round-robin (train first, then test, then val) instead: with one item it
    goes to train, with two to train and test. Losing val coverage for a rare
    defect type is a far smaller problem than losing the category.
    """
    total = len(items)
    if total == 0:
        return [], [], []
    if total < 3:
        # train gets the first, test the second. Test is prioritised over val
        # because a defect type absent from test cannot be scored at all.
        return items[:1], items[2:3], items[1:2]

    n_train = max(1, int(round(total * ratios[0])))
    n_val = max(1, int(round(total * ratios[1])))
    if n_train + n_val >= total:
        n_train = max(1, total - 2)
        n_val = 1
    return items[:n_train], items[n_train : n_train + n_val], items[n_train + n_val :]


def _good_pools(
    root: Path,
    category: str,
    seed: int,
    ratios: tuple[float, float, float],
) -> tuple[list[Path], list[Path], list[Path]]:
    """Partition ``train/good`` three ways, disjointly.

    Disjointness is the whole point. Synthetic positives are pasted onto the
    *train* pool only; if a clean image could serve both as a paste source and
    as a test negative, the model would meet that exact background during
    training and be scored on it at test time.
    """
    sources = sorted((root / category / "train" / GOOD).glob("*.png"))
    if not sources:
        return [], [], []
    rng = new_rng(seed + 40_009)
    shuffled = [sources[i] for i in rng.permutation(len(sources))]
    n_train = int(round(len(shuffled) * ratios[0]))
    n_val = int(round(len(shuffled) * ratios[1]))
    return (
        shuffled[:n_train],
        shuffled[n_train : n_train + n_val],
        shuffled[n_train + n_val :],
    )


def _balance_with_real_negatives(
    split: list[Sample], pool: list[Path], category: str
) -> list[Sample]:
    """Top a split up with clean images until negatives match positives.

    Returns the pool entries that were *not* consumed, so the caller can keep
    using them (the train pool doubles as the CutPaste source).

    Draws only as many as parity requires: a split that is already
    negative-heavy -- which is what the synthetic stand-in produced -- takes
    nothing, so this cannot silently reshape a balanced dataset.
    """
    positives = sum(1 for s in split if s.label == 1)
    negatives = sum(1 for s in split if s.label == 0)
    wanted = min(max(0, positives - negatives), len(pool))
    for path in pool[:wanted]:
        split.append(
            Sample(
                path=str(path),
                mask_path=None,
                label=0,
                defect_type=GOOD,
                category=category,
            )
        )
    return pool[wanted:]


def build_splits(
    root: Path,
    category: str,
    seed: int,
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
    n_synthetic_positives: int = 0,
    cache_dir: Path | None = None,
    balance_negatives: bool = True,
) -> SplitManifest:
    """Build a stratified train/val/test split for one category.

    Args:
        root: Dataset root containing ``<category>/test/...``.
        category: Category name, e.g. ``"screw"``.
        seed: Controls shuffling and synthetic defect placement.
        ratios: Train/val/test fractions, applied within each defect type.
        n_synthetic_positives: CutPaste positives added to **train only**.
        cache_dir: Where synthetic positives are written. Required when
            ``n_synthetic_positives > 0``.
        balance_negatives: Draw clean images from ``train/good`` into any split
            with fewer negatives than positives. On by default because MVTec's
            ``test/`` is defect-heavy enough to make accuracy meaningless
            without it.

    Returns:
        A :class:`SplitManifest`. Stratification is per defect type (with
        ``"good"`` treated as its own stratum), so no split is single-class and
        every defect type present appears in train.
    """
    root = Path(root)
    test_root = root / category / "test"
    if not test_root.is_dir():
        raise FileNotFoundError(f"no test split at {test_root}")

    by_type: dict[str, list[Sample]] = defaultdict(list)
    for type_dir in sorted(p for p in test_root.iterdir() if p.is_dir()):
        defect_type = type_dir.name
        label = 0 if defect_type == GOOD else 1
        for image_path in sorted(type_dir.glob("*.png")):
            mask_path = (
                root
                / category
                / "ground_truth"
                / defect_type
                / f"{image_path.stem}_mask.png"
            )
            by_type[defect_type].append(
                Sample(
                    path=str(image_path),
                    mask_path=str(mask_path)
                    if label == 1 and mask_path.is_file()
                    else None,
                    label=label,
                    defect_type=defect_type,
                    category=category,
                )
            )

    rng = new_rng(seed)
    train: list[Sample] = []
    val: list[Sample] = []
    test: list[Sample] = []
    for defect_type in sorted(by_type):
        items = list(by_type[defect_type])
        order = rng.permutation(len(items))
        shuffled = [items[i] for i in order]
        part_train, part_val, part_test = _partition(shuffled, ratios)
        train.extend(part_train)
        val.extend(part_val)
        test.extend(part_test)

    train_pool, val_pool, test_pool = (
        _good_pools(root, category, seed, ratios) if balance_negatives else ([], [], [])
    )

    # Val and test are balanced before the synthetic positives land, because
    # those only ever go to train.
    if balance_negatives:
        _balance_with_real_negatives(val, val_pool, category)
        _balance_with_real_negatives(test, test_pool, category)

    if n_synthetic_positives > 0:
        if cache_dir is None:
            raise ValueError("cache_dir is required when n_synthetic_positives > 0")
        train.extend(
            _make_synthetic_positives(
                root,
                category,
                seed,
                n_synthetic_positives,
                Path(cache_dir),
                sources=train_pool or None,
            )
        )

    # Train is balanced last, against a positive count that now includes the
    # synthetic ones -- they are what makes train defect-heavy in the first
    # place (200 pasted positives against ~25 real clean images on `screw`).
    if balance_negatives:
        _balance_with_real_negatives(train, train_pool, category)

    return SplitManifest(category=category, seed=seed, train=train, val=val, test=test)


def _make_synthetic_positives(
    root: Path,
    category: str,
    seed: int,
    count: int,
    cache_dir: Path,
    sources: list[Path] | None = None,
) -> list[Sample]:
    """Paste synthetic defects onto ``train/good`` images and write them to disk.

    Args:
        sources: Restrict pasting to these clean images. Passed the train-side
            pool from :func:`_good_pools` so a background used as a test
            negative can never also appear, defect-pasted, in training.
    """
    good_dir = root / category / "train" / GOOD
    if sources is None:
        sources = sorted(good_dir.glob("*.png"))
    if not sources:
        raise FileNotFoundError(f"no good training images at {good_dir}")

    image_dir = cache_dir / category / "images"
    mask_dir = cache_dir / category / "masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    rng = new_rng(seed + 90_001)
    samples: list[Sample] = []
    for index in range(count):
        source = sources[index % len(sources)]
        clean = np.array(Image.open(source).convert("RGB"), dtype=np.uint8)
        defective, mask = synthesize_defect(clean, rng)
        image_path = image_dir / f"synth_{index:05d}.png"
        mask_path = mask_dir / f"synth_{index:05d}_mask.png"
        Image.fromarray(defective).save(image_path)
        Image.fromarray(mask).save(mask_path)
        samples.append(
            Sample(
                path=str(image_path),
                mask_path=str(mask_path),
                label=1,
                defect_type="synthetic",
                category=category,
                synthetic=True,
            )
        )
    return samples


def save_manifest(manifest: SplitManifest, path: Path) -> None:
    """Write a manifest to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, asdict(manifest))


def load_manifest(path: Path) -> SplitManifest:
    """Read a manifest written by :func:`save_manifest`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return SplitManifest(
        category=data["category"],
        seed=data["seed"],
        train=[Sample(**s) for s in data["train"]],
        val=[Sample(**s) for s in data["val"]],
        test=[Sample(**s) for s in data["test"]],
    )
